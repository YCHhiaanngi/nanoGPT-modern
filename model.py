"""
现代大语言模型 (Modern LLM) 的完整单文件 PyTorch 实现（基于 nanoGPT 架构现代化升级）。

相较于原版 GPT-2 (2019)，本文件融合了 LLaMA 3 / Qwen 2.5 & 3 / Gemma 2 & 3 / DeepSeek 等
现代主流开源大语言模型的架构最佳实践：
1. RMSNorm 替代 LayerNorm：去除均值中心化与偏置，计算更高效；内部升至 float32 保证混合精度稳定性。
2. RoPE (旋转位置编码) 替代可学习绝对位置编码 (wpe)：在注意力 Q/K 上注入相对位置信息，具备更强的长度外推能力。
3. SwiGLU 替代 GELU MLP：门控线性单元前馈网络，中间维度按 8/3 * d 并对齐到 256 倍数以适配 GPU Tensor Core。
4. GQA (分组查询注意力) 替代标准 MHA：多个 Query 头共享一组 Key/Value 头，显著降低推理时的 KV Cache 显存占用。
5. QK-Norm：在施加 RoPE 前对每个头的 Q/K 做 RMSNorm（Gemma 2/3、Qwen 3、OLMo 2 标配），防止注意力 logits 爆炸。
6. 默认无偏置 (bias=False) + Pre-Norm 残差结构 + 残差分支缩放初始化 + 可选词表权重共享 (Weight Tying)。
7. 推理阶段支持 KV Cache、贪婪解码 (temperature=0)、Top-K 与 Top-P (Nucleus) 核采样。

保持与 nanoGPT 仓库中 train.py / sample.py / bench.py 的核心接口兼容 (GPTConfig, GPT)。
"""

import math
import inspect
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """
    均方根层归一化 (Root Mean Square Layer Normalization, Zhang & Sennrich 2019)。

    数学公式：
        RMS(x) = sqrt( mean(x^2) + eps )
        y = (x / RMS(x)) * weight

    为什么现代 LLM 用 RMSNorm 替代 LayerNorm？
    1. 去掉了“减均值（平移不变性）”步骤和可学习偏置 bias，仅保留“按均方根缩放（尺度不变性）”，
       实验表明效果与 LayerNorm 相当甚至略优，但减少了约 10%~20% 的归一化算子开销。
    2. 混合精度最佳实践：先转成 float32 计算平方均值与 rsqrt，再转回原始精度 (bf16/fp16)，
       可彻底避免半精度下平方求和引起的数值溢出或下溢。
    （注：PyTorch >= 2.4 也提供了原生 F.rms_norm；此处手写版本兼容所有 PyTorch 版本，
     且在 torch.compile 下会被自动融合为高效的单个 Triton kernel。）
    """

    def __init__(self, ndim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # 可学习的缩放参数 gamma，初始化为全 1（不引入 bias）
        self.weight = nn.Parameter(torch.ones(ndim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # rsqrt(u) = 1 / sqrt(u)，比先 sqrt 再除法更快且数值更稳定
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    预计算旋转位置编码 (RoPE, Su et al. 2021) 所需的 cos 和 sin 频率表。

    核心思想：
        将每个注意力头的 head_dim 维向量视作 head_dim/2 个二维平面上的向量，
        对位置 m 的向量按不同频率 theta_i = theta^(-2i/head_dim) 旋转角度 m * theta_i。
        旋转后 Q_m 与 K_n 的点积只依赖于相对位置 (m - n)，从而自然编码相对位置信息。

    实现细节：
        采用实数 cos/sin 形式（GPT-NeoX / HuggingFace LLaMA & Qwen 风格，配合 rotate_half），
        相比复数 view_as_complex 方案，对 bf16、MPS、ONNX 及 torch.compile 兼容性更好。

    参数:
        head_dim: 单个注意力头的维度（必须为偶数）。
        max_seq_len: 最大上下文长度 (block_size)。
        theta: 旋转基频 (Base Frequency)。传统默认为 10000.0；
               现代长上下文模型（如 LLaMA 3 / Qwen 2.5）常调大至 500000.0 或 1000000.0。
        device: 张量所在设备。

    返回:
        freqs_cos, freqs_sin: 形状均为 (max_seq_len, head_dim) 的 float32 张量。
    """
    assert head_dim % 2 == 0, f"RoPE 要求 head_dim 为偶数，当前为 {head_dim}"
    # 1. 计算各维度对的逆频率：theta_i = 1 / (theta^(2i / head_dim)), 形状 (head_dim // 2,)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    # 2. 生成绝对位置索引 m = [0, 1, ..., max_seq_len - 1], 形状 (max_seq_len,)
    t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    # 3. 外积得到所有 (位置, 频率) 的旋转角度 m * theta_i, 形状 (max_seq_len, head_dim // 2)
    freqs = torch.outer(t, inv_freq)
    # 4. 拼接一份以匹配 rotate_half 的前后半区配对方式, 形状 (max_seq_len, head_dim)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    将张量最后一个维度拆分为前半部分 x1 和后半部分 x2，返回 [-x2, x1]。
    配合公式 x * cos + rotate_half(x) * sin 即可完成标准二维旋转矩阵乘法：
        [x1']   [cos  -sin] [x1]   [x1*cos - x2*sin]
        [x2'] = [sin   cos] [x2] = [x2*cos + x1*sin]
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    对 Query 和 Key 张量施加 RoPE 旋转位置编码（Value 不需要旋转）。

    形状说明:
        q: (B, n_head, T, head_dim)
        k: (B, n_kv_head, T, head_dim)
        freqs_cos, freqs_sin: (T, head_dim)

    数值稳定性：
        在 float32 精度下执行三角旋转运算，再转回原始精度 (bf16/fp16)，
        可防止长序列或大 theta 下半精度三角运算带来的相位精度退化。
    """
    # 扩展维度为 (1, 1, T, head_dim) 以便与 (B, n_head/n_kv_head, T, head_dim) 广播
    cos = freqs_cos.unsqueeze(0).unsqueeze(0).float()
    sin = freqs_sin.unsqueeze(0).unsqueeze(0).float()

    q_float = q.float()
    k_float = k.float()
    q_out = (q_float * cos + rotate_half(q_float) * sin).type_as(q)
    k_out = (k_float * cos + rotate_half(k_float) * sin).type_as(k)
    return q_out, k_out


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    在分组查询注意力 (GQA) 中，将 Key/Value 头沿 head 维度复制 n_rep 份以对齐 Query 头数。

    形状变换:
        (B, n_kv_head, T, head_dim) -> (B, n_kv_head * n_rep, T, head_dim) = (B, n_head, T, head_dim)

    注：
    - 当 n_rep == 1 (即 n_kv_head == n_head，标准 MHA) 时直接零开销返回。
    - expand() 为零拷贝视图扩展，配合 reshape() 比 repeat_interleave 更高效。
    - PyTorch >= 2.5 的 F.scaled_dot_product_attention 已支持 enable_gqa=True 原生免扩展计算，
      此处保留显式 repeat_kv 以确保在所有 PyTorch 2.x 版本及手动注意力回退分支上均可无缝运行。
    """
    if n_rep == 1:
        return x
    B, n_kv_head, T, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(B, n_kv_head, n_rep, T, head_dim)
        .reshape(B, n_kv_head * n_rep, T, head_dim)
    )


class CausalSelfAttention(nn.Module):
    """
    现代因果自注意力模块：集成 GQA + QK-Norm + RoPE + Flash Attention + KV Cache。

    数据流：
        x -> Q/K/V 线性投影 -> 分头 -> (可选) QK-Norm -> RoPE 旋转 ->
        (推理时) 拼接 KV Cache -> GQA 扩展 KV 头 -> Flash Attention -> 合并多头 -> 输出投影 o_proj
    """

    def __init__(self, config: "GPTConfig"):
        super().__init__()
        self.n_head = config.n_head
        # 若未指定 n_kv_head，则默认等于 n_head（退化为标准多头注意力 MHA）；
        # 若 1 < n_kv_head < n_head，则为分组查询注意力 (GQA)；若 n_kv_head == 1，则为多查询注意力 (MQA)
        self.n_kv_head = config.n_kv_head if config.n_kv_head is not None else config.n_head
        assert config.n_embd % self.n_head == 0, "n_embd 必须能被 n_head 整除"
        assert self.n_head % self.n_kv_head == 0, "n_head 必须能被 n_kv_head 整除 (GQA 分组要求)"

        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // self.n_head
        assert self.head_dim % 2 == 0, "head_dim 必须为偶数以支持 RoPE 旋转位置编码"
        self.n_rep = self.n_head // self.n_kv_head  # 每组 KV 头被多少个 Query 头共享
        self.dropout = config.dropout

        # Q/K/V 独立投影层（在 GQA 下 Q 与 K/V 输出维度不同，独立写法比合并 c_attn 更清晰）
        self.q_proj = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        # 多头输出投影层（注入残差流，在 GPT.__init__ 中会应用 1/sqrt(2*n_layer) 缩放初始化）
        self.o_proj = nn.Linear(self.n_head * self.head_dim, config.n_embd, bias=config.bias)

        # QK-Norm（Gemma 2/3, Qwen 3, OLMo 2 最佳实践）：
        # 对每个注意力头的 Q 和 K 做 RMSNorm，限制点积注意力 logits 幅度，
        # 有效防止深层网络或大学习率下的训练发散（Loss Spike）。
        if config.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

        # 正则化 Dropout（现代大模型预训练通常设为 0.0，微调或小数据集可适当调大）
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # 检测 PyTorch >= 2.0 内置的 Flash Attention / SDPA 高效算子
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # 仅在无法使用 SDPA 时注册下三角因果掩码；persistent=False 避免将其写入 checkpoint
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(config.block_size, config.block_size)).view(
                    1, 1, config.block_size, config.block_size
                ),
                persistent=False,
            )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = x.size()  # 批大小 (B), 当前输入序列长度 (T), 隐藏维度 (n_embd)

        # 1. 线性投影并拆分为多头，转置使 head 维度位于序列维度之前
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)      # (B, n_head,    T, head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)   # (B, n_kv_head, T, head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)   # (B, n_kv_head, T, head_dim)

        # 2. 可选 QK-Norm：在施加 RoPE 之前对 Q/K 归一化（保持旋转变换的正交性质）
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # 3. 施加 RoPE 旋转位置编码（仅作用于 Q 和 K）
        q, k = apply_rotary_emb(q, k, freqs_cos, freqs_sin)

        # 4. KV Cache 拼接与缓存：
        #    注意在 repeat_kv 之前缓存 k, v，此时通道数为 n_kv_head 而非 n_head，
        #    这正是 GQA 相比 MHA 能将推理 KV Cache 显存缩减 n_rep 倍的关键！
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)  # (B, n_kv_head, past_len + T, head_dim)
            v = torch.cat((past_v, v), dim=2)  # (B, n_kv_head, past_len + T, head_dim)
        present_kv = (k, v) if use_cache else None

        # 5. GQA 头扩展：将 K/V 头数对齐至 n_head
        k_attn = repeat_kv(k, self.n_rep)  # (B, n_head, T_k, head_dim)
        v_attn = repeat_kv(v, self.n_rep)  # (B, n_head, T_k, head_dim)

        # 6. 因果缩放点积注意力计算
        T_k = k_attn.size(2)
        dropout_p = self.dropout if self.training else 0.0

        if self.flash:
            if past_kv is None:
                # 训练或首次 Prefill (T == T_k)：直接启用内置 is_causal=True，走最优 Flash Attention 内核
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=True
                )
            elif T == 1:
                # 自回归单步 Decode (T == 1, past_len > 0)：
                # 当前新 token 位于序列最末尾，可以关注所有历史 KV，因此无需因果掩码
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=False
                )
            else:
                # 分块 Prefill (T > 1 且已有 past_kv)：构造偏移后的布尔因果掩码 (True 表示允许关注)
                past_len = T_k - T
                q_pos = torch.arange(past_len, T_k, device=x.device).unsqueeze(1)  # (T, 1)
                k_pos = torch.arange(0, T_k, device=x.device).unsqueeze(0)         # (1, T_k)
                causal_mask = k_pos <= q_pos                                       # (T, T_k)
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=causal_mask, dropout_p=dropout_p, is_causal=False
                )
        else:
            # 手动注意力回退实现（兼容 PyTorch < 2.0）
            att = (q @ k_attn.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if past_kv is None:
                att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            elif T > 1:
                past_len = T_k - T
                q_pos = torch.arange(past_len, T_k, device=x.device).unsqueeze(1)
                k_pos = torch.arange(0, T_k, device=x.device).unsqueeze(0)
                causal_mask = k_pos <= q_pos
                att = att.masked_fill(~causal_mask.view(1, 1, T, T_k), float("-inf"))
            # 在 float32 精度下计算 Softmax 以提升数值稳定性
            att = F.softmax(att.float(), dim=-1).type_as(q)
            att = self.attn_dropout(att)
            y = att @ v_attn  # (B, n_head, T, head_dim)

        # 7. 拼接所有注意力头的输出并做线性输出投影
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, n_embd)
        y = self.resid_dropout(self.o_proj(y))
        return y, present_kv


class SwiGLU(nn.Module):
    """
    SwiGLU 门控前馈神经网络 (Shazeer 2020; PaLM / LLaMA / Qwen / DeepSeek 标配)。

    数学公式：
        SwiGLU(x) = ( SiLU(x W_gate) ⊙ (x W_up) ) W_down
    其中 SiLU(z) = z * sigmoid(z)（即 Swish 激活函数，beta=1），⊙ 表示逐元素哈达玛积。

    为什么现代 LLM 用 SwiGLU 替代传统的 GELU MLP？
    1. 门控机制通过输入动态调节每个特征通道的通过比例，表达能力更强，在相同计算预算下
       验证集困惑度 (Perplexity) 显著低于 ReLU 和 GELU。
    2. 参数量等效换算：
       - 传统两层 MLP (d -> 4d -> d) 参数量为 2 * 4d^2 = 8d^2。
       - SwiGLU 包含 3 个矩阵 (w_gate, w_up, w_down)，为保持总参数量与计算量基本不变，
         中间维度取 2/3 * 4d = 8/3 * d（此时 3 * (8/3)d^2 = 8d^2）。
       - 再向上取整至 multiple_of (默认 256) 的整数倍，确保矩阵维度对齐 GPU Tensor Core，
         避免硬件算力浪费。
    """

    def __init__(self, config: "GPTConfig"):
        super().__init__()
        if config.ffn_hidden_dim is not None:
            hidden_dim = config.ffn_hidden_dim
        else:
            # 按 LLaMA 标准公式计算中间维度：8/3 * n_embd 并向上对齐到 multiple_of 倍数
            hidden_dim = int(2 * (4 * config.n_embd) / 3)
            hidden_dim = config.multiple_of * (
                (hidden_dim + config.multiple_of - 1) // config.multiple_of
            )

        self.w_gate = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)  # 门控投影 (Gate)
        self.w_up   = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)  # 上投影 (Up)
        # 下投影 (Down，注入残差流，在 GPT.__init__ 中会应用 1/sqrt(2*n_layer) 缩放初始化)
        self.w_down = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    """
    现代 Transformer Decoder Block（Pre-Norm 架构）。

    结构：
        x = x + Attention( RMSNorm(x) )
        x = x + SwiGLU( RMSNorm(x) )

    相比原始 Transformer 的 Post-Norm (Norm(x + SubLayer(x)))，
    Pre-Norm 保留了一条从顶层直达底层的无阻挡恒等残差通路，
    梯度反向传播极为顺畅，大幅降低了深层大模型训练对 warmup 的敏感度。
    """

    def __init__(self, config: "GPTConfig"):
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_kv = self.attn(
            self.attn_norm(x),
            freqs_cos,
            freqs_sin,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.ffn_norm(x))
        return x, present_kv


@dataclass
class GPTConfig:
    """
    现代 LLM 模型超参数配置（兼容 nanoGPT 的 train.py / sample.py / bench.py 传参）。
    """

    # --- 基础结构参数（与原版 nanoGPT 完全兼容） ---
    block_size: int = 1024    # 最大上下文长度（序列最大 token 数）
    vocab_size: int = 50304   # 词表大小（GPT-2 为 50257，向上填充至 64 倍数以提升 GPU GEMM 效率）
    n_layer: int = 12         # Transformer Decoder 层数
    n_head: int = 12          # Query 注意力头数
    n_embd: int = 768         # 模型隐藏维度 (d_model)
    dropout: float = 0.0      # Dropout 比例（现代 LLM 预训练通常设为 0.0，微调可设 0.05~0.1）
    bias: bool = False        # 线性层是否使用偏置（现代 LLM 默认关闭 bias，更快且泛化略优）

    # --- 现代 LLM 扩展参数 ---
    # GQA 的 Key/Value 头数：
    #   - None（默认）: 自动等于 n_head，即标准多头注意力 (MHA)，确保兼容任意 n_head 配置
    #   - 1 < n_kv_head < n_head（如 n_head=12 时设 n_kv_head=4）: 启用 3:1 分组查询注意力 (GQA)
    #   - 1: 多查询注意力 (MQA)
    n_kv_head: Optional[int] = None
    # SwiGLU 中间层维度：None 时自动按 int(8/3 * n_embd) 并向上取整至 multiple_of 的倍数
    ffn_hidden_dim: Optional[int] = None
    multiple_of: int = 256        # SwiGLU 隐层维度对齐倍数（Tensor Core 友好）
    norm_eps: float = 1e-6        # RMSNorm 防除零常数 epsilon（LLaMA/Qwen 常用 1e-5 ~ 1e-6）
    rope_theta: float = 10000.0   # RoPE 旋转基频（长上下文训练可增大至 500000.0 ~ 1000000.0）
    qk_norm: bool = True          # 是否启用 QK-Norm（提升深层网络和大学习率下的训练稳定性）
    tie_word_embeddings: bool = True  # 是否共享输入词嵌入 wte 与输出分类头 lm_head 权重（中小模型推荐开启）


class GPT(nn.Module):
    """
    采用现代架构实践的自回归语言模型（Decoder-Only Transformer）。
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.vocab_size is not None, "vocab_size 不能为空"
        assert config.block_size is not None, "block_size 不能为空"
        self.config = config

        # 核心 Transformer 主干：
        # 相比原版 GPT-2，移除了绝对位置编码 wpe（改用每层注意力内的 RoPE），
        # 并将最终层归一化 ln_f 替换为 RMSNorm (norm_f)
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                norm_f=RMSNorm(config.n_embd, eps=config.norm_eps),
            )
        )
        # 语言模型输出头：将隐藏状态映射回词表维度以预测下一个 token 的 logits（无偏置）
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 可选权重共享 (Weight Tying, Press & Wolf 2017)：
        # 1B 以下中小模型（如 Gemma、Llama-3.2-1B、Qwen2.5-0.5B）共享 wte 与 lm_head 可节省大量参数并提升效果；
        # 更大规模模型（>= 7B）通常将其解绑 (tie_word_embeddings=False) 以提升表达上限。
        if config.tie_word_embeddings:
            self.transformer.wte.weight = self.lm_head.weight

        # 预计算 RoPE 旋转频率表并注册为非持久化 buffer：
        # - 自动随 model.to(device) 迁移设备
        # - persistent=False 使其不存入 state_dict，避免冗余占用 checkpoint 空间
        head_dim = config.n_embd // config.n_head
        freqs_cos, freqs_sin = precompute_rope_freqs(
            head_dim=head_dim,
            max_seq_len=config.block_size,
            theta=config.rope_theta,
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        # 全局参数初始化
        self.apply(self._init_weights)
        # 对所有注入残差流的输出投影层进行特殊缩放初始化（GPT-2 / LLaMA 最佳实践）：
        # 每层包含 Attention (o_proj) 与 FFN (w_down) 两个残差累加分支，共 2 * n_layer 项，
        # 按 1 / sqrt(2 * n_layer) 缩放标准差，确保残差流方差不随模型加深而发散。
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for pn, p in self.named_parameters():
            if pn.endswith("o_proj.weight") or pn.endswith("w_down.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=residual_std)

        # 打印有效参数量统计
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding: bool = True) -> int:
        """
        返回模型参数量。

        说明：
        - 本架构采用 RoPE，没有可学习的位置编码参数 (wpe)。
        - 当 tie_word_embeddings=True 时，wte 与 lm_head 共享同一份权重（实际充当最终输出层权重），
          因此默认全部计入；若未共享权重且 non_embedding=True，则按 Chinchilla/PaLM 惯例
          减去输入词嵌入 wte 的参数量。
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and not self.config.tie_word_embeddings:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _init_weights(self, module: nn.Module):
        """标准权重初始化：线性层与词嵌入采用 N(0, 0.02)，偏置置零，RMSNorm 缩放权重置 1。"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            torch.nn.init.ones_(module.weight)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ):
        """
        模型前向传播。

        参数:
            idx: 输入 token ID 张量，形状 (B, T)。
            targets: 可选的目标 token ID 张量，形状 (B, T)，提供时计算交叉熵损失。
            past_kvs: 可选的各层历史 KV Cache 列表，长度为 n_layer（推理加速用）。
            use_cache: 是否返回更新后的 KV Cache。
                - False（默认，与 train.py/bench.py 完全兼容）: 返回 (logits, loss)
                - True（自回归推理加速）: 返回 (logits, loss, present_kvs)
        """
        _, t = idx.size()
        # 若使用 KV Cache，当前输入 token 的起始绝对位置等于已缓存的历史长度
        start_pos = past_kvs[0][0].size(2) if past_kvs is not None else 0
        assert start_pos + t <= self.config.block_size, (
            f"无法前向传播总长度为 {start_pos + t} 的序列，"
            f"当前最大上下文长度 block_size 仅为 {self.config.block_size}"
        )

        # 切片获取当前区间 [start_pos, start_pos + t) 对应的 RoPE 旋转频率
        freqs_cos = self.freqs_cos[start_pos : start_pos + t]
        freqs_sin = self.freqs_sin[start_pos : start_pos + t]

        # 1. 词嵌入查询 (B, T) -> (B, T, n_embd)（位置信息不再加到此处，而由每层 RoPE 注入）
        x = self.transformer.drop(self.transformer.wte(idx))

        # 2. 依次通过 N 层现代 Transformer Block
        present_kvs = [] if use_cache else None
        for i, block in enumerate(self.transformer.h):
            past_kv = past_kvs[i] if past_kvs is not None else None
            x, present_kv = block(
                x, freqs_cos, freqs_sin, past_kv=past_kv, use_cache=use_cache
            )
            if use_cache:
                present_kvs.append(present_kv)

        # 3. 最终 RMSNorm 归一化
        x = self.transformer.norm_f(x)

        # 4. 计算词表 logits 与（可选的）交叉熵损失
        if targets is not None:
            logits = self.lm_head(x)  # (B, T, vocab_size)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # 推理微优化：只需对最后一个时间步计算 lm_head（使用 [-1] 保留时间维度 T=1）
            logits = self.lm_head(x[:, [-1], :])  # (B, 1, vocab_size)
            loss = None

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    def crop_block_size(self, block_size: int):
        """
        裁剪模型的最大上下文长度 (block_size)。
        由于本架构已用 RoPE 替代绝对位置编码 wpe，裁剪时只需截断预计算的 RoPE 频率表
        （以及非 Flash Attention 模式下的因果掩码 buffer）。
        """
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.freqs_cos = self.freqs_cos[:block_size]
        self.freqs_sin = self.freqs_sin[:block_size]
        for block in self.transformer.h:
            if hasattr(block.attn, "bias"):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    @classmethod
    def from_pretrained(cls, model_type: str, override_args: Optional[dict] = None):
        """
        提示：原版 GPT-2 预训练权重采用 LayerNorm + 绝对位置编码 (wpe) + GELU + Bias，
        与本文件的现代 LLM 架构（RMSNorm + RoPE + SwiGLU + QK-Norm）结构不兼容，
        因此无法直接加载 OpenAI GPT-2 权重；请使用 init_from='scratch' 从头训练，
        或加载本架构保存的 checkpoint (init_from='resume')。
        """
        raise NotImplementedError(
            f"现代 LLM 架构 (RMSNorm + RoPE + SwiGLU + GQA + QK-Norm) 与原版 '{model_type}' "
            f"权重结构不兼容，无法通过 from_pretrained 直接加载。请从头训练或加载本架构的 checkpoint。"
        )

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: Tuple[float, float],
        device_type: str,
    ):
        """
        配置 AdamW 优化器，并对参数实施精细化权重衰减分组（现代 LLM 训练标准实践）：
        - 2D 及以上张量（所有线性层矩阵权重、词嵌入矩阵）：应用 weight_decay。
        - 1D 张量（所有 RMSNorm 的缩放参数 weight、以及可能开启的偏置 bias）：不应用 weight_decay，
          防止权重衰减破坏归一化层的尺度调节能力。
        - 在 CUDA 设备上自动启用 PyTorch 融合版 Fused AdamW，大幅减少优化器步进的 kernel 启动开销。
        """
        # 收集所有需要梯度的参数（named_parameters 默认自动去重，安全兼容 Weight Tying）
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}

        decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
        )

        # 优先使用 CUDA Fused AdamW 以提升训练吞吐
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, **extra_args
        )
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter: int, dt: float) -> float:
        """
        估算模型浮点算力利用率 (Model FLOPs Utilization, MFU)，以 A100 bfloat16 峰值算力为基准。
        参考 PaLM 论文附录 B (https://arxiv.org/abs/2204.02311)：
            每 token 训练 FLOPs ≈ 6 * N + 12 * L * H * Q * T
        其中 6N 为所有矩阵乘法的正向 (2N) + 反向 (4N) 浮点运算量（已自动计入 SwiGLU 和 GQA 的真实参数量），
        12LHQT 为自注意力分数与加权求和的运算量。
        """
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter * (1.0 / dt)  # 实测每秒 FLOPs
        flops_promised = 312e12  # NVIDIA A100 bfloat16 峰值理论算力：312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        自回归文本生成（默认启用 KV Cache 将解码复杂度从 O(T^2) 降至 O(T)）。
        调用前请确保模型处于 model.eval() 模式。

        参数:
            idx: 初始提示词 token 序列，形状 (B, T_prompt)。
            max_new_tokens: 需要新生成的 token 数量。
            temperature: 采样温度；<= 0 时执行确定性贪婪解码 (Greedy Decoding)；
                         < 1 更保守确定，> 1 更具随机多样性。
            top_k: 可选 Top-K 截断，仅从概率最高的 k 个候选 token 中采样。
            top_p: 可选 Top-P (Nucleus) 核采样，仅从累计概率达到 top_p 的最小候选集中采样。
            use_cache: 是否启用 KV Cache 加速推理（默认 True）。

        返回:
            拼接新生成内容后的完整 token 序列，形状 (B, T_prompt + max_new_tokens)。
        """
        past_kvs = None

        for _ in range(max_new_tokens):
            if use_cache:
                if past_kvs is None:
                    # 第 1 步 (Prefill)：处理整个提示词（若超出 block_size 则保留末尾窗口）
                    idx_cond = (
                        idx
                        if idx.size(1) <= self.config.block_size
                        else idx[:, -self.config.block_size :]
                    )
                    logits, _, past_kvs = self(idx_cond, past_kvs=None, use_cache=True)
                else:
                    cache_len = past_kvs[0][0].size(2)
                    if cache_len < self.config.block_size:
                        # 后续步 (Decode)：仅送入刚生成的 1 个 token，复用历史 KV Cache
                        logits, _, past_kvs = self(
                            idx[:, -1:], past_kvs=past_kvs, use_cache=True
                        )
                    else:
                        # 长度达到 block_size 上限：丢弃过期缓存，按滑动窗口重新 Prefill 最新上下文
                        idx_cond = idx[:, -self.config.block_size :]
                        logits, _, past_kvs = self(
                            idx_cond, past_kvs=None, use_cache=True
                        )
            else:
                # 关闭 KV Cache 的朴素解码模式（每步重算全序列，便于调试或显存极受限场景）
                idx_cond = (
                    idx
                    if idx.size(1) <= self.config.block_size
                    else idx[:, -self.config.block_size :]
                )
                logits, _ = self(idx_cond)

            # 取出最后一个位置的词表 logits，形状 (B, vocab_size)
            logits = logits[:, -1, :]

            if temperature <= 0.0:
                # 贪婪解码：直接选取 logits 最大的 token
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # 温度缩放
                logits = logits / temperature

                # 可选 Top-K 过滤：将第 k 大之外的所有候选置为 -inf
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

                # 可选 Top-P (Nucleus) 核采样过滤
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        logits, descending=True, dim=-1
                    )
                    cumulative_probs = torch.cumsum(
                        F.softmax(sorted_logits, dim=-1), dim=-1
                    )
                    # 标记累计概率超过 top_p 的 token，并右移一位以确保至少保留概率最高的第 1 个 token
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                        ..., :-1
                    ].clone()
                    sorted_indices_to_remove[..., 0] = False
                    # 将过滤掩码映射回原始词表索引顺序
                    indices_to_remove = torch.zeros_like(
                        sorted_indices_to_remove
                    ).scatter_(1, sorted_indices, sorted_indices_to_remove)
                    logits = logits.masked_fill(indices_to_remove, float("-inf"))

                # 转为归一化概率分布并按多项分布采样下一个 token
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            # 将新生成的 token 追加到序列末尾，继续下一步生成
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
