import type { ZoomLevel } from 'visualdl-kit';

export interface CodeLineItem {
  ln: number;
  text: string;
}

export interface SubstepItem {
  label: string;
  activeLines: number[];
  caption: string;
}

export interface ExplainBullet {
  title: string;
  body: string;
}

export interface StepDefinition {
  id: string;
  shortTitle: string;
  title: string;
  level: ZoomLevel;
  levelLabel: string;
  lineRange: string;
  codeTitle: string;
  codeLines: CodeLineItem[];
  codeCallout: string;
  substeps: SubstepItem[];
  /** Pure LaTeX expression without surrounding $$ (rendered offline via visualdl-kit MathFormula) */
  tex: string;
  explain: ExplainBullet[];
  /** Short badge noting which VisualDL-Kit primitives power this step */
  kitPrimitives: string[];
}

export const LLM_STEPS: StepDefinition[] = [
  // ==========================================================================
  // STEP 1: 全局宏观总览 (L1)
  // ==========================================================================
  {
    id: 'macro-overview',
    shortTitle: '全局总览',
    title: '全局数据流总览：从 Token ID 到词表 Logits',
    level: 'L1',
    levelLabel: 'L1 宏观架构层',
    lineRange: 'L499–L558',
    codeTitle: 'model.py · GPT.forward',
    codeLines: [
      { ln: 499, text: 'def forward(self, idx, targets=None, past_kvs=None, use_cache=False):' },
      { ln: 517, text: '    _, t = idx.size()                              # idx: (B, T)' },
      { ln: 526, text: '    freqs_cos = self.freqs_cos[start_pos : start_pos + t]  # (T, D)' },
      { ln: 527, text: '    freqs_sin = self.freqs_sin[start_pos : start_pos + t]  # (T, D)' },
      { ln: 530, text: '    x = self.transformer.drop(self.transformer.wte(idx))   # (B, T, C)' },
      { ln: 534, text: '    for i, block in enumerate(self.transformer.h):         # × 12 层' },
      { ln: 536, text: '        x, present_kv = block(x, freqs_cos, freqs_sin, past_kv, use_cache)' },
      { ln: 543, text: '    x = self.transformer.norm_f(x)                         # (B, T, C)' },
      { ln: 547, text: '    logits = self.lm_head(x)                               # 训练: (B, T, V)' },
      { ln: 553, text: '    logits = self.lm_head(x[:, [-1], :])                   # 推理: (B, 1, V)' },
    ],
    codeCallout:
      '主干残差流 x 始终保持 (B, T, C) 穿过全部 12 层 Block；点击画布中 BlackBox 可直接裂开展开 L2 内部结构，或切换顶部 L1 / L2 / L3 缩放层级。',
    substeps: [
      {
        label: '① 输入与词嵌入',
        activeLines: [517, 526, 527, 530],
        caption:
          '整数索引 idx (B, T) 经 TokenizerEmbedding (wte) 查表升维，再经 DropoutGate 形成连续数据张量 x (B, T, C)。',
      },
      {
        label: '② ×12 残差主干',
        activeLines: [534, 536],
        caption:
          '数据张量 x 保持 (B, T, C=768) 穿过 12 个 Decoder Block（ResidualBridge 顶部无损高架旁路 + RMSNorm + 可展开 GQA BlackBox）。',
      },
      {
        label: '③ 输出词表投影',
        activeLines: [543, 547, 553],
        caption:
          '经 norm_f 后穿过扩张映射梯形 lm_head (768 → 50304) 得到词表 logits（与入口 wte 权重共享，Port Snap 自动校验端口契约）。',
      },
    ],
    tex: String.raw`\mathbf{idx} \in \mathbb{Z}^{B \times T} \xrightarrow{\text{wte}} \mathbf{X}^{(0)} \in \mathbb{R}^{B \times T \times C} \xrightarrow{\text{Block}_{1..12}} \mathbf{X}^{(12)} \in \mathbb{R}^{B \times T \times C} \xrightarrow{\text{lm\_head}} \mathbf{Z} \in \mathbb{R}^{B \times T \times V}`,
    explain: [
      {
        title: 'VisualDL-Kit 工程蓝图语义',
        body: '青色实线代表前向张量流，琥珀橙梯形斜率按对数比例编码维度扩张/压缩，顶部高架桥严格保持输入输出维度守恒。',
      },
      {
        title: 'L1 ↔ L2 ↔ L3 自由下钻',
        body: '悬停任意组件即可弹出 L3 数学公式与 HBM/SRAM 显存、FLOPs 估算；点击 BlackBox 可在画布内直接展开算子结构。',
      },
    ],
    kitPrimitives: ['Pipeline', 'TensorBlock', 'TokenizerEmbedding', 'DropoutGate', 'ResidualBridge', 'NormBlock', 'BlackBox', 'LearnableWeights'],
  },

  // ==========================================================================
  // STEP 2: 词嵌入查表 (L1 -> L3)
  // ==========================================================================
  {
    id: 'embedding',
    shortTitle: '词嵌入查表',
    title: '数据进入：wte 查表升维（无 wpe）',
    level: 'L1',
    levelLabel: 'L1 → L3 嵌入查表',
    lineRange: 'L433, L526–L530',
    codeTitle: 'model.py · wte & RoPE slice',
    codeLines: [
      { ln: 433, text: 'wte = nn.Embedding(config.vocab_size, config.n_embd)  # (50304, 768)' },
      { ln: 446, text: 'self.transformer.wte.weight = self.lm_head.weight     # 权重共享' },
      { ln: 517, text: '_, t = idx.size()                                     # B=2, T=4' },
      { ln: 526, text: 'freqs_cos = self.freqs_cos[start_pos : start_pos + t] # (4, 64)' },
      { ln: 527, text: 'freqs_sin = self.freqs_sin[start_pos : start_pos + t] # (4, 64)' },
      { ln: 529, text: '# 现代 LLM 已移除绝对位置编码 wpe，位置信息改由 RoPE 注入' },
      { ln: 530, text: 'x = self.transformer.drop(self.transformer.wte(idx))  # (2, 4, 768)' },
    ],
    codeCallout:
      'wte 将离散 Token ID（词表 50304）映射为 768 维连续向量；不再叠加 wpe，而是通过旁路切出 RoPE 旋转频率表 (T, D)。',
    substeps: [
      {
        label: '① 离散 ID 进入',
        activeLines: [517],
        caption: '输入数据张量 idx 形状为 (B, T)，每个位置存放一个词表整数编号。',
      },
      {
        label: '② wte 查表抽屉拼装',
        activeLines: [433, 530],
        caption: 'TokenizerEmbedding 查表柜按整数索引抽出对应 768 维行向量，经 Dropout 拼出 (B, T, C) 堆叠张量。',
      },
      {
        label: '③ 切出 RoPE 频率表',
        activeLines: [526, 527, 529],
        caption: '不叠加绝对位置编码 wpe，而是同步切出 freqs_cos/sin (T, D=64)，由下方 RoPECompass 频率旁路送入各层注意力。',
      },
    ],
    tex: String.raw`\mathbf{X}_{b, t, :} = \mathbf{W}_{\text{wte}}[\text{idx}_{b, t}, :] \in \mathbb{R}^{C}, \qquad \mathbf{freqs} \in \mathbb{R}^{T \times D}`,
    explain: [
      {
        title: '升维本质',
        body: '2D 整数索引矩阵 (B, T) 经 wte 查表升维为 3D 浮点张量 (B, T, 768)，同时与出口 lm_head 共享权重参数。',
      },
      {
        title: '无 wpe 设计',
        body: '移除固定长度绝对位置编码，改用 RoPE 旋转相位频率表，天然支持长上下文位置外推。',
      },
    ],
    kitPrimitives: ['TensorBlock', 'TokenizerEmbedding', 'DropoutGate', 'RoPECompass'],
  },

  // ==========================================================================
  // STEP 3: RMSNorm (L2 -> L3)
  // ==========================================================================
  {
    id: 'rmsnorm',
    shortTitle: 'RMSNorm',
    title: 'Pre-Norm：RMSNorm 均方根归一化',
    level: 'L2',
    levelLabel: 'L2 → L3 归一化算子',
    lineRange: 'L44–L56, L376',
    codeTitle: 'model.py · RMSNorm & Block',
    codeLines: [
      { ln: 48, text: 'self.weight = nn.Parameter(torch.ones(ndim))    # γ: (768,) 无 bias' },
      { ln: 50, text: 'def _norm(self, x):' },
      { ln: 52, text: '    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)' },
      { ln: 54, text: 'def forward(self, x):                           # x: (B, T, 768)' },
      { ln: 55, text: '    output = self._norm(x.float()).type_as(x)   # fp32 防溢出' },
      { ln: 56, text: '    return output * self.weight                 # 广播 (768,)' },
      { ln: 376, text: 'attn_out, _ = self.attn(self.attn_norm(x), ...) # 原 x 走上方残差' },
    ],
    codeCallout:
      '每个 token 的 768 维向量在 fp32 下沿最后一维归约为 1 个标量 RMS，归一化后按通道乘以 γ (768,)，原 x 走顶部残差高架桥。',
    substeps: [
      {
        label: '① 逐 Token 升 fp32 归约',
        activeLines: [52, 55],
        caption: 'NormBlock (RMSNorm) 沿特征轴 C=768 横向校准，下方展开 768 → 1 标量均方根归约与广播恢复过程。',
      },
      {
        label: '② 广播缩放 × γ (768)',
        activeLines: [48, 56, 376],
        caption: '归一化后乘以可学习缩放参数 γ (无 bias)，保持 (B, T, C) 送入注意力子层，原 x 通过 ResidualBridge 无损旁路直通。',
      },
    ],
    tex: String.raw`\text{RMS}(\mathbf{x}_{b,t}) = \sqrt{\frac{1}{C}\sum_{i=1}^{C} x_{b,t,i}^2 + \epsilon}, \qquad \mathbf{y}_{b,t} = \frac{\mathbf{x}_{b,t}}{\text{RMS}(\mathbf{x}_{b,t})} \odot \boldsymbol{\gamma}`,
    explain: [
      {
        title: '为何替代 LayerNorm',
        body: '省略减均值与偏置项，计算更轻、显存访存更少，在现代大模型中收敛效果持平或更优。',
      },
      {
        title: 'fp32 数值安全',
        body: 'bf16/fp16 下平方求和极易溢出，先升 float32 计算 rsqrt 再转回原精度是标准工程实践。',
      },
    ],
    kitPrimitives: ['TensorBlock', 'ResidualBridge', 'NormBlock', 'LearnableWeights', 'BlackBox'],
  },

  // ==========================================================================
  // STEP 4: GQA 线性投影 (L2 -> L3)
  // ==========================================================================
  {
    id: 'qkv-proj',
    shortTitle: 'QKV 投影',
    title: 'GQA 线性投影：Q / K / V 不对称映射',
    level: 'L2',
    levelLabel: 'L2 → L3 线性映射',
    lineRange: 'L191–L193, L235–L237',
    codeTitle: 'model.py · CausalSelfAttention',
    codeLines: [
      { ln: 185, text: 'self.head_dim = config.n_embd // self.n_head          # 768 / 12 = 64' },
      { ln: 187, text: 'self.n_rep = self.n_head // self.n_kv_head            # 12 / 4 = 3' },
      { ln: 191, text: 'self.q_proj = nn.Linear(768, 12 * 64, bias=False)     # 768 → 768' },
      { ln: 192, text: 'self.k_proj = nn.Linear(768,  4 * 64, bias=False)     # 768 → 256' },
      { ln: 193, text: 'self.v_proj = nn.Linear(768,  4 * 64, bias=False)     # 768 → 256' },
      { ln: 235, text: 'q = self.q_proj(x)   # (2, 4, 768) → (2, 4, 768)' },
      { ln: 236, text: 'k = self.k_proj(x)   # (2, 4, 768) → (2, 4, 256)' },
      { ln: 237, text: 'v = self.v_proj(x)   # (2, 4, 768) → (2, 4, 256)' },
    ],
    codeCallout:
      'VisualDL-Kit 的 LearnableWeights 梯形自动按输出维度绘制斜率：q_proj 保持等高 768→768，k_proj / v_proj 自动收缩为 768→256（1/3 宽）。',
    substeps: [
      {
        label: '① 输入分发给三组映射',
        activeLines: [191, 192, 193],
        caption: '归一化张量 x_norm (B, T, 768) 并行送入三组无偏置 LearnableWeights 映射梯形 W_q / W_k / W_v。',
      },
      {
        label: '② 产出不等宽的 Q / K / V',
        activeLines: [235, 236, 237],
        caption: 'Q 保持全宽 768 (12 Heads)，K 与 V 压缩至 256 (4 KV Heads)，为后续 KV Cache 显存降为 1/3 奠定基础。',
      },
    ],
    tex: String.raw`\mathbf{Q} = \mathbf{X}\mathbf{W}_Q^\top \in \mathbb{R}^{B \times T \times 768}, \qquad \mathbf{K},\, \mathbf{V} = \mathbf{X}\mathbf{W}_{K,V}^\top \in \mathbb{R}^{B \times T \times 256}`,
    explain: [
      {
        title: 'GQA 核心权衡',
        body: '保留 12 个 Query 头维持多视角查询能力，将 Key / Value 压缩为 4 组，推理期 KV Cache 显存与带宽直降 3×。',
      },
      {
        title: '全无 Bias 线性层',
        body: '现代 LLM 投影矩阵统一设置 bias=False，L3 卡片可实时查看每路投影的精确参数显存与 FLOPs。',
      },
    ],
    kitPrimitives: ['Pipeline', 'TensorBlock', 'LearnableWeights'],
  },

  // ==========================================================================
  // STEP 5: .view() 切分 + .transpose(1, 2) 换轴 (L3)
  // ==========================================================================
  {
    id: 'split-transpose',
    shortTitle: '分头与转置',
    title: '张量变形：.view() 切分多头 + .transpose(1, 2) 换轴',
    level: 'L3',
    levelLabel: 'L3 张量变形算子',
    lineRange: 'L235–L237',
    codeTitle: 'model.py · Multi-Head Reshape',
    codeLines: [
      { ln: 232, text: 'B, T, C = x.size()                     # B=2, T=4, C=768' },
      { ln: 235, text: 'q = self.q_proj(x).view(B, T, 12, 64).transpose(1, 2)' },
      { ln: 235, text: '#   (2, 4, 768) ─view→ (2, 4, 12, 64) ─transpose→ (2, 12, 4, 64)' },
      { ln: 236, text: 'k = self.k_proj(x).view(B, T,  4, 64).transpose(1, 2)' },
      { ln: 236, text: '#   (2, 4, 256) ─view→ (2, 4,  4, 64) ─transpose→ (2,  4, 4, 64)' },
      { ln: 237, text: 'v = self.v_proj(x).view(B, T,  4, 64).transpose(1, 2)' },
    ],
    codeCallout:
      '矩阵乘法 @ 只作用在最后两维；通过零拷贝 .view() 与 .transpose(1, 2)，把 Head 轴提到外层批维度，使每个头独立拥有 (T, D) 矩阵。',
    substeps: [
      {
        label: '① 投影后的连续张量',
        activeLines: [232],
        caption: '以 4 个 KV 头 (H_kv·D = 256) 为例：输入是 3D 张量 [B, T, 256]，4 个头的特征紧挨在末维内部。',
      },
      {
        label: '② view() 沿特征维切分',
        activeLines: [235, 236],
        caption: '.view(B, T, 4, 64) 零拷贝将末维拆成 H_kv=4 与 D=64，张量由 3D 升阶为 4D [B, T, H_kv, D]。',
      },
      {
        label: '③ transpose(1,2) 换轴成阵',
        activeLines: [235, 236, 237],
        caption: '交换 T 与 H_kv 轴！输出 [B, H_kv, T, D] 的大括号维度变为厚度 B, H_kv、高 T、宽 D=64。',
      },
    ],
    tex: String.raw`(B, T, H\cdot D) \xrightarrow{\text{view}} (B, T, H, D) \xrightarrow{\text{transpose}(1,2)} (B, H, T, D)`,
    explain: [
      {
        title: 'Zero-Copy 纯视图操作',
        body: 'view 与 transpose 不拷贝底层显存数据，仅重写张量 shape 与 stride 元信息（L3 内存墙标注 Zero-Copy）。',
      },
      {
        title: 'Port Snap 阶数契约',
        body: '每个算子显式声明输入/输出形状，保证 3D → 4D 变形与换轴的每条连接线都通过端口形状校验。',
      },
    ],
    kitPrimitives: ['TensorBlock', 'BlackBox (Zero-Copy View)', 'PortConnector'],
  },

  // ==========================================================================
  // STEP 6: QK-Norm + RoPE rotate_half (L3)
  // ==========================================================================
  {
    id: 'qknorm-rope',
    shortTitle: 'QK-Norm + RoPE',
    title: 'QK-Norm 与 RoPE：对半切分翻转与二维旋转',
    level: 'L3',
    levelLabel: 'L3 位置编码算子',
    lineRange: 'L108–L111, L138–L139, L240–L245',
    codeTitle: 'model.py · QK-Norm & RoPE',
    codeLines: [
      { ln: 240, text: 'if self.q_norm is not None:             # 先沿 head_dim=64 做 RMSNorm' },
      { ln: 241, text: '    q, k = self.q_norm(q), self.k_norm(k)' },
      { ln: 245, text: 'q, k = apply_rotary_emb(q, k, freqs_cos, freqs_sin)' },
      { ln: 108, text: 'def rotate_half(x):                     # 沿 D=64 从中间切开' },
      { ln: 110, text: '    x1, x2 = x[..., :32], x[..., 32:]   # 前 32 维 | 后 32 维' },
      { ln: 111, text: '    return torch.cat((-x2, x1), dim=-1) # 取负互换再拼接 → 64' },
      { ln: 138, text: 'q_out = (q.float() * cos + rotate_half(q.float()) * sin).type_as(q)' },
    ],
    codeCallout:
      '先沿单头特征维 D=64 做 QK-Norm 稳定模长，再经 rotate_half 与 RoPECompass 二维相位罗盘按位置 m 施加几何旋转。',
    substeps: [
      {
        label: '① QK-Norm 稳定向量模长',
        activeLines: [240, 241],
        caption: 'NormBlock 沿单头特征维 D=64 执行 RMSNorm，抑制深层注意力 logits 爆炸（V 不做 QK-Norm 和 RoPE）。',
      },
      {
        label: '② rotate_half 对半切分互换',
        activeLines: [108, 110, 111],
        caption: '将 D=64 对半切为 [x1(32) | x2(32)]，后半取负互换拼成 [-x2 | x1]，保持维度不变。',
      },
      {
        label: '③ RoPE 罗盘按位置 m 旋转',
        activeLines: [245, 138],
        caption: '拖动上方位置滑块 m，观察 RoPECompass 中高频维度指针快转、低频维度指针慢转的真实几何频率 θ_i = 10000^(-2i/D)。',
      },
    ],
    tex: String.raw`\text{RoPE}(\mathbf{x}, m) = \mathbf{x} \odot \cos(m\boldsymbol{\theta}) + \text{rotate\_half}(\mathbf{x}) \odot \sin(m\boldsymbol{\theta}), \qquad \langle R_m\mathbf{q}, R_n\mathbf{k}\rangle = \mathbf{q}^\top R_{n-m}\mathbf{k}`,
    explain: [
      {
        title: '正交保范数旋转',
        body: '先做 QK-Norm 再施加 RoPE，既稳定向量模长，又不破坏成对维度的 2D 旋转正交对称性。',
      },
      {
        title: '交互式相位罗盘',
        body: 'VisualDL-Kit 的 RoPECompass 根据实时位置 m 计算并动画旋转各频率通道指针，直观展现相对位置编码。',
      },
    ],
    kitPrimitives: ['TensorBlock', 'NormBlock', 'BlackBox', 'RoPECompass'],
  },

  // ==========================================================================
  // STEP 7: KV Cache 拼接 + GQA repeat_kv (L3)
  // ==========================================================================
  {
    id: 'kv-cache-gqa',
    shortTitle: 'KV Cache + GQA',
    title: '先沿时间轴缓存拼接，再 repeat_kv 扩展头数',
    level: 'L3',
    levelLabel: 'L3 拼接与广播算子',
    lineRange: 'L159–L163, L250–L258',
    codeTitle: 'model.py · KV Cache & repeat_kv',
    codeLines: [
      { ln: 250, text: 'if past_kv is not None:                    # 推理 Decode 阶段' },
      { ln: 252, text: '    k = torch.cat((past_k, k), dim=2)      # 沿时间轴 dim=2 拼接!' },
      { ln: 253, text: '    v = torch.cat((past_v, v), dim=2)      # (B, 4, 3+1, 64)' },
      { ln: 254, text: 'present_kv = (k, v) if use_cache else None # 在 4 头状态下缓存(省3×显存)' },
      { ln: 257, text: 'k_attn = repeat_kv(k, self.n_rep)          # n_rep = 12 // 4 = 3' },
      { ln: 160, text: '# repeat_kv 内部零拷贝扩展 + 重塑:' },
      { ln: 161, text: 'x[:, :, None, :, :].expand(B, 4, 3, T_k, 64).reshape(B, 12, T_k, 64)' },
    ],
    codeCallout:
      '黄金顺序：先在 H_kv=4 状态下做 torch.cat(dim=2) 并落盘 present_kv，最后才调用 repeat_kv(×3) 扩展至 12 头对齐 Q。',
    substeps: [
      {
        label: '① 沿时间轴拼接 KV Cache',
        activeLines: [250, 252, 253, 254],
        caption: '历史 past_k [B, 4, T_past, 64] 与新 token 沿时间轴 dim=2 拼接为 [B, 4, T_k, 64]，在 4 头紧凑态直接缓存。',
      },
      {
        label: '② expand(×3) 分组广播',
        activeLines: [160, 161],
        caption: 'repeat_kv 利用 expand 做零拷贝广播，每组 KV 头共享给 3 个 Query 头（n_rep = 12 / 4 = 3）。',
      },
      {
        label: '③ reshape 对齐 12 个 Q 头',
        activeLines: [257, 161],
        caption: '展平头维产出 k_attn [B, H=12, T_k, 64]，端口契约与 12 个 Query 头严格对齐。',
      },
    ],
    tex: String.raw`(B, 4, T_{\text{past}}, 64) \mathbin{\Vert}_{\text{dim}=2} (B, 4, 1, 64) \to (B, 4, T_k, 64) \xrightarrow{\text{repeat\_kv}(\times 3)} (B, 12, T_k, 64)`,
    explain: [
      {
        title: '3× 显存带宽红利',
        body: '自回归 Decode 阶段受限于 HBM 带宽，缓存 4 头而非 12 头使每步 KV 读取量直降 66.7%。',
      },
      {
        title: '非参数零拷贝扩展',
        body: 'cat 与 repeat_kv 不引入额外可学习权重，Port Snap 管线清晰验证 [B,4,3,64] → [B,4,4,64] → [B,12,4,64]。',
      },
    ],
    kitPrimitives: ['TensorBlock', 'BlackBox (KV Cache / repeat_kv)', 'PortConnector'],
  },

  // ==========================================================================
  // STEP 8: 因果注意力与多头回拼残差 (L3 -> L2)
  // ==========================================================================
  {
    id: 'attention-merge',
    shortTitle: '注意力与回拼',
    title: '因果注意力计算、多头反向拼接与 o_proj 融合',
    level: 'L3',
    levelLabel: 'L3 → L2 注意力与回拼',
    lineRange: 'L267–L304, L382',
    codeTitle: 'model.py · SDPA & Merge Heads',
    codeLines: [
      { ln: 267, text: 'y = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)' },
      { ln: 287, text: '# 等价于: att = softmax(mask(q @ k_attn.T / sqrt(64)))  # (2, 12, 4, 4)' },
      { ln: 299, text: '#         y = att @ v_attn                              # (2, 12, 4, 64)' },
      { ln: 302, text: 'y = y.transpose(1, 2).contiguous().view(B, T, C)' },
      { ln: 302, text: '#   (2, 12, 4, 64) ─transpose+view→ (2, 4, 768)' },
      { ln: 303, text: 'y = self.resid_dropout(self.o_proj(y))   # 映射 768 → 768' },
      { ln: 382, text: 'x = x + attn_out                         # 汇入主残差流 (2, 4, 768)' },
    ],
    codeCallout:
      'SoftmaxFunnel 直观呈现因果掩码后的恒定 1.0 零和概率分配；随后多头经 transpose+contiguous+view 拼回 (B, T, 768) 并经 o_proj 融合。',
    substeps: [
      {
        label: '① 因果注意力权重 (Softmax 漏斗)',
        activeLines: [267, 287],
        caption: 'Q@Kᵀ/√64 施加因果掩码后进入 SoftmaxFunnel 零和分流漏斗（未来位置权重严格归零），产出 [B, H, T, T_k] 权重。',
      },
      {
        label: '② 加权聚合 V → 分头输出',
        activeLines: [267, 299],
        caption: 'Attn [B, H, T, T_k] 与 V [B, H, T_k, D] 相乘聚合上下文，每个头输出独立的 [B, H, T, D] 特征。',
      },
      {
        label: '③ 反向拼接 → o_proj → +x',
        activeLines: [302, 303, 382],
        caption: '12 头经 merge_heads 拼回 [B, T, 768]，穿过 LearnableWeights (W_O) 与 DropoutGate 汇入主残差流。',
      },
    ],
    tex: String.raw`\mathbf{Y}_{\text{heads}} = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{D}} + \mathbf{M}\right)\mathbf{V} \in \mathbb{R}^{B \times H \times T \times D} \xrightarrow{\text{merge}} \mathbb{R}^{B \times T \times C} \xrightarrow{\mathbf{W}_O} \mathbf{X} + \mathbf{Y}`,
    explain: [
      {
        title: '为何需要 .contiguous()',
        body: 'transpose 后物理内存步长不再连续，必须先重排连续内存，再执行 .view(B, T, C) 合并 12 个头。',
      },
      {
        title: '零和 Softmax 与温度调节',
        body: 'SoftmaxFunnel 出口总宽度恒等于 1.0，可交互调节缩放温度实时观察注意力尖锐度变化。',
      },
    ],
    kitPrimitives: ['TensorBlock', 'SoftmaxFunnel', 'BlackBox', 'LearnableWeights', 'DropoutGate'],
  },

  // ==========================================================================
  // STEP 9: SwiGLU 门控前馈网络 (L2 -> L3)
  // ==========================================================================
  {
    id: 'swiglu',
    shortTitle: 'SwiGLU FFN',
    title: 'SwiGLU 前馈网络：768 → 2048 双路扩张与压缩',
    level: 'L2',
    levelLabel: 'L2 → L3 门控前馈层',
    lineRange: 'L332–L344, L383',
    codeTitle: 'model.py · SwiGLU & Block',
    codeLines: [
      { ln: 332, text: 'hidden_dim = int(2 * (4 * 768) / 3)           # 8/3 × 768 = 2048' },
      { ln: 337, text: 'self.w_gate = nn.Linear(768, 2048, bias=False)# 扩张梯形 768 → 2048' },
      { ln: 338, text: 'self.w_up   = nn.Linear(768, 2048, bias=False)# 扩张梯形 768 → 2048' },
      { ln: 340, text: 'self.w_down = nn.Linear(2048, 768, bias=False)# 压缩梯形 2048 → 768' },
      { ln: 344, text: 'out = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))' },
      { ln: 383, text: 'x = x + self.mlp(self.ffn_norm(x))            # 汇入主残差流' },
    ],
    codeCallout:
      'ResidualBridge 包裹整段 FFN：左梯形 w_gate/w_up 自动外张 (768→2048)，SiLU 门控相乘后由右梯形 w_down 收束回 (2048→768) 与主残差流汇合。',
    substeps: [
      {
        label: '① 双路扩张 (768 → 2048)',
        activeLines: [332, 337, 338],
        caption: 'x 经 ffn_norm (RMSNorm) 后穿过外张梯形 W_gate / W_up，特征维由 C=768 扩张至 H_ffn=2048。',
      },
      {
        label: '② SiLU 门控逐元素相乘 ⊙',
        activeLines: [344],
        caption: 'Gate 支路经 SiLU 非线性激活作为动态门控，与 Up 支路逐元素相乘 ⊙ 得到 [B, T, 2048] 隐藏表示。',
      },
      {
        label: '③ w_down 压缩 (2048 → 768)',
        activeLines: [340, 344, 383],
        caption: '穿过收束梯形 w_down (2048 → 768) 回到特征维 768，在 ResidualBridge 末端 ⊕ 与顶部直通残差相加。',
      },
    ],
    tex: String.raw`\text{SwiGLU}(\mathbf{x}) = \Big(\text{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}\mathbf{W}_{\text{up}}^\top)\Big)\mathbf{W}_{\text{down}}^\top, \qquad 768 \to 2048 \to 768`,
    explain: [
      {
        title: '等效参数量与硬件对齐',
        body: '3 矩阵 3×768×2048 与传统 2 矩阵 2×768×3072 参数量完全一致，且 2048 为 256 倍数充分适配 Tensor Core。',
      },
      {
        title: '对称梯形 + 残差高架桥',
        body: '在 ResidualBridge 内部，扩张与压缩梯形左右对称，高架桥自动校验两端形状守恒 [B, T, C] == [B, T, C]。',
      },
    ],
    kitPrimitives: ['TensorBlock', 'ResidualBridge', 'NormBlock', 'LearnableWeights', 'BlackBox (ffn)'],
  },

  // ==========================================================================
  // STEP 10: 输出头与训练/推理分流 (L1 宏观闭环)
  // ==========================================================================
  {
    id: 'output-loop',
    shortTitle: '输出与闭环',
    title: '数据输出：lm_head 扩张投影与训练 / 推理分流',
    level: 'L1',
    levelLabel: 'L1 输出与自回归闭环',
    lineRange: 'L543–L558, L711–L750',
    codeTitle: 'model.py · lm_head & generate',
    codeLines: [
      { ln: 543, text: 'x = self.transformer.norm_f(x)                        # (2, 4, 768)' },
      { ln: 546, text: 'if targets is not None:                               # 【训练模式】' },
      { ln: 547, text: '    logits = self.lm_head(x)                          # 768 → 50304' },
      { ln: 548, text: '    loss = F.cross_entropy(logits.view(-1, 50304), targets.view(-1))' },
      { ln: 551, text: 'else:                                                 # 【推理模式】' },
      { ln: 553, text: '    logits = self.lm_head(x[:, [-1], :])              # 仅末位 (2, 1, 50304)' },
      { ln: 747, text: 'idx_next = torch.multinomial(F.softmax(logits, -1), 1)# 采样 (2, 1)' },
      { ln: 750, text: 'idx = torch.cat((idx, idx_next), dim=1)               # (2, 4) → (2, 5)' },
    ],
    codeCallout:
      '训练阶段衔接 LossTarget → BackpropWave → OptimizerBlock (AdamW) 完成闭环；推理阶段切出末位 x[:, [-1], :] 经 SoftmaxFunnel → SamplerDial 采样出新 Token。',
    substeps: [
      {
        label: '① 训练模式：全序列 Loss 与优化闭环',
        activeLines: [543, 546, 547, 548],
        caption: '全序列经 lm_head (768 → 50304) 送入 LossTarget (CrossEntropy)，再由 BackpropWave 反向传梯与 AdamW 优化器更新参数。',
      },
      {
        label: '② 推理微优化：仅切最后 1 行',
        activeLines: [543, 551, 553],
        caption: 'x[:, [-1], :] 将时间维由 T 切薄为 1，再进入巨大的 lm_head 词表投影梯形，算力立省 (T-1)/T！',
      },
      {
        label: '③ Top-P 采样与自回归闭环',
        activeLines: [747, 750],
        caption: '末位 logits 经 SoftmaxFunnel 温度缩放与 SamplerDial 准星塌缩，采样出 idx_next [B, 1] 拼回输入序列。',
      },
    ],
    tex: String.raw`\text{训练：}(B, T, 768) \xrightarrow{\text{lm\_head}} (B, T, 50304) \to \mathcal{L} \in \mathbb{R}, \qquad \text{推理：}(B, 1, 768) \xrightarrow{\text{lm\_head}} (B, 1, 50304) \xrightarrow{\text{sample}} (B, 1)`,
    explain: [
      {
        title: '训练 vs 推理双闭环',
        body: 'VisualDL-Kit 将 LossTarget 靶心、BackpropWave 梯度波、AdamW 液压优化器与 SamplerDial 采样准星纳入同一套视觉语法。',
      },
      {
        title: '列表切片保秩细节',
        body: 'x[:, [-1], :] 使用列表 [-1] 保留长度为 1 的时间维，输出规范 3D 张量 [B, 1, V] 以维持 Port Snap 秩一致。',
      },
    ],
    kitPrimitives: ['NormBlock', 'LearnableWeights', 'LossTarget', 'BackpropWave', 'OptimizerBlock', 'SoftmaxFunnel', 'SamplerDial'],
  },
];
