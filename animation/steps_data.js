/**
 * 10 个递进演示步骤的数据定义（与 ../model.py 行号严格对应）
 * 保持文字极简、公式清晰，配合右侧“数据矩形(大括号) + 映射梯形(两端维度)”动态图解。
 */

window.LLM_STEPS = [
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
      { ln: 553, text: '    logits = self.lm_head(x[:, [-1], :])                   # 推理: (B, 1, V)' }
    ],
    codeCallout: '主干残差流 <code>x</code> 始终保持 <code>(B, T, C)</code> 穿过全部 12 层 Block；线性映射（梯形）只改变最后一维 <code>C</code>，位置信息由 RoPE 在注意力层注入。',
    substeps: [
      {
        label: '① 输入与词嵌入',
        activeLines: [517, 526, 527, 530],
        caption: '整数索引 <code>idx (T×1)</code> 经 <code>wte</code> 映射为连续数据张量 <code>x (T×768)</code>，点击图中任意模块可直接跳转。'
      },
      {
        label: '② ×12 残差主干',
        activeLines: [534, 536],
        caption: '数据张量 <code>x</code> 保持 <code>(T=4, C=768)</code> 穿过 12 个 Decoder Block（每层含 RMSNorm → GQA+RoPE → SwiGLU）。'
      },
      {
        label: '③ 输出词表投影',
        activeLines: [543, 547, 553],
        caption: '经 <code>norm_f</code> 后通过扩张映射 <code>lm_head (768 → 50304)</code> 得到词表 logits（与入口 <code>wte</code> 权重共享）。'
      }
    ],
    latex: `$$\\mathbf{idx} \\in \\mathbb{Z}^{B \\times T} \\xrightarrow{\\text{wte}} \\mathbf{X}^{(0)} \\in \\mathbb{R}^{B \\times T \\times C} \\xrightarrow{\\text{Block}_{1..12}} \\mathbf{X}^{(12)} \\in \\mathbb{R}^{B \\times T \\times C} \\xrightarrow{\\text{lm\\_head}} \\mathbf{Z} \\in \\mathbb{R}^{B \\times T \\times V}$$`,
    explain: `<ul>
      <li><b>图形约定</b>：<b>矩形 + 大括号</b>表示数据张量的长宽含义；<b>梯形 + 两端数字</b>表示特征维度的映射（扩张/压缩）。</li>
      <li><b>形状守恒</b>：所有 Block 的输入与输出严格保持 <code>(B, T, C)</code>，保证残差直连 <code>x + sublayer(x)</code> 无缝相加。</li>
    </ul>`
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
      { ln: 530, text: 'x = self.transformer.drop(self.transformer.wte(idx))  # (2, 4, 768)' }
    ],
    codeCallout: '<code>wte</code> 将离散的 Token ID（词表规模 50304）映射为 768 维连续向量；每个整数直接抽取对应行，拼出 <code>(B=2, T=4, C=768)</code>。',
    substeps: [
      {
        label: '① 离散 ID 进入',
        activeLines: [517],
        caption: '输入数据张量 <code>idx</code> 形状为 <code>(B=2, T=4)</code>，每个位置存放一个词表整数编号。'
      },
      {
        label: '② wte 映射抽行拼装',
        activeLines: [433, 530],
        caption: '<code>wte</code> 将每个离散索引映射到 <code>C=768</code> 维特征空间，4 个 token 的行向量堆叠成 <code>(T=4, C=768)</code> 矩形。'
      },
      {
        label: '③ 切出 RoPE 频率表',
        activeLines: [526, 527, 529],
        caption: '不叠加 <code>wpe</code>，而是同步切出 <code>freqs_cos/sin (T=4, D=64)</code>，送入后续每层注意力。'
      }
    ],
    latex: `$$\\mathbf{X}_{b, t, :} = \\mathbf{W}_{\\text{wte}}[\\text{idx}_{b, t}, :] \\in \\mathbb{R}^{C}, \\qquad \\mathbf{freqs} \\in \\mathbb{R}^{T \\times D}$$`,
    explain: `<ul>
      <li><b>升维本质</b>：2D 整数矩阵 <code>(B, T)</code> 经 <code>wte</code> 查表映射为 3D 浮点张量 <code>(B, T, 768)</code>。</li>
      <li><b>无 wpe 设计</b>：移除固定长度的绝对位置嵌入，为长上下文外推打下基础。</li>
    </ul>`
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
      { ln: 376, text: 'attn_out, _ = self.attn(self.attn_norm(x), ...) # 原 x 走上方残差' }
    ],
    codeCallout: '每个 token 的 <code>768</code> 维向量在 <code>fp32</code> 下沿最后一维归约为 1 个标量 <code>RMS</code>，归一化后再按通道乘以 <code>γ (768,)</code>，不改变张量形状。',
    substeps: [
      {
        label: '① 逐 Token 升 fp32 归约',
        activeLines: [52, 55],
        caption: '<code>mean(-1, keepdim=True)</code> 将每行 <code>768</code> 维收敛为 <code>1</code> 个标量均方根（收束梯形 <code>768 → 1</code>），各 token 彼此独立。'
      },
      {
        label: '② 广播缩放 × γ (768)',
        activeLines: [48, 56, 376],
        caption: '标量倒数广播回 <code>768</code> 维并乘以可学习权重 <code>γ</code>（展开梯形 <code>1 → 768</code>），输出保持 <code>(T=4, C=768)</code>，原 <code>x</code> 走顶部残差路。'
      }
    ],
    latex: `$$\\text{RMS}(\\mathbf{x}_{b,t}) = \\sqrt{\\frac{1}{C}\\sum_{i=1}^{C} x_{b,t,i}^2 + \\epsilon}, \\qquad \\mathbf{y}_{b,t} = \\frac{\\mathbf{x}_{b,t}}{\\text{RMS}(\\mathbf{x}_{b,t})} \\odot \\boldsymbol{\\gamma}$$`,
    explain: `<ul>
      <li><b>为何替代 LayerNorm</b>：去掉减均值与偏置项，算子更轻更快，效果持平或略优。</li>
      <li><b>数值安全</b>：半精度平方求和极易溢出，升 <code>float32</code> 归一化后再转回 <code>bf16/fp16</code> 是现代 LLM 标配。</li>
    </ul>`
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
      { ln: 237, text: 'v = self.v_proj(x)   # (2, 4, 768) → (2, 4, 256)' }
    ],
    codeCallout: '梯形直观展示维度变化：<code>q_proj</code> 保持 <code>768 → 768</code>（12 头），而 <code>k_proj / v_proj</code> 收缩为 <code>768 → 256</code>（4 头，宽仅 1/3）。',
    substeps: [
      {
        label: '① 输入分发给三组映射',
        activeLines: [191, 192, 193],
        caption: '归一化后的数据矩形 <code>x_norm (T=4, C=768)</code> 同时进入三个无偏置线性映射梯形。'
      },
      {
        label: '② 产出不等宽的 Q / K / V',
        activeLines: [235, 236, 237],
        caption: '<code>Q</code> 矩形保持全宽 <code>768</code>，<code>K</code> 与 <code>V</code> 矩形宽度压缩至 <code>256</code>（1/3），直接奠定 GQA 省显存基础。'
      }
    ],
    latex: `$$\\mathbf{Q} = \\mathbf{X}\\mathbf{W}_Q^\\top \\in \\mathbb{R}^{B \\times T \\times 768}, \\qquad \\mathbf{K},\\, \\mathbf{V} = \\mathbf{X}\\mathbf{W}_{K,V}^\\top \\in \\mathbb{R}^{B \\times T \\times 256}$$`,
    explain: `<ul>
      <li><b>GQA 核心权衡</b>：保留 12 个 Query 头维持查询视角，把 Key/Value 压缩为 4 组，后续 KV Cache 显存直降 3 倍。</li>
      <li><b>全无 Bias</b>：现代 LLM 线性层默认 <code>bias=False</code>，减少访存与冗余参数。</li>
    </ul>`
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
      { ln: 237, text: 'v = self.v_proj(x).view(B, T,  4, 64).transpose(1, 2)' }
    ],
    codeCallout: '矩阵乘法 <code>@</code> 只作用在最后两维；必须用 <code>transpose(1, 2)</code> 把 <code>Head</code> 轴提到前面，让每个头独立拥有一块 <code>(T, D)</code> 数据矩形。',
    substeps: [
      {
        label: '① 投影后的连续矩形',
        activeLines: [232],
        caption: '以 4 个 KV 头 (<code>C=256</code>) 为例：4 个头的特征紧挨在每行（Token）内部，整体是 <code>(T=4, C=256)</code> 矩形。'
      },
      {
        label: '② view() 沿特征维切分',
        activeLines: [235, 236],
        caption: '<code>.view(B, T, 4, 64)</code> 在每个 Token 内部沿宽度切出 4 块 <code>D=64</code>，大括号宽度拆分为 <code>4 × 64</code>。'
      },
      {
        label: '③ transpose(1,2) 换轴成阵',
        activeLines: [235, 236, 237],
        caption: '交换 <code>T</code> 与 <code>H</code> 轴！同色块聚合成 4 个独立的 <code>(T=4, D=64)</code> 数据矩形，<code>H=4</code> 成为外层批维度。'
      }
    ],
    latex: `$$(B, T, H\\cdot D) \\xrightarrow{\\text{view}} (B, T, H, D) \\xrightarrow{\\text{transpose}(1,2)} (B, H, T, D)$$`,
    explain: `<ul>
      <li><b>纯视图操作</b>：<code>view</code> 与 <code>transpose</code> 不改变元素数值，只改变张量维度排布与索引步长。</li>
      <li><b>注意大括号变化</b>：外层大括号从“按 Token 行排布”切换为“按 Head 独立分块，每块高 <code>T=4</code>、宽 <code>D=64</code>”。</li>
    </ul>`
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
      { ln: 138, text: 'q_out = (q.float() * cos + rotate_half(q.float()) * sin).type_as(q)' }
    ],
    codeCallout: '先对每个头的 <code>64</code> 维向量做 <code>QK-Norm</code> 稳定模长，再将 <code>64</code> 对半拆成 <code>[x1(32) | x2(32)]</code>，互换取负为 <code>[-x2 | x1]</code> 后按位置 <code>m</code> 旋转。',
    substeps: [
      {
        label: '① QK-Norm 稳定向量模长',
        activeLines: [240, 241],
        caption: '沿单头特征维 <code>D=64</code> 做 RMSNorm，抑制深层注意力分数爆炸（<code>V</code> 不做 QK-Norm 和 RoPE）。'
      },
      {
        label: '② rotate_half 对半切分互换',
        activeLines: [108, 110, 111],
        caption: '将 <code>D=64</code> 从正中切开：后半 <code>x2(32)</code> 取负滑到左侧，前半 <code>x1(32)</code> 滑到右侧，拼成 <code>[-x2 | x1]</code>。'
      },
      {
        label: '③ 按位置 m 施加旋转角',
        activeLines: [245, 138],
        caption: '与 <code>cos/sin(mθ)</code> 逐元素相乘相加；位置 <code>m=0,1,2,3</code> 顺次旋转 <code>0, θ, 2θ, 3θ</code>，点积只依赖相对距离 <code>m-n</code>。'
      }
    ],
    latex: `$$\\text{RoPE}(\\mathbf{x}, m) = \\mathbf{x} \\odot \\cos(m\\boldsymbol{\\theta}) + \\text{rotate\\_half}(\\mathbf{x}) \\odot \\sin(m\\boldsymbol{\\theta}), \\qquad \\langle R_m\\mathbf{q}, R_n\\mathbf{k}\\rangle = \\mathbf{q}^\\top R_{n-m}\\mathbf{k}$$`,
    explain: `<ul>
      <li><b>形状守恒</b>：经过 QK-Norm 和 RoPE 后，Q 仍为 <code>(2, 12, T, 64)</code>，K 仍为 <code>(2, 4, T, 64)</code>。</li>
      <li><b>为何先 Norm 再 RoPE</b>：RoPE 是保范数正交变换，先归一化可避免 RMSNorm 通道权重破坏成对旋转对称性。</li>
    </ul>`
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
      { ln: 161, text: 'x[:, :, None, :, :].expand(B, 4, 3, T_k, 64).reshape(B, 12, T_k, 64)' }
    ],
    codeCallout: '<strong>黄金顺序</strong>：先在 <code>H_kv=4</code> 状态下做 <code>torch.cat(dim=2)</code> 并缓存，最后才调用 <code>repeat_kv</code> 扩展到 12 头对齐 <code>Q</code>，从而让 KV Cache 显存降为 1/3。',
    substeps: [
      {
        label: '① 沿时间轴拼接 KV Cache',
        activeLines: [250, 252, 253, 254],
        caption: '新 token 的 <code>k_new (4×1)</code> 平滑拼到历史 <code>past_k (4×3)</code> 右侧，形成 <code>(H_kv=4, T_k=4)</code> 数据矩形并缓存。'
      },
      {
        label: '② expand(×3) 分组广播',
        activeLines: [160, 161],
        caption: '每组 KV 头零拷贝扩展为 3 份，形状从 <code>(4, T_k, 64)</code> 变为 <code>(4 组 × 3 份, T_k, 64)</code>。'
      },
      {
        label: '③ reshape 对齐 12 个 Q 头',
        activeLines: [257, 161],
        caption: '展平头维得到 <code>k_attn (H=12, T_k=4, D=64)</code>，与 12 个 Query 头逐一配对。'
      }
    ],
    latex: `$$(B, 4, T_{\\text{past}}, 64) \\mathbin{\\Vert}_{\\text{dim}=2} (B, 4, 1, 64) \\to (B, 4, T_k, 64) \\xrightarrow{\\text{repeat\\_kv}(\\times 3)} (B, 12, T_k, 64)$$`,
    explain: `<ul>
      <li><b>3× 显存带宽红利</b>：自回归解码是显存带宽瓶颈，缓存 4 头而非 12 头使每步读取量直降 66.7%。</li>
      <li><b>非参数操作</b>：<code>cat</code> 与 <code>repeat_kv</code> 是纯张量拼接/视图广播，不引入额外权重矩阵。</li>
    </ul>`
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
      { ln: 382, text: 'x = x + attn_out                         # 汇入主残差流 (2, 4, 768)' }
    ],
    codeCallout: '<code>transpose(1,2).contiguous().view(B,T,768)</code> 是第 5 步的逆过程：把各头输出重新并排拼成一整块 <code>(T=4, C=768)</code> 矩形，再经 <code>o_proj</code> 梯形跨头融合。',
    substeps: [
      {
        label: '① 因果注意力权重 (4×4)',
        activeLines: [267, 287],
        caption: '<code>Q@Kᵀ</code> 算出 <code>(T=4, T_k=4)</code> 权重矩形，上三角置 <code>−∞</code> 经 Softmax 归零，杜绝偷看未来 token。'
      },
      {
        label: '② 加权聚合 V → 分头输出',
        activeLines: [267, 299],
        caption: '<code>Attn (4×4) @ V (4×64)</code> 为每个头产出独立的 <code>(T=4, D=64)</code> 数据矩形。'
      },
      {
        label: '③ 反向拼接 → o_proj → +x',
        activeLines: [302, 303, 382],
        caption: '各头矩形无缝拼回 <code>(T=4, C=768)</code>，穿过映射梯形 <code>o_proj (768 → 768)</code> 后加回残差流 <code>x</code>！'
      }
    ],
    latex: `$$\\mathbf{Y}_{\\text{heads}} = \\text{softmax}\\!\\left(\\frac{\\mathbf{Q}\\mathbf{K}^\\top}{\\sqrt{D}} + \\mathbf{M}\\right)\\mathbf{V} \\in \\mathbb{R}^{B \\times H \\times T \\times D} \\xrightarrow{\\text{merge}} \\mathbb{R}^{B \\times T \\times C} \\xrightarrow{\\mathbf{W}_O} \\mathbf{X} + \\mathbf{Y}$$`,
    explain: `<ul>
      <li><b>为何需 <code>.contiguous()</code></b>：<code>transpose</code> 后物理内存不连续，必须先重排连续内存才能 <code>.view(B, T, C)</code>。</li>
      <li><b>残差缩放初始化</b>：<code>o_proj.weight</code> 按 $0.02/\\sqrt{2L}$ 初始化，防止深层残差方差发散。</li>
    </ul>`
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
      { ln: 383, text: 'x = x + self.mlp(self.ffn_norm(x))            # 汇入主残差流' }
    ],
    codeCallout: '左右两侧梯形对称呼应：先经 <code>w_gate</code> 与 <code>w_up</code> 扩张（<code>768 → 2048</code>），门控相乘后再经 <code>w_down</code> 压缩（<code>2048 → 768</code>）回到残差流。',
    substeps: [
      {
        label: '① 双路扩张 (768 → 2048)',
        activeLines: [332, 337, 338],
        caption: '<code>x_norm (T=4, 768)</code> 经两个向外张开的映射梯形，分别扩张为宽度 <code>2048</code> 的 Gate 与 Up 数据矩形。'
      },
      {
        label: '② SiLU 门控逐元素相乘 ⊙',
        activeLines: [344],
        caption: '上路经 <code>SiLU</code> 激活作为动态门控，与下路 <code>Up</code> 靠拢逐元素相乘 <code>⊙</code>，合并为一个 <code>(T=4, 2048)</code> 矩形。'
      },
      {
        label: '③ w_down 压缩 (2048 → 768)',
        activeLines: [340, 344, 383],
        caption: '穿过向内收束的压缩梯形 <code>w_down (2048 → 768)</code>，回到 <code>(T=4, 768)</code> 并与主残差流 <code>x</code> 相加。'
      }
    ],
    latex: `$$\\text{SwiGLU}(\\mathbf{x}) = \\Big(\\text{SiLU}(\\mathbf{x}\\mathbf{W}_{\\text{gate}}^\\top) \\odot (\\mathbf{x}\\mathbf{W}_{\\text{up}}^\\top)\\Big)\\mathbf{W}_{\\text{down}}^\\top, \\qquad 768 \\to 2048 \\to 768$$`,
    explain: `<ul>
      <li><b>等效参数量</b>：SwiGLU 3 矩阵 $3 \\times 768 \\times 2048$ 与传统 GELU 2 矩阵 $2 \\times 768 \\times 3072$ 参数量完全一致，且 2048 对齐 256 倍数适配 Tensor Core。</li>
      <li><b>逐 Token 独立</b>：SwiGLU 仅沿最后一维变换，不跨 Token 交互。</li>
    </ul>`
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
      { ln: 750, text: 'idx = torch.cat((idx, idx_next), dim=1)               # (2, 4) → (2, 5)' }
    ],
    codeCallout: '推理时用 <code>x[:, [-1], :]</code> 只切出最后 1 行送入巨大的 <code>lm_head (768 → 50304)</code> 扩张梯形，省去前 <code>T-1</code> 个位置的无用词表矩阵乘！',
    substeps: [
      {
        label: '① 训练模式：全序列算 Loss',
        activeLines: [543, 546, 547, 548],
        caption: '全部 <code>T=4</code> 行穿过 <code>lm_head (768 → 50304)</code> 得到 <code>(T=4, V=50304)</code> 矩形，展平与 <code>targets</code> 计算交叉熵 Loss。'
      },
      {
        label: '② 推理微优化：仅切最后 1 行',
        activeLines: [543, 551, 553],
        caption: '丢弃前 3 行，仅把 <code>t=3</code> 这一行 <code>(T=1, 768)</code> 送入 <code>lm_head</code>，产出 <code>(T=1, V=50304)</code>，计算量立省 75%！'
      },
      {
        label: '③ 采样并拼接回 idx 闭环',
        activeLines: [747, 750],
        caption: '经 Top-K/Top-P 过滤采样出新 token <code>idx_next (1×1)</code>，沿序列维拼回 <code>idx → (T=5)</code>，下一轮配合 KV Cache 仅喂新 1 位！'
      }
    ],
    latex: `$$\\text{训练：}(B, T, 768) \\xrightarrow{\\text{lm\\_head}} (B, T, 50304) \\to \\mathcal{L} \\in \\mathbb{R}, \\qquad \\text{推理：}(B, 1, 768) \\xrightarrow{\\text{lm\\_head}} (B, 1, 50304) \\xrightarrow{\\text{sample}} (B, 1)$$`,
    explain: `<ul>
      <li><b>权重对称闭环</b>：出口 <code>lm_head</code> 与入口 <code>wte</code> 共享同一块 <code>(50304 × 768)</code> 权重矩阵。</li>
      <li><b>列表切片细节</b>：<code>x[:, [-1], :]</code> 使用列表 <code>[-1]</code> 以保留时间维长度为 1，输出规范的 3D 张量 <code>(B, 1, V)</code>。</li>
    </ul>`
  }
];
