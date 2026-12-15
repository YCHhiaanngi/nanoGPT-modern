import React, { useState } from 'react';
import {
  BackpropWave,
  BlackBox,
  DropoutGate,
  LearnableWeights,
  LossTarget,
  NormBlock,
  OptimizerBlock,
  Pipeline,
  ResidualBridge,
  RoPECompass,
  SamplerDial,
  SoftmaxFunnel,
  TensorBlock,
  TokenizerEmbedding,
  type DimensionAnchors,
  type PipelineDensity,
  type PipelineFitMode,
  type PrecisionDtype,
  type TrainingPhase,
  type ZoomLevel,
} from 'visualdl-kit';

export interface StepSceneProps {
  stepIndex: number;
  substepIndex: number;
  anchors: DimensionAnchors;
  zoomLevel: ZoomLevel;
  phase: TrainingPhase;
  dtype: PrecisionDtype;
  theme: 'dark' | 'light';
  scale: number;
  fontScale: number;
  fit: PipelineFitMode;
  density: PipelineDensity;
  stepCount: number;
  onJumpStep: (stepIdx: number) => void;
}

export const StepScenes: React.FC<StepSceneProps> = ({
  stepIndex,
  substepIndex,
  anchors,
  zoomLevel,
  phase,
  dtype,
  theme,
  scale,
  fontScale,
  fit,
  density,
  stepCount,
  onJumpStep,
}) => {
  // Interactive step-local controls that showcase visualdl-kit's live parameterization
  const [ropePos, setRopePos] = useState<number>(3);
  const [attnTemp, setAttnTemp] = useState<number>(1.0);
  const [sampleTemp, setSampleTemp] = useState<number>(0.8);
  const [sampleStrategy, setSampleStrategy] = useState<'Top-P' | 'Top-K' | 'Argmax' | 'Sampling'>('Top-P');
  const [lossDistance, setLossDistance] = useState<number>(2.14);
  const [simulateKvMismatch, setSimulateKvMismatch] = useState<boolean>(false);

  const shared = {
    anchors,
    zoomLevel,
    phase,
    dtype,
    theme,
    scale,
    fontScale,
    fit,
    density,
    stepCount,
  };

  const B = anchors.B ?? 2;
  const T = anchors.T ?? 4;
  const C = anchors.C ?? 768;
  const V = anchors.V ?? 50304;
  const H = anchors.H ?? 12;
  const H_kv = anchors.H_kv ?? 4;
  const D = anchors.D ?? 64;
  const H_ffn = anchors.H_ffn ?? 2048;

  // ==========================================================================
  // STEP 1: 全局宏观总览 (L1)
  // ==========================================================================
  if (stepIndex === 0) {
    return (
      <div className="scene-stack">
        <Pipeline
          {...shared}
          density="compact"
          title="GPT.forward — 端到端宏观数据流 (点击模块可展开或跳转，长管线支持横向滑动)"
        >
          <TensorBlock
            shape="[B, T]"
            label="Token idx"
            heightLabel="B"
            widthLabel="T"
            slices={1}
            selected={substepIndex === 0}
            outAction="查表进入"
            onClick={() => onJumpStep(1)}
          />
          <TokenizerEmbedding
            label="wte (词嵌入)"
            tokens={['"The"', '"cat"', '"sat"', '"on"']}
            vocabSize={V}
            activeDrawer={substepIndex % 3}
            inShape="[B, T]"
            outShape="[B, T, C]"
            selected={substepIndex === 0}
            outAction="Dropout"
            onClick={() => onJumpStep(1)}
          />
          <DropoutGate
            label="emb_drop"
            rate={0.1}
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            selected={substepIndex === 0}
            outAction="×12 残差主干"
          />
          <ResidualBridge
            label="×12 Decoder Block (残差流守恒)"
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            selected={substepIndex === 1}
            outAction="最终归一化"
          >
            <NormBlock
              type="RMSNorm"
              label="attn_norm"
              axis="C"
              inShape="[B, T, C]"
              outShape="[B, T, C]"
              outAction="GQA + RoPE"
              onClick={() => onJumpStep(2)}
            />
            <BlackBox
              title="GQA + SwiGLU"
              subtitle={`×12 Layers · H=${H}, KV=${H_kv}`}
              preset="gqa"
              inShape="[B, T, C]"
              outShape="[B, T, C]"
              expandable
              defaultExpanded={false}
            />
          </ResidualBridge>
          <NormBlock
            type="RMSNorm"
            label="norm_f"
            axis="C"
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            selected={substepIndex === 2}
            outAction="词表投影"
            onClick={() => onJumpStep(9)}
          />
          <LearnableWeights
            label="lm_head (共享 wte)"
            weightSymbol="W_vocab"
            bias={false}
            inShape="[B, T, C]"
            outShape="[B, T, V]"
            selected={substepIndex === 2}
            outAction="输出 Logits"
            onClick={() => onJumpStep(9)}
          />
          <TensorBlock
            shape="[B, T, V]"
            label="Logits"
            depthLabel="B"
            heightLabel="T"
            widthLabel="V"
            selected={substepIndex === 2}
            onClick={() => onJumpStep(9)}
          />
        </Pipeline>

        <div className="scene-quick-jumps">
          <span className="quick-jump-label">快速钻取模块：</span>
          <button type="button" className="quick-jump-chip" onClick={() => onJumpStep(1)}>
            02 词嵌入 wte
          </button>
          <button type="button" className="quick-jump-chip" onClick={() => onJumpStep(2)}>
            03 RMSNorm
          </button>
          <button type="button" className="quick-jump-chip" onClick={() => onJumpStep(3)}>
            04 GQA QKV 投影
          </button>
          <button type="button" className="quick-jump-chip" onClick={() => onJumpStep(5)}>
            06 RoPE 旋转编码
          </button>
          <button type="button" className="quick-jump-chip" onClick={() => onJumpStep(8)}>
            09 SwiGLU FFN
          </button>
          <button type="button" className="quick-jump-chip" onClick={() => onJumpStep(9)}>
            10 输出与闭环
          </button>
        </div>
      </div>
    );
  }

  // ==========================================================================
  // STEP 2: 词嵌入查表 (wte + RoPE slice)
  // ==========================================================================
  if (stepIndex === 1) {
    return (
      <div className="scene-stack">
        <Pipeline {...shared} title="主通路：wte 字典查表升维 (2D 整数索引 → 3D 连续特征)">
          <TensorBlock
            shape="[B, T]"
            label="idx (Token IDs)"
            heightLabel="B"
            widthLabel="T"
            slices={1}
            selected={substepIndex === 0}
            outAction="索引查表"
          />
          <TokenizerEmbedding
            label={`wte (${V} × ${C})`}
            tokens={['"The"', '"cat"', '"sat"', '"on"']}
            vocabSize={V}
            activeDrawer={substepIndex === 0 ? 0 : substepIndex === 1 ? 1 : 2}
            inShape="[B, T]"
            outShape="[B, T, C]"
            selected={substepIndex === 1}
            outAction="抽取行向量"
          />
          <DropoutGate
            label="drop"
            rate={0.1}
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            selected={substepIndex === 1}
            outAction="拼装张量"
          />
          <TensorBlock
            shape="[B, T, C]"
            label="x (Hidden State)"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
            selected={substepIndex === 1}
          />
        </Pipeline>

        <Pipeline
          {...shared}
          title="位置频率旁路：移除绝对位置编码 wpe，改为切片提取 RoPE 频率表"
          density="compact"
        >
          <TensorBlock
            shape="[T, D]"
            label="freqs_cos / sin"
            heightLabel="T"
            widthLabel="D"
            slices={1}
            selected={substepIndex === 2}
            outAction="按 start_pos 切片"
          />
          <RoPECompass
            label="RoPE 预计算频率表 (无 wpe)"
            position={substepIndex === 2 ? 3 : 1}
            pairs={4}
            base={10000}
            inShape="[T, D]"
            outShape="[T, D]"
            selected={substepIndex === 2}
            outAction="送入每层 Attention"
          />
          <TensorBlock
            shape="[T, D]"
            label="RoPE Phase Table"
            heightLabel="T"
            widthLabel="D"
            slices={1}
            selected={substepIndex === 2}
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 3: Pre-Norm RMSNorm
  // ==========================================================================
  if (stepIndex === 2) {
    return (
      <div className="scene-stack">
        <Pipeline {...shared} title="Block Pre-Norm 架构：原 x 走顶部残差高架桥，分支先 RMSNorm">
          <TensorBlock
            shape="[B, T, C]"
            label="x (残差输入)"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
            outAction="分叉进入"
          />
          <ResidualBridge
            label="Pre-Norm Residual (x + attn(attn_norm(x)))"
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            outAction="残差输出"
          >
            <NormBlock
              type="RMSNorm"
              label="attn_norm (fp32)"
              axis="C"
              inShape="[B, T, C]"
              outShape="[B, T, C]"
              selected={substepIndex === 0}
              outAction="按通道 × γ"
            />
            <LearnableWeights
              label="γ (768,) 无 bias"
              weightSymbol="γ"
              bias={false}
              inShape="[B, T, C]"
              outShape="[B, T, C]"
              selected={substepIndex === 1}
              outAction="送入 Attention"
            />
            <BlackBox
              title="CausalSelfAttention"
              subtitle="GQA + RoPE"
              preset="gqa"
              inShape="[B, T, C]"
              outShape="[B, T, C]"
              defaultExpanded={false}
            />
          </ResidualBridge>
          <TensorBlock
            shape="[B, T, C]"
            label="x_next"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
            selected={substepIndex === 1}
          />
        </Pipeline>

        <Pipeline
          {...shared}
          title="算子内部标量归约细节：C=768 → 标量 RMS (1) → 广播恢复 C=768"
          density="compact"
        >
          <TensorBlock
            shape="[B, T, C]"
            label="x.float() (fp32)"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
            selected={substepIndex === 0}
            outAction="平方均值归约"
          />
          <BlackBox
            title="mean(x²) + ε"
            subtitle="沿 dim=-1 归约 768 → 1"
            inShape="[B, T, C]"
            outShape="[B, T, 1]"
            expandable={false}
            selected={substepIndex === 0}
            l3Override={{
              category: 'RMS Reduction (fp32)',
              formula: String.raw`\text{inv\_rms} = \operatorname{rsqrt}\!\left(\frac{1}{C}\sum_{i=1}^{C} x_i^2 + \epsilon\right)`,
              parameterMemory: '0 B',
              memoryBoundary: 'SRAM',
            }}
            outAction="rsqrt 倒数"
          />
          <TensorBlock
            shape="[B, T, 1]"
            label="inv_rms"
            depthLabel="B"
            heightLabel="T"
            widthLabel="1"
            selected={substepIndex === 0}
            outAction="广播乘 x · γ"
          />
          <BlackBox
            title="x · inv_rms · γ"
            subtitle="广播展开 1 → 768"
            inShape="[B, T, 1]"
            outShape="[B, T, C]"
            expandable={false}
            selected={substepIndex === 1}
            l3Override={{
              category: 'Channel Scale',
              formula: String.raw`\mathbf{y} = (\mathbf{x} \odot \text{inv\_rms}) \odot \boldsymbol{\gamma}`,
              parameterMemory: `${((C * 2) / 1024).toFixed(2)} KB`,
              memoryBoundary: 'SRAM',
            }}
            outAction="还原特征维"
          />
          <TensorBlock
            shape="[B, T, C]"
            label="x_norm"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
            selected={substepIndex === 1}
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 4: GQA QKV 不对称线性投影
  // ==========================================================================
  if (stepIndex === 3) {
    return (
      <div className="scene-stack">
        <Pipeline
          {...shared}
          title={`Query 支路：等维映射 ${C} → ${H * D} (${H} 个 Query 头)`}
          density="compact"
        >
          <TensorBlock
            shape="[B, T, C]"
            label="x_norm"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C=768"
            selected={substepIndex === 0}
            outAction="分发给 W_q"
          />
          <LearnableWeights
            label="q_proj (bias=False)"
            weightSymbol="W_q"
            bias={false}
            inShape="[B, T, C]"
            outShape="[B, T, H*D]"
            selected={substepIndex === 0}
            outAction="等维投影"
          />
          <TensorBlock
            shape="[B, T, H*D]"
            label={`Q (${H} Heads)`}
            depthLabel="B"
            heightLabel="T"
            widthLabel="768"
            selected={substepIndex === 1}
          />
        </Pipeline>

        <Pipeline
          {...shared}
          title={`Key 支路：GQA 压缩映射 ${C} → ${H_kv * D} (${H_kv} 个 KV 头，宽仅 1/3)`}
          density="compact"
        >
          <TensorBlock
            shape="[B, T, C]"
            label="x_norm"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C=768"
            selected={substepIndex === 0}
            outAction="分发给 W_k"
          />
          <LearnableWeights
            label="k_proj (bias=False)"
            weightSymbol="W_k"
            bias={false}
            inShape="[B, T, C]"
            outShape="[B, T, H_kv*D]"
            selected={substepIndex === 0}
            outAction="3× 压缩投影"
          />
          <TensorBlock
            shape="[B, T, H_kv*D]"
            label={`K (${H_kv} KV Heads)`}
            depthLabel="B"
            heightLabel="T"
            widthLabel="256"
            selected={substepIndex === 1}
          />
        </Pipeline>

        <Pipeline
          {...shared}
          title={`Value 支路：GQA 压缩映射 ${C} → ${H_kv * D} (${H_kv} 个 KV 头，宽仅 1/3)`}
          density="compact"
        >
          <TensorBlock
            shape="[B, T, C]"
            label="x_norm"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C=768"
            selected={substepIndex === 0}
            outAction="分发给 W_v"
          />
          <LearnableWeights
            label="v_proj (bias=False)"
            weightSymbol="W_v"
            bias={false}
            inShape="[B, T, C]"
            outShape="[B, T, H_kv*D]"
            selected={substepIndex === 0}
            outAction="3× 压缩投影"
          />
          <TensorBlock
            shape="[B, T, H_kv*D]"
            label={`V (${H_kv} KV Heads)`}
            depthLabel="B"
            heightLabel="T"
            widthLabel="256"
            selected={substepIndex === 1}
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 5: .view() 切分 + .transpose(1, 2) 换轴
  // ==========================================================================
  if (stepIndex === 4) {
    return (
      <div className="scene-stack">
        <Pipeline
          {...shared}
          title="KV 分头与换轴 (以 K 为例)：3D [B, T, 256] → 4D [B, T, 4, 64] → 4D [B, 4, T, 64]"
        >
          <TensorBlock
            shape="[B, T, H_kv*D]"
            label="k_proj 输出"
            depthLabel="B"
            heightLabel="T"
            widthLabel="H_kv·D=256"
            selected={substepIndex === 0}
            outAction="送入 view"
          />
          <BlackBox
            title=".view(B, T, 4, 64)"
            subtitle="Zero-Copy 切分多头"
            inShape="[B, T, H_kv*D]"
            outShape="[B, T, H_kv, D]"
            expandable={false}
            selected={substepIndex === 1}
            l3Override={{
              category: 'Zero-Copy View',
              formula: String.raw`(B, T, H_{\text{kv}}\cdot D) \xrightarrow{\text{view}} (B, T, H_{\text{kv}}, D)`,
              parameterMemory: '0 B',
              computeCost: '0 FLOPs',
              memoryBoundary: 'Zero-Copy',
            }}
            outAction="拆出 4 头"
          />
          <TensorBlock
            shape="[B, T, H_kv, D]"
            label="K_split (4D)"
            depthLabel="B, T"
            heightLabel="H_kv=4"
            widthLabel="D=64"
            selected={substepIndex === 1}
            outAction="交换轴 1↔2"
          />
          <BlackBox
            title=".transpose(1, 2)"
            subtitle="Zero-Copy 换轴 T ↔ H"
            inShape="[B, T, H_kv, D]"
            outShape="[B, H_kv, T, D]"
            expandable={false}
            selected={substepIndex === 2}
            l3Override={{
              category: 'Zero-Copy Transpose',
              formula: String.raw`(B, T, H_{\text{kv}}, D) \xrightarrow{\text{transpose}(1,2)} (B, H_{\text{kv}}, T, D)`,
              parameterMemory: '0 B',
              computeCost: '0 FLOPs',
              memoryBoundary: 'Zero-Copy',
            }}
            outAction="独立分头矩阵"
          />
          <TensorBlock
            shape="[B, H_kv, T, D]"
            label="K_heads"
            depthLabel="B, H_kv"
            heightLabel="T"
            widthLabel="D=64"
            selected={substepIndex === 2}
          />
        </Pipeline>

        <Pipeline
          {...shared}
          title="Query 同步变换：3D [B, T, 768] → 4D [B, 12, T, 64]"
          density="compact"
        >
          <TensorBlock
            shape="[B, T, H*D]"
            label="q_proj 输出"
            depthLabel="B"
            heightLabel="T"
            widthLabel="H·D=768"
            selected={substepIndex === 0}
            outAction="view + transpose"
          />
          <BlackBox
            title=".view(B,T,12,64).T(1,2)"
            subtitle="Zero-Copy · 12 Query 头"
            inShape="[B, T, H*D]"
            outShape="[B, H, T, D]"
            expandable={false}
            selected={substepIndex === 1 || substepIndex === 2}
            l3Override={{
              category: 'Multi-Head Reshape',
              formula: String.raw`(B, T, 768) \to (B, 12, T, 64)`,
              parameterMemory: '0 B',
              computeCost: '0 FLOPs',
              memoryBoundary: 'Zero-Copy',
            }}
            outAction="12 头并行"
          />
          <TensorBlock
            shape="[B, H, T, D]"
            label="Q_heads"
            depthLabel="B, H=12"
            heightLabel="T"
            widthLabel="D=64"
            selected={substepIndex === 2}
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 6: QK-Norm + RoPE
  // ==========================================================================
  if (stepIndex === 5) {
    return (
      <div className="scene-stack">
        <div className="scene-param-bar">
          <label className="param-control">
            <span>Token 位置索引 <code>m = {ropePos}</code></span>
            <input
              type="range"
              min={0}
              max={15}
              step={1}
              value={ropePos}
              onChange={(e) => setRopePos(Number(e.target.value))}
            />
          </label>
          <span className="param-hint">
            拖动位置 <code>m</code> 实时观察 <code>RoPECompass</code> 高低频相位指针的几何旋转速率差异
          </span>
        </div>

        <Pipeline {...shared} title="QK-Norm 模长稳定 → rotate_half 切分翻转 → RoPE 2D 相位旋转">
          <TensorBlock
            shape="[B, H, T, D]"
            label="Q (分头输入)"
            depthLabel="B, H"
            heightLabel="T"
            widthLabel="D=64"
            outAction="沿 D=64 归一化"
          />
          <NormBlock
            type="RMSNorm"
            label="q_norm (QK-Norm)"
            axis="D"
            inShape="[B, H, T, D]"
            outShape="[B, H, T, D]"
            selected={substepIndex === 0}
            outAction="对半切分"
          />
          <BlackBox
            title="rotate_half(q)"
            subtitle="[-x2(32) | x1(32)]"
            inShape="[B, H, T, D]"
            outShape="[B, H, T, D]"
            expandable={false}
            selected={substepIndex === 1}
            l3Override={{
              category: 'Half-Swap Operator',
              formula: String.raw`\operatorname{rotate\_half}([x_1, x_2]) = [-x_2, x_1] \in \mathbb{R}^{64}`,
              parameterMemory: '0 B',
              memoryBoundary: 'SRAM',
            }}
            outAction="施加旋转角 mθ"
          />
          <RoPECompass
            label={`RoPE (m=${ropePos})`}
            position={ropePos}
            pairs={4}
            base={10000}
            inShape="[B, H, T, D]"
            outShape="[B, H, T, D]"
            selected={substepIndex === 2}
            outAction="形状守恒"
          />
          <TensorBlock
            shape="[B, H, T, D]"
            label="Q_rope"
            depthLabel="B, H"
            heightLabel="T"
            widthLabel="D=64"
            selected={substepIndex === 2}
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 7: KV Cache 拼接 + GQA repeat_kv (with optional Port Snap fracture demo!)
  // ==========================================================================
  if (stepIndex === 6) {
    return (
      <div className="scene-stack">
        <div className="scene-param-bar">
          <button
            type="button"
            className={`param-toggle-btn ${simulateKvMismatch ? 'is-danger' : ''}`}
            onClick={() => setSimulateKvMismatch((v) => !v)}
          >
            {simulateKvMismatch
              ? '✓ 已触发 Port Snap 断口 — 点击恢复 repeat_kv(×3)'
              : '⚡ 演示 VisualDL-Kit Port Snap：模拟跳过 repeat_kv 的维度断口'}
          </button>
          <span className="param-hint">
            {simulateKvMismatch
              ? '悬停或点击画布中的珊瑚红断口，查看自动形状校验诊断与修复建议（点击断口可一键修复）'
              : `当前黄金顺序：先 4 头缓存 (省 3× 显存)，再 repeat_kv 扩展为 ${H} 头对齐 Q`}
          </span>
        </div>

        <Pipeline
          {...shared}
          title={
            simulateKvMismatch
              ? 'Port Snap 告警演示：跳过 repeat_kv 导致 H_kv=4 与 Q 的 H=12 不匹配！'
              : '黄金顺序：4 头紧凑态 torch.cat(dim=2) 缓存 → repeat_kv(×3) 对齐 12 Q 头'
          }
          onFractureClick={() => setSimulateKvMismatch(false)}
        >
          <TensorBlock
            shape="[B, H_kv, T_past, D]"
            label="past_k (历史缓存)"
            depthLabel="B, H_kv=4"
            heightLabel={`T_past=${Math.max(1, T - 1)}`}
            widthLabel="D=64"
            selected={substepIndex === 0}
            outAction="沿 dim=2 拼接"
          />
          <BlackBox
            title="torch.cat(dim=2)"
            subtitle="在 4 头态存入 present_kv"
            inShape="[B, H_kv, T_past, D]"
            outShape="[B, H_kv, T_k, D]"
            expandable={false}
            selected={substepIndex === 0}
            l3Override={{
              category: 'KV Cache Append',
              formula: String.raw`\mathbf{K}_{\text{cache}} = [\mathbf{K}_{\text{past}} \mathbin{\Vert}_{\text{dim}=2} \mathbf{K}_{\text{new}}] \in \mathbb{R}^{B \times 4 \times T_k \times 64}`,
              parameterMemory: '0 B',
              memoryBoundary: 'HBM',
            }}
            outAction="缓存 4 头"
          />
          <TensorBlock
            shape="[B, H_kv, T_k, D]"
            label="present_k (4 头缓存)"
            depthLabel="B, H_kv=4"
            heightLabel={`T_k=${T}`}
            widthLabel="D=64"
            selected={substepIndex === 0}
            outAction={simulateKvMismatch ? '直接送入 Attention (缺 repeat_kv!)' : 'expand(×3)'}
          />
          {!simulateKvMismatch && (
            <BlackBox
              title="repeat_kv (n_rep=3)"
              subtitle="Zero-Copy 广播 4 → 12 头"
              inShape="[B, H_kv, T_k, D]"
              outShape="[B, H, T_k, D]"
              expandable={false}
              selected={substepIndex === 1 || substepIndex === 2}
              l3Override={{
                category: 'GQA Broadcast',
                formula: String.raw`(B, 4, T_k, 64) \xrightarrow{\text{expand}(\times 3)+\text{reshape}} (B, 12, T_k, 64)`,
                parameterMemory: '0 B',
                computeCost: '0 FLOPs',
                memoryBoundary: 'Zero-Copy',
              }}
              outAction="对齐 12 Q 头"
            />
          )}
          <TensorBlock
            shape="[B, H, T_k, D]"
            label="k_attn (对齐 12 头)"
            depthLabel="B, H=12"
            heightLabel={`T_k=${T}`}
            widthLabel="D=64"
            selected={substepIndex === 2}
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 8: 因果注意力计算与多头回拼
  // ==========================================================================
  if (stepIndex === 7) {
    return (
      <div className="scene-stack">
        <div className="scene-param-bar">
          <label className="param-control">
            <span>Softmax 缩放温度 <code>τ = {attnTemp.toFixed(1)}</code></span>
            <input
              type="range"
              min={0.3}
              max={2.4}
              step={0.1}
              value={attnTemp}
              onChange={(e) => setAttnTemp(Number(e.target.value))}
            />
          </label>
          <span className="param-hint">
            调节温度 <code>τ</code> 观察 <code>SoftmaxFunnel</code> 零和分流漏斗（出口总宽恒为 <code>1.0</code>）的注意力聚焦效应
          </span>
        </div>

        <Pipeline {...shared} density="compact" title="Scaled Dot-Product Attention → 多头反向拼接 → o_proj 跨头融合">
          <TensorBlock
            shape="[B, H, T, D]"
            label="Q (12 头)"
            depthLabel="B, H"
            heightLabel="T"
            widthLabel="D"
            selected={substepIndex === 0}
            outAction="Q@Kᵀ / √64"
          />
          <SoftmaxFunnel
            label="Causal Softmax"
            temperature={attnTemp}
            logits={[2.8, 1.5, 0.5, -12]}
            inShape="[B, H, T, D]"
            outShape="[B, H, T, T_k]"
            selected={substepIndex === 0}
            outAction="加权聚合 @V"
          />
          <BlackBox
            title="Attn @ V"
            subtitle="上下文加权求和"
            preset="gqa"
            inShape="[B, H, T, T_k]"
            outShape="[B, H, T, D]"
            expandable={false}
            defaultExpanded={false}
            selected={substepIndex === 1}
            l3Override={{
              category: 'Context Aggregation',
              formula: String.raw`\mathbf{Y} = \mathbf{A}\mathbf{V} \in \mathbb{R}^{B \times H \times T \times D}`,
              parameterMemory: '0 B',
              memoryBoundary: 'HBM ↔ SRAM',
            }}
            outAction="分头输出"
          />
          <BlackBox
            title="merge_heads"
            subtitle="T(1,2).contiguous().view"
            inShape="[B, H, T, D]"
            outShape="[B, T, C]"
            expandable={false}
            selected={substepIndex === 2}
            l3Override={{
              category: 'Head Concatenation',
              formula: String.raw`(B, 12, T, 64) \xrightarrow{\text{transpose+contiguous+view}} (B, T, 768)`,
              parameterMemory: '0 B',
              computeCost: '0 FLOPs',
              memoryBoundary: 'HBM',
            }}
            outAction="反向拼接"
          />
          <LearnableWeights
            label="o_proj (跨头融合)"
            weightSymbol="W_O"
            bias={false}
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            selected={substepIndex === 2}
            outAction="resid_drop"
          />
          <DropoutGate
            label="resid_drop"
            rate={0.1}
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            selected={substepIndex === 2}
            outAction="残差相加 +x"
          />
          <TensorBlock
            shape="[B, T, C]"
            label="x + attn_out"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
            selected={substepIndex === 2}
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 9: SwiGLU 门控前馈网络
  // ==========================================================================
  if (stepIndex === 8) {
    return (
      <div className="scene-stack">
        <Pipeline
          {...shared}
          title={`SwiGLU 残差块：Pre-Norm → 扩张 (${C}→${H_ffn}) → SiLU 门控 ⊙ → 压缩 (${H_ffn}→${C})`}
        >
          <TensorBlock
            shape="[B, T, C]"
            label="x (主残差流)"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C=768"
            outAction="进入 FFN"
          />
          <ResidualBridge
            label="SwiGLU Residual (x + mlp(ffn_norm(x)))"
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            outAction="汇入残差"
          >
            <NormBlock
              type="RMSNorm"
              label="ffn_norm"
              axis="C"
              inShape="[B, T, C]"
              outShape="[B, T, C]"
              outAction="双路扩张"
            />
            <LearnableWeights
              label="w_gate · w_up"
              weightSymbol="W_g,u"
              bias={false}
              inShape="[B, T, C]"
              outShape="[B, T, H_ffn]"
              selected={substepIndex === 0}
              outAction="SiLU ⊙ Up"
            />
            <TensorBlock
              shape="[B, T, H_ffn]"
              label="SiLU(Gate) ⊙ Up"
              depthLabel="B"
              heightLabel="T"
              widthLabel={`H_ffn=${H_ffn}`}
              selected={substepIndex === 1}
              outAction="压缩投影"
            />
            <LearnableWeights
              label="w_down"
              weightSymbol="W_down"
              bias={false}
              inShape="[B, T, H_ffn]"
              outShape="[B, T, C]"
              selected={substepIndex === 2}
              outAction="回到 768"
            />
          </ResidualBridge>
          <TensorBlock
            shape="[B, T, C]"
            label="x_block_out"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C=768"
            selected={substepIndex === 2}
          />
        </Pipeline>

        <Pipeline
          {...shared}
          title="展开对比：VisualDL-Kit 内置 SwiGLU FFN 算子黑盒视图（点击可折叠/展开）"
          density="compact"
        >
          <TensorBlock
            shape="[B, T, C]"
            label="x_norm"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
            outAction="进入 SwiGLU"
          />
          <BlackBox
            title="SwiGLU FFN"
            subtitle={`${C} → ${H_ffn} → ${C} (8/3×)`}
            preset="ffn"
            inShape="[B, T, C]"
            outShape="[B, T, C]"
            expandable
            defaultExpanded
          />
          <TensorBlock
            shape="[B, T, C]"
            label="mlp_out"
            depthLabel="B"
            heightLabel="T"
            widthLabel="C"
          />
        </Pipeline>
      </div>
    );
  }

  // ==========================================================================
  // STEP 10: 输出头、训练 Loss/优化闭环 与 推理采样闭环
  // ==========================================================================
  return (
    <div className="scene-stack">
      {substepIndex === 0 && (
        <>
          <div className="scene-param-bar">
            <label className="param-control">
              <span>CrossEntropy Loss <code>L = {lossDistance.toFixed(2)}</code></span>
              <input
                type="range"
                min={0}
                max={4.5}
                step={0.05}
                value={lossDistance}
                onChange={(e) => setLossDistance(Number(e.target.value))}
              />
            </label>
            <span className="param-hint">
              调节标量 Loss 观察 <code>LossTarget</code> 靶心张力弹簧收敛；切换顶部 <b>backward / optimize</b> 阶段查看反向梯度波与 AdamW 缓冲罐动画
            </span>
          </div>

          <Pipeline {...shared} density="compact" title="训练模式闭环：全序列 lm_head → CrossEntropy 靶心 → 反向梯度波 → AdamW">
            <TensorBlock
              shape="[B, T, C]"
              label="x (全序列)"
              depthLabel="B"
              heightLabel="T"
              widthLabel="C"
              outAction="最终 Norm"
            />
            <NormBlock
              type="RMSNorm"
              label="norm_f"
              axis="C"
              inShape="[B, T, C]"
              outShape="[B, T, C]"
              outAction="词表扩张"
            />
            <LearnableWeights
              label={`lm_head (${C}→${V})`}
              weightSymbol="W_vocab"
              bias={false}
              inShape="[B, T, C]"
              outShape="[B, T, V]"
              outAction="交叉熵损失"
            />
            <LossTarget
              type="CrossEntropy"
              label="CrossEntropy"
              distance={lossDistance}
              inShape="[B, T, V]"
              outShape="[1]"
              selected
              outAction="梯度回传"
            />
            <BackpropWave
              label="∇L 反向传播"
              gradientNorm={Math.max(0.2, lossDistance * 0.6)}
              inShape="[1]"
              outShape="[1]"
              outAction="液压更新"
            />
            <OptimizerBlock
              type="AdamW"
              label="AdamW (m_t / v_t)"
              lr={3e-4}
              momentumFill={0.72}
              varianceFill={0.48}
              inShape="[1]"
              outShape="[1]"
            />
          </Pipeline>
        </>
      )}

      {substepIndex === 1 && (
        <Pipeline
          {...shared}
          title={`推理微优化：x[:, [-1], :] 仅切末位 Token (T=${T} → 1，算力立省 ${Math.round(((T - 1) / T) * 100)}%)`}
          phase="inference"
        >
          <TensorBlock
            shape="[B, T, C]"
            label={`x (全序列 T=${T})`}
            depthLabel="B"
            heightLabel={`T=${T}`}
            widthLabel="C"
            outAction="切片取末位"
          />
          <BlackBox
            title="x[:, [-1], :]"
            subtitle={`丢弃前 ${Math.max(0, T - 1)} 行 · 保留 3D 秩`}
            inShape="[B, T, C]"
            outShape="[B, 1, C]"
            expandable={false}
            selected
            l3Override={{
              category: 'Tail Sequence Slice',
              formula: String.raw`\mathbf{x}_{[:, [-1], :]} \in \mathbb{R}^{B \times 1 \times C}`,
              parameterMemory: '0 B',
              computeCost: '0 FLOPs',
              memoryBoundary: 'Zero-Copy',
            }}
            outAction="仅送末位"
          />
          <TensorBlock
            shape="[B, 1, C]"
            label="x_last (T=1)"
            depthLabel="B"
            heightLabel="1"
            widthLabel="C"
            slices={2}
            selected
            outAction="词表扩张"
          />
          <LearnableWeights
            label={`lm_head (${C}→${V})`}
            weightSymbol="W_vocab"
            bias={false}
            inShape="[B, 1, C]"
            outShape="[B, 1, V]"
            outAction="末位 Logits"
          />
          <TensorBlock
            shape="[B, 1, V]"
            label="logits_last"
            depthLabel="B"
            heightLabel="1"
            widthLabel="V"
            slices={2}
          />
        </Pipeline>
      )}

      {substepIndex === 2 && (
        <>
          <div className="scene-param-bar">
            <label className="param-control">
              <span>采样温度 <code>T = {sampleTemp.toFixed(1)}</code></span>
              <input
                type="range"
                min={0.2}
                max={2.0}
                step={0.1}
                value={sampleTemp}
                onChange={(e) => setSampleTemp(Number(e.target.value))}
              />
            </label>
            <div className="param-seg">
              {(['Top-P', 'Top-K', 'Argmax', 'Sampling'] as const).map((st) => (
                <button
                  key={st}
                  type="button"
                  className={`seg-btn ${sampleStrategy === st ? 'active' : ''}`}
                  onClick={() => setSampleStrategy(st)}
                >
                  {st}
                </button>
              ))}
            </div>
          </div>

          <Pipeline
            {...shared}
            title="自回归采样闭环：末位 Logits → 温度 Softmax 漏斗 → 准星采样 → 拼回 idx"
            phase="inference"
          >
            <TensorBlock
              shape="[B, 1, V]"
              label="logits_last"
              depthLabel="B"
              heightLabel="1"
              widthLabel="V"
              slices={2}
              outAction="温度缩放"
            />
            <SoftmaxFunnel
              label={`Softmax / ${sampleTemp.toFixed(1)}`}
              temperature={sampleTemp}
              logits={[3.2, 2.1, 1.2, 0.4]}
              inShape="[B, 1, V]"
              outShape="[B, 1, V]"
              selected
              outAction="过滤分布"
            />
            <SamplerDial
              label={`${sampleStrategy} 采样`}
              strategy={sampleStrategy}
              probs={[0.09, 0.56, 0.22, 0.08, 0.05]}
              selectedIndex={sampleStrategy === 'Argmax' ? 1 : (stepCount % 3 === 0 ? 1 : stepCount % 3 === 1 ? 2 : 1)}
              tokenId={1049}
              tokenText="mat"
              inShape="[B, 1, V]"
              outShape="[B, 1]"
              selected
              outAction="拼接回 idx"
            />
            <TensorBlock
              shape="[B, 1]"
              label={`idx_next (B=${B}, 1)`}
              heightLabel="B"
              widthLabel="1"
              slices={1}
              selected
            />
          </Pipeline>
        </>
      )}
    </div>
  );
};
