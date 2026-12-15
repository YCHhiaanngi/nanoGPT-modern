import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  MathFormula,
  type DimensionAnchors,
  type PipelineFitMode,
  type PrecisionDtype,
  type TrainingPhase,
  type ZoomLevel,
} from 'visualdl-kit';
import { LLM_STEPS } from './data/stepsData';
import { highlightPythonLine } from './utils/highlight';
import { StepScenes } from './components/StepScenes';

const BATCH_OPTIONS = [2, 4, 8];
const SEQ_OPTIONS = [4, 8, 16];
const DTYPE_OPTIONS: PrecisionDtype[] = ['bf16', 'fp16', 'fp32', 'fp8'];

export const App: React.FC = () => {
  const [stepIdx, setStepIdx] = useState<number>(0);
  const [subIdx, setSubIdx] = useState<number>(0);
  const [autoPlaying, setAutoPlaying] = useState<boolean>(false);

  // VisualDL-Kit global blueprint controls
  const [zoomLevel, setZoomLevel] = useState<ZoomLevel>('L2');
  const [phase, setPhase] = useState<TrainingPhase>('forward');
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');
  const [dtype, setDtype] = useState<PrecisionDtype>('bf16');
  const [fitMode, setFitMode] = useState<PipelineFitMode>('width');
  const [fontScale, setFontScale] = useState<number>(1.0);
  const [stepCount, setStepCount] = useState<number>(0);

  // Live symbolic anchors (B and T interactive!)
  const [batchSize, setBatchSize] = useState<number>(2);
  const [seqLen, setSeqLen] = useState<number>(4);

  const [showCompare, setShowCompare] = useState<boolean>(false);

  const step = LLM_STEPS[stepIdx];
  const sub = step.substeps[Math.min(subIdx, step.substeps.length - 1)];

  const anchors: DimensionAnchors = useMemo(
    () => ({
      B: batchSize,
      T: seqLen,
      C: 768,
      H: 12,
      H_kv: 4,
      D: 64,
      H_ffn: 2048,
      V: 50304,
      T_past: Math.max(1, seqLen - 1),
      T_k: seqLen,
    }),
    [batchSize, seqLen],
  );

  const goStep = useCallback((nextIdx: number) => {
    const clamped = Math.max(0, Math.min(LLM_STEPS.length - 1, nextIdx));
    setStepIdx(clamped);
    setSubIdx(0);
    setStepCount((c) => c + 1);
  }, []);

  const handleReplay = useCallback(() => {
    setSubIdx(0);
    setStepCount((c) => c + 1);
  }, []);

  // Auto-play progression through substeps and steps
  useEffect(() => {
    if (!autoPlaying) return;
    const timer = window.setInterval(() => {
      setStepCount((c) => c + 1);
      setSubIdx((prevSub) => {
        const curStep = LLM_STEPS[stepIdx];
        if (prevSub + 1 < curStep.substeps.length) {
          return prevSub + 1;
        }
        setStepIdx((prevStep) => (prevStep + 1) % LLM_STEPS.length);
        return 0;
      });
    }, 2600);
    return () => window.clearInterval(timer);
  }, [autoPlaying, stepIdx]);

  // Keyboard shortcuts matching original animation/
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')) {
        return;
      }

      if (e.key === 'ArrowRight') {
        e.preventDefault();
        setAutoPlaying(false);
        goStep(stepIdx + 1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setAutoPlaying(false);
        goStep(stepIdx - 1);
      } else if (e.key === ' ') {
        e.preventDefault();
        setAutoPlaying(false);
        setSubIdx((s) => (s + 1) % LLM_STEPS[stepIdx].substeps.length);
        setStepCount((c) => c + 1);
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        handleReplay();
      } else if (/^[0-9]$/.test(e.key)) {
        e.preventDefault();
        setAutoPlaying(false);
        const idx = e.key === '0' ? 9 : Number(e.key) - 1;
        goStep(idx);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [goStep, handleReplay, stepIdx]);

  const activeLineSet = useMemo(() => new Set(sub.activeLines), [sub.activeLines]);

  const cycleBatch = () => {
    const idx = BATCH_OPTIONS.indexOf(batchSize);
    setBatchSize(BATCH_OPTIONS[(idx + 1) % BATCH_OPTIONS.length]);
  };

  const cycleSeq = () => {
    const idx = SEQ_OPTIONS.indexOf(seqLen);
    setSeqLen(SEQ_OPTIONS[(idx + 1) % SEQ_OPTIONS.length]);
  };

  const cycleDtype = () => {
    const idx = DTYPE_OPTIONS.indexOf(dtype);
    setDtype(DTYPE_OPTIONS[(idx + 1) % DTYPE_OPTIONS.length]);
  };

  return (
    <div className={`app-shell theme-${theme}`}>
      {/* 吸顶导航栏 */}
      <header className="sticky-header">
        <div className="header-top">
          <div className="brand-group">
            <span className="brand-badge">VisualDL-Kit 对比版</span>
            <h1>
              <code>model.py</code> 张量形状与数据流
            </h1>
            <div className="anchor-pills" title="点击动态修改符号锚点 B / T / 精度，实时重算 Port Snap 与 L3 显存/FLOPs">
              <button type="button" className="anchor-chip interactive" onClick={cycleBatch}>
                B={batchSize} ↻
              </button>
              <button type="button" className="anchor-chip interactive" onClick={cycleSeq}>
                T={seqLen} ↻
              </button>
              <span className="anchor-chip">C=768 · H=12 · H<sub>kv</sub>=4 · D=64 · H<sub>ffn</sub>=2048</span>
              <button type="button" className="anchor-chip interactive" onClick={cycleDtype}>
                {dtype.toUpperCase()} ↻
              </button>
            </div>
          </div>

          <div className="header-controls">
            <button
              type="button"
              className={`btn btn-ghost ${showCompare ? 'btn-active-soft' : ''}`}
              onClick={() => setShowCompare((v) => !v)}
            >
              ⇄ 版本对比
            </button>
            <span className="step-counter">
              {String(stepIdx + 1).padStart(2, '0')} / {String(LLM_STEPS.length).padStart(2, '0')}
            </span>
            <button
              type="button"
              className="btn btn-ghost"
              disabled={stepIdx === 0}
              onClick={() => {
                setAutoPlaying(false);
                goStep(stepIdx - 1);
              }}
              title="上一步 (←)"
            >
              ← 上一步
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={stepIdx === LLM_STEPS.length - 1}
              onClick={() => {
                setAutoPlaying(false);
                goStep(stepIdx + 1);
              }}
              title="下一步 (→)"
            >
              下一步 →
            </button>
          </div>
        </div>

        {/* 10 步水平导航条 */}
        <nav className="step-nav" aria-label="步骤导航">
          {LLM_STEPS.map((s, idx) => (
            <button
              key={s.id}
              type="button"
              className={`step-tab ${idx === stepIdx ? 'active' : ''}`}
              onClick={() => {
                setAutoPlaying(false);
                goStep(idx);
              }}
            >
              <span className="step-num">{String(idx + 1).padStart(2, '0')}</span>
              <span className="step-name">{s.shortTitle}</span>
              <span className={`lvl-tag lvl-${s.level.toLowerCase()}`}>{s.level}</span>
            </button>
          ))}
        </nav>
      </header>

      {/* 可折叠的原版 vs VisualDL-Kit 对比面板 */}
      {showCompare && (
        <section className="compare-drawer">
          <div className="compare-inner">
            <div className="compare-head">
              <strong>原版手写 SVG (`animation/`) vs VisualDL-Kit 对比版 (`animation-visualdl/`)</strong>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setShowCompare(false)}>
                收起 ✕
              </button>
            </div>
            <div className="compare-grid">
              <div className="compare-col">
                <div className="compare-col-title">原版 `animation/`（已完整保留）</div>
                <ul>
                  <li>纯原生 HTML + CSS + 手工坐标 SVG（1540 行 `visuals.js`），支持 `file://` 直接打开</li>
                  <li>固定单套浅色视觉风格与固定静态超参数（`B=2, T=4`）</li>
                  <li>依赖外部 MathJax CDN 渲染公式，无内置硬件显存/FLOPs 估算</li>
                  <li>通过自定义 SVG 元素 `transform` 展现单步张量几何变形</li>
                </ul>
              </div>
              <div className="compare-col highlight">
                <div className="compare-col-title">本版 `animation-visualdl/`（`npm visualdl-kit@0.1.0`）</div>
                <ul>
                  <li>声明式 React + SVG 组件管线（`&lt;Pipeline&gt;`、`&lt;TensorBlock&gt;`、`&lt;ResidualBridge&gt;`、`&lt;RoPECompass&gt;`、`&lt;SoftmaxFunnel&gt;` 等）</li>
                  <li>自动 **Port Snap 端口形状校验**（第 7 步支持一键触发珊瑚红错位断口演示）</li>
                  <li>支持实时切换 **L1/L2/L3 缩放**、**forward/backward/optimize/inference 阶段**、**Dark/Light 蓝图主题** 与动态 `B/T/dtype`</li>
                  <li>内置离线 **MathJax v3 SVG** 与悬停 L3 硬件估算卡片（Activation / Param Memory / FLOPs / HBM·SRAM）</li>
                </ul>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* 主工作区：左代码对照，右 VisualDL-Kit 蓝图画布 + 离线公式 */}
      <main className="workspace">
        {/* 左侧：代码对照面板 */}
        <aside className="code-pane">
          <div className="code-header">
            <div className="file-tab">
              <span className="file-dot" />
              <span>{step.codeTitle}</span>
              <span className="line-range-badge">{step.lineRange}</span>
            </div>
            <span className="abstraction-pill">{step.levelLabel}</span>
          </div>

          <div className="code-body">
            {step.codeLines.map((item, i) => {
              const isActive = activeLineSet.has(item.ln);
              return (
                <div key={`${step.id}-${i}`} className={`code-line ${isActive ? 'active' : ''}`}>
                  <span className="line-no">{item.ln}</span>
                  <code className="line-src">{highlightPythonLine(item.text)}</code>
                </div>
              );
            })}
          </div>

          <div className="code-footer">
            <div className="code-callout-text">{step.codeCallout}</div>
          </div>
        </aside>

        {/* 右侧：VisualDL-Kit 动态画布 + 离线 MathJax 公式要点 */}
        <section className="viz-pane">
          <div className="stage-card">
            <div className="stage-header">
              <h2>{step.title}</h2>
              <div className="vdl-controls-bar">
                {/* Zoom Level: L1 / L2 / L3 */}
                <div className="ctrl-group" title="VisualDL-Kit 全局缩放层级">
                  <span className="ctrl-label">缩放</span>
                  {(['L1', 'L2', 'L3'] as ZoomLevel[]).map((lvl) => (
                    <button
                      key={lvl}
                      type="button"
                      className={`ctrl-pill ${zoomLevel === lvl ? 'active' : ''}`}
                      onClick={() => setZoomLevel(lvl)}
                    >
                      {lvl}
                    </button>
                  ))}
                </div>

                {/* Phase: forward / backward / optimize / inference */}
                <div className="ctrl-group" title="训练 / 执行阶段（驱动流向、反向梯度波、优化脉冲与推理态）">
                  <span className="ctrl-label">阶段</span>
                  {(
                    [
                      ['forward', '前向'],
                      ['backward', '反向'],
                      ['optimize', '优化'],
                      ['inference', '推理'],
                    ] as [TrainingPhase, string][]
                  ).map(([ph, label]) => (
                    <button
                      key={ph}
                      type="button"
                      className={`ctrl-pill phase-${ph} ${phase === ph ? 'active' : ''}`}
                      onClick={() => setPhase(ph)}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {/* Fit, Font scale & Theme */}
                <div className="ctrl-group">
                  <button
                    type="button"
                    className={`ctrl-pill ${fitMode === 'width' ? 'active' : ''}`}
                    onClick={() => setFitMode((m) => (m === 'width' ? 'none' : 'width'))}
                    title="自动宽度适配 (Pipeline fit='width')"
                  >
                    {fitMode === 'width' ? 'Auto-Fit' : '1:1 滚动'}
                  </button>
                  <button
                    type="button"
                    className="ctrl-pill"
                    onClick={() => setFontScale((f) => Number(Math.max(0.85, f - 0.1).toFixed(2)))}
                    title="缩小组件字号"
                  >
                    A−
                  </button>
                  <button
                    type="button"
                    className="ctrl-pill"
                    onClick={() => setFontScale((f) => Number(Math.min(1.25, f + 0.1).toFixed(2)))}
                    title="放大组件字号"
                  >
                    A+
                  </button>
                  <button
                    type="button"
                    className="ctrl-pill"
                    onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
                    title="切换深色 / 浅色工程蓝图主题"
                  >
                    {theme === 'dark' ? '☀ 浅色' : '☾ 深色'}
                  </button>
                </div>
              </div>
            </div>

            {/* 子阶段切换与播放工具栏 */}
            <div className="stage-toolbar">
              <div className="substep-tabs">
                {step.substeps.map((ss, idx) => (
                  <button
                    key={ss.label}
                    type="button"
                    className={`sub-tab ${idx === subIdx ? 'active' : ''}`}
                    onClick={() => {
                      setAutoPlaying(false);
                      setSubIdx(idx);
                      setStepCount((c) => c + 1);
                    }}
                  >
                    {ss.label}
                  </button>
                ))}
              </div>
              <div className="stage-actions">
                <button type="button" className="btn btn-sm btn-outline" onClick={handleReplay} title="重播 / 步进 (R)">
                  ↻ 步进
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${autoPlaying ? 'btn-primary' : 'btn-outline'}`}
                  onClick={() => setAutoPlaying((v) => !v)}
                  title="自动演示"
                >
                  {autoPlaying ? '⏸ 暂停' : '▶ 自动'}
                </button>
              </div>
            </div>

            {/* VisualDL-Kit Pipeline 舞台画布 */}
            <div className="stage-canvas">
              <StepScenes
                stepIndex={stepIdx}
                substepIndex={subIdx}
                anchors={anchors}
                zoomLevel={zoomLevel}
                phase={phase}
                dtype={dtype}
                theme={theme}
                scale={1}
                fontScale={fontScale}
                fit={fitMode}
                density="comfortable"
                stepCount={stepCount}
                onJumpStep={(idx) => {
                  setAutoPlaying(false);
                  goStep(idx);
                }}
              />
            </div>

            {/* 子阶段解说与所用 visualdl-kit 原语标签 */}
            <div className="substep-caption">
              <div className="caption-text">{sub.caption}</div>
              <div className="kit-badges" title="本步使用的 visualdl-kit 组件">
                {step.kitPrimitives.map((p) => (
                  <span key={p} className="kit-badge">
                    &lt;{p}&gt;
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* 离线 MathJax v3 SVG 公式与精炼要点卡片 */}
          <div className="math-card">
            <div className="math-content">
              <MathFormula tex={step.tex} display fontSize={`${(0.95 * fontScale).toFixed(2)}rem`} />
            </div>
            <div className="explain-content">
              <ul>
                {step.explain.map((item) => (
                  <li key={item.title}>
                    <b>{item.title}</b>：{item.body}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      </main>

      <footer className="bottom-hint">
        快捷键：<code>←</code> / <code>→</code> 切步骤 · <code>Space</code> 切子阶段 · <code>R</code> 步进 · <code>1</code>–<code>0</code> 跳转 · 悬停任意组件查看 <b>L3 数学公式与 HBM/SRAM 显存估算</b>
      </footer>
    </div>
  );
};
