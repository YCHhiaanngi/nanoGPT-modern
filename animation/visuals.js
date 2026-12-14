/**
 * 现代 LLM 张量形状动态图解渲染引擎
 * 统一视觉语法：
 *   1. 数据张量 (Data)    = 矩形 + 大括号标出活跃维度含义；与当前算子无关的 B / T 维统一表现为 3D 堆叠厚度并沿斜边标注
 *   2. 线性映射 (Mapping) = 水平梯形 (左输入 → 右输出，扩张外张 / 压缩收束 / 等维微束腰)，两端清晰标注输入与输出维度
 *   3. 连接箭头 (Action)  = 每条箭头均标注清晰动作词（进入 / 查表 / 分发 / 投影 / 拼接 / 复制 / 切片 / 残差相加等）
 */

(function () {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const GROUP_COLORS = ['#2563eb', '#059669', '#d97706', '#9333ea'];
  const GROUP_SOFT   = ['#dbeafe', '#d1fae5', '#fef3c7', '#f3e8ff'];
  const TOKENS = ['The', 'cat', 'sat', 'on'];

  let currentStep = 0;
  let currentSub = 0;
  let autoPlayTimer = null;
  let replayTimer = null;
  let sceneHandle = null;

  const elStepNav = document.getElementById('stepNav');
  const elCodeTitle = document.getElementById('codeFileTitle');
  const elCodeRange = document.getElementById('codeLineRange');
  const elAbsPill = document.getElementById('abstractionPill');
  const elCodeContainer = document.getElementById('codeContainer');
  const elCodeCallout = document.getElementById('codeCalloutText');
  const elStepIndexTag = document.getElementById('stepIndexTag');
  const elStepTitle = document.getElementById('stepTitle');
  const elSubTabs = document.getElementById('substepTabs');
  const elStageCanvas = document.getElementById('stageCanvas');
  const elSubCaption = document.getElementById('substepCaption');
  const elMathContent = document.getElementById('mathContent');
  const elExplainContent = document.getElementById('explainContent');
  const btnPrev = document.getElementById('btnPrev');
  const btnNext = document.getElementById('btnNext');
  const btnReplay = document.getElementById('btnReplay');
  const btnAutoPlay = document.getElementById('btnAutoPlay');

  // ==========================================================================
  // 核心 SVG 图元库
  // ==========================================================================
  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  function createRootSvg(w = 880, h = 365) {
    const svg = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img' });
    const defs = svgEl('defs');
    [
      ['arrow-slate', '#64748b'],
      ['arrow-blue', '#2563eb'],
      ['arrow-green', '#059669'],
      ['arrow-purple', '#7c3aed'],
      ['arrow-amber', '#d97706'],
      ['arrow-cyan', '#0891b2']
    ].forEach(([id, color]) => {
      const m = svgEl('marker', {
        id, viewBox: '0 0 10 10', refX: 8, refY: 5,
        markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse'
      });
      m.appendChild(svgEl('path', { d: 'M 0 1 L 10 5 L 0 9 z', fill: color }));
      defs.appendChild(m);
    });
    svg.appendChild(defs);
    return svg;
  }

  /**
   * 绘制精致矢量大括号 (Curly Brace) 并在尖端旁标注维度含义
   * side: 'top' | 'bottom' | 'left' | 'right'
   */
  function addBrace(parent, x1, y1, x2, y2, side, label, opts = {}) {
    const g = svgEl('g', { class: opts.cls || '' });
    const d = opts.depth || 8;
    const color = opts.color || '#64748b';
    const textColor = opts.textColor || '#334155';
    const fontSize = opts.fontSize || 10.5;
    let pathD = '';
    let tx = 0, ty = 0, anchor = 'middle';

    if (side === 'bottom') {
      const y = y1;
      const mid = (x1 + x2) / 2;
      const r = Math.min(6, Math.max(2, (x2 - x1) / 5));
      pathD = `M ${x1} ${y} Q ${x1} ${y + d / 2} ${x1 + r} ${y + d / 2} `
            + `L ${mid - r} ${y + d / 2} Q ${mid} ${y + d / 2} ${mid} ${y + d} `
            + `Q ${mid} ${y + d / 2} ${mid + r} ${y + d / 2} `
            + `L ${x2 - r} ${y + d / 2} Q ${x2} ${y + d / 2} ${x2} ${y}`;
      tx = mid; ty = y + d + 14; anchor = 'middle';
    } else if (side === 'top') {
      const y = y1;
      const mid = (x1 + x2) / 2;
      const r = Math.min(6, Math.max(2, (x2 - x1) / 5));
      pathD = `M ${x1} ${y} Q ${x1} ${y - d / 2} ${x1 + r} ${y - d / 2} `
            + `L ${mid - r} ${y - d / 2} Q ${mid} ${y - d / 2} ${mid} ${y - d} `
            + `Q ${mid} ${y - d / 2} ${mid + r} ${y - d / 2} `
            + `L ${x2 - r} ${y - d / 2} Q ${x2} ${y - d / 2} ${x2} ${y}`;
      tx = mid; ty = y - d - 6; anchor = 'middle';
    } else if (side === 'left') {
      const x = x1;
      const mid = (y1 + y2) / 2;
      const r = Math.min(6, Math.max(2, (y2 - y1) / 5));
      pathD = `M ${x} ${y1} Q ${x - d / 2} ${y1} ${x - d / 2} ${y1 + r} `
            + `L ${x - d / 2} ${mid - r} Q ${x - d / 2} ${mid} ${x - d} ${mid} `
            + `Q ${x - d / 2} ${mid} ${x - d / 2} ${mid + r} `
            + `L ${x - d / 2} ${y2 - r} Q ${x - d / 2} ${y2} ${x} ${y2}`;
      tx = x - d - 5; ty = mid + 3.5; anchor = 'end';
    } else if (side === 'right') {
      const x = x1;
      const mid = (y1 + y2) / 2;
      const r = Math.min(6, Math.max(2, (y2 - y1) / 5));
      pathD = `M ${x} ${y1} Q ${x + d / 2} ${y1} ${x + d / 2} ${y1 + r} `
            + `L ${x + d / 2} ${mid - r} Q ${x + d / 2} ${mid} ${x + d} ${mid} `
            + `Q ${x + d / 2} ${mid} ${x + d / 2} ${mid + r} `
            + `L ${x + d / 2} ${y2 - r} Q ${x + d / 2} ${y2} ${x} ${y2}`;
      tx = x + d + 5; ty = mid + 3.5; anchor = 'start';
    }

    g.appendChild(svgEl('path', {
      d: pathD, fill: 'none', stroke: color, 'stroke-width': 1.35, 'stroke-linecap': 'round'
    }));

    if (label) {
      const lines = String(label).split('\n');
      lines.forEach((ln, idx) => {
        const yOff = (side === 'left' || side === 'right')
          ? (idx - (lines.length - 1) / 2) * 13
          : (side === 'top' ? (idx - (lines.length - 1)) * 13 : idx * 13);
        g.appendChild(svgEl('text', {
          x: tx, y: ty + yOff, 'text-anchor': anchor,
          'font-size': idx === 0 ? fontSize : fontSize - 0.8,
          'font-weight': idx === 0 ? 700 : 500,
          fill: idx === 0 ? textColor : '#64748b',
          class: idx === 0 ? 'svg-mono' : 'svg-label'
        }, ln));
      });
    }

    parent.appendChild(g);
    return g;
  }

  /**
   * 辅助：在 3D 堆叠斜边上绘制厚度标注线 (用于标注 B, T 等与当前算子无关的批/序列厚度)
   */
  function addThicknessMark(parent, x, y, dx, dy, label, opts = {}) {
    const g = svgEl('g', { class: opts.cls || '' });
    // 沿左上斜边外侧偏移 5px 绘制平行测厚双端线
    const ox = -4, oy = -5;
    const x1 = x + ox, y1 = y + oy;
    const x2 = x + dx + ox, y2 = y - dy + oy;
    g.appendChild(svgEl('line', {
      x1, y1, x2, y2, stroke: opts.color || '#64748b', 'stroke-width': 1.3
    }));
    // 两端短刻度
    g.appendChild(svgEl('line', { x1: x1 - 3, y1: y1 - 3, x2: x1 + 3, y2: y1 + 3, stroke: opts.color || '#64748b', 'stroke-width': 1.3 }));
    g.appendChild(svgEl('line', { x1: x2 - 3, y1: y2 - 3, x2: x2 + 3, y2: y2 + 3, stroke: opts.color || '#64748b', 'stroke-width': 1.3 }));

    // 厚度文字放在斜边上方右侧，避免与左侧大括号冲突
    g.appendChild(svgEl('text', {
      x: x2 + 4, y: y2 - 3, 'text-anchor': 'start',
      'font-size': 10, 'font-weight': 700, fill: opts.textColor || '#475569', class: 'svg-mono'
    }, label));

    parent.appendChild(g);
    return g;
  }

  /**
   * 图元 1：数据张量 (矩形 + 可选 3D 堆叠厚度 + 无冲突四周大括号)
   * stackLayers: 堆叠层数 (0 表示单层平面；3 表示明显 3D 堆叠厚度)
   * thicknessLabel: 标在堆叠斜边上的厚度说明，如 "B=2, T=4" 或 "B=2"
   */
  function addDataRect(parent, x, y, w, h, opts = {}) {
    const g = svgEl('g', { class: opts.cls || '', style: opts.style || '' });
    const layers = opts.stackLayers ?? 0;
    const step = opts.stackStep ?? 5;
    const stackDx = layers * step;
    const stackDy = layers * step;

    // 1. 先绘制背后的堆叠层（从最远到最近，表达 B / T 厚度）
    const backLayers = [];
    for (let i = layers; i >= 1; i--) {
      const r = svgEl('rect', {
        x: x + i * step, y: y - i * step, width: w, height: h, rx: opts.rx ?? 4,
        fill: opts.stackFill || '#f1f5f9',
        stroke: opts.stackStroke || '#94a3b8',
        'stroke-width': 1.15,
        class: 'svg-smooth'
      });
      g.appendChild(r);
      backLayers.push(r);
    }

    // 2. 绘制最前面的主数据矩形
    g.appendChild(svgEl('rect', {
      x, y, width: w, height: h, rx: opts.rx ?? 4,
      fill: opts.fill || '#eff6ff',
      stroke: opts.stroke || '#2563eb',
      'stroke-width': opts.sw ?? 1.7,
      class: 'node-shape'
    }));

    if (opts.title) {
      g.appendChild(svgEl('text', {
        x: x + w / 2,
        y: y + (opts.sub ? h / 2 - 4 : h / 2 + 4),
        'text-anchor': 'middle',
        'font-size': opts.titleSize || 12,
        'font-weight': 700,
        fill: opts.titleColor || '#1e3a8a',
        class: 'svg-mono'
      }, opts.title));
    }
    if (opts.sub) {
      g.appendChild(svgEl('text', {
        x: x + w / 2, y: y + h / 2 + 12,
        'text-anchor': 'middle',
        'font-size': opts.subSize || 9.8,
        fill: opts.subColor || '#475569',
        class: 'svg-label'
      }, opts.sub));
    }

    // 3. 厚度标注（严格标在左上堆叠斜边上，与左/右/下大括号零冲突）
    let thicknessNode = null;
    if (layers > 0 && opts.thicknessLabel) {
      thicknessNode = addThicknessMark(g, x, y, stackDx, stackDy, opts.thicknessLabel, {
        color: opts.thicknessColor || '#64748b',
        textColor: opts.thicknessTextColor || '#475569',
        cls: 'svg-smooth'
      });
    }

    // 4. 大括号标注：
    //    - leftBrace 紧贴前面板左侧 (x - 6, y..y+h)
    //    - rightBrace 自动偏移到最外层堆叠卡片右侧 (x + w + stackDx + 6, y - stackDy .. y + h - stackDy)，彻底避免穿越堆叠层！
    //    - bottomBrace 紧贴前面板底部 (x..x+w, y + h + 6)
    //    - topBrace 仅在无 thicknessLabel 时紧贴顶部，若有堆叠则自动抬高至 y - stackDy - 6
    const gap = 6;
    if (opts.leftBrace) {
      addBrace(g, x - gap, y, x - gap, y + h, 'left', opts.leftBrace, { color: opts.braceColor, textColor: opts.braceTextColor });
    }
    if (opts.rightBrace) {
      addBrace(g, x + w + stackDx + gap, y - stackDy, x + w + stackDx + gap, y + h - stackDy, 'right', opts.rightBrace, { color: opts.braceColor, textColor: opts.braceTextColor });
    }
    if (opts.bottomBrace) {
      addBrace(g, x, y + h + gap, x + w, y + h + gap, 'bottom', opts.bottomBrace, { color: opts.braceColor, textColor: opts.braceTextColor });
    }
    if (opts.topBrace) {
      const ty = y - stackDy - gap;
      addBrace(g, x + stackDx, ty, x + w + stackDx, ty, 'top', opts.topBrace, { color: opts.braceColor, textColor: opts.braceTextColor });
    }

    g._backLayers = backLayers;
    g._thicknessNode = thicknessNode;
    parent.appendChild(g);
    return g;
  }

  /**
   * 图元 2：线性映射 / 投影张量 (严格水平左→右梯形 + 两端维度清晰分离标注)
   * - 扩张 (hLeft < hRight)：左窄右宽水平梯形
   * - 压缩 (hLeft > hRight)：左宽右窄水平梯形
   * - 等维 (hLeft == hRight)：水平微束腰双梯形 (两端等高且垂直，绝不旋转错向，一眼区分于数据矩形)
   */
  function addMappingTrap(parent, x, cy, w, hLeft, hRight, opts = {}) {
    const g = svgEl('g', { class: opts.cls || '', style: opts.style || '' });
    let pts;
    if (Math.abs(hLeft - hRight) < 2) {
      const pinch = opts.pinch ?? 7;
      const mx = x + w / 2;
      pts = `${x},${cy - hLeft / 2} ${mx},${cy - hLeft / 2 + pinch} ${x + w},${cy - hRight / 2} `
          + `${x + w},${cy + hRight / 2} ${mx},${cy + hLeft / 2 - pinch} ${x},${cy + hLeft / 2}`;
    } else {
      pts = `${x},${cy - hLeft / 2} ${x + w},${cy - hRight / 2} ${x + w},${cy + hRight / 2} ${x},${cy + hLeft / 2}`;
    }

    g.appendChild(svgEl('polygon', {
      points: pts,
      fill: opts.fill || '#f5f3ff',
      stroke: opts.stroke || '#7c3aed',
      'stroke-width': opts.sw ?? 1.8,
      'stroke-linejoin': 'round',
      class: 'node-shape'
    }));

    // 映射名称居中
    if (opts.title) {
      g.appendChild(svgEl('text', {
        x: x + w / 2,
        y: cy + (opts.sub ? -3 : 4),
        'text-anchor': 'middle',
        'font-size': opts.titleSize || 11.5,
        'font-weight': 700,
        fill: opts.titleColor || '#5b21b6',
        class: 'svg-mono'
      }, opts.title));
    }
    if (opts.sub) {
      g.appendChild(svgEl('text', {
        x: x + w / 2, y: cy + 12,
        'text-anchor': 'middle',
        'font-size': 9.5,
        fill: '#64748b',
        class: 'svg-label'
      }, opts.sub));
    }

    // 两端维度标注：统一放在梯形左端下角外侧 / 右端下角外侧 (或 top)，避免与梯形顶部文字或箭头冲突
    const dimColor = opts.dimColor || '#6d28d9';
    const dimSide = opts.dimSide || 'bottom'; // 'bottom' 或 'top'
    if (opts.inDim !== undefined) {
      const iy = dimSide === 'top' ? (cy - hLeft / 2 - 7) : (cy + hLeft / 2 + 14);
      g.appendChild(svgEl('text', {
        x: x + 2, y: iy, 'text-anchor': 'start',
        'font-size': 10, 'font-weight': 700, fill: dimColor, class: 'svg-mono'
      }, opts.inDim));
    }
    if (opts.outDim !== undefined) {
      const oy = dimSide === 'top' ? (cy - hRight / 2 - 7) : (cy + hRight / 2 + 14);
      g.appendChild(svgEl('text', {
        x: x + w - 2, y: oy, 'text-anchor': 'end',
        'font-size': 10, 'font-weight': 700, fill: dimColor, class: 'svg-mono'
      }, opts.outDim));
    }

    parent.appendChild(g);
    return g;
  }

  /**
   * 图元 3：带动作标签的直线箭头 (例如 "进入"、"投影"、"拼接"、"复制")
   */
  function addActionArrow(parent, x1, y1, x2, y2, action, opts = {}) {
    const g = svgEl('g', { class: opts.cls || '' });
    const color = opts.color || '#64748b';
    const marker = opts.marker || 'arrow-slate';
    g.appendChild(svgEl('line', {
      x1, y1, x2, y2,
      stroke: color, 'stroke-width': opts.sw || 1.9,
      'marker-end': `url(#${marker})`,
      class: opts.flow ? 'flow-line' : ''
    }));
    if (action) {
      const mx = (x1 + x2) / 2 + (opts.dx || 0);
      const my = (y1 + y2) / 2 + (opts.dy ?? -10);
      // 柔和白底描边，防止文字被虚线或网格干扰
      g.appendChild(svgEl('text', {
        x: mx, y: my, 'text-anchor': 'middle',
        'font-size': opts.fontSize || 10.5, 'font-weight': 700,
        fill: opts.textColor || color,
        stroke: '#ffffff', 'stroke-width': 3.5, 'paint-order': 'stroke',
        class: 'svg-label'
      }, action));
    }
    parent.appendChild(g);
    return g;
  }

  /**
   * 图元 4：带动作标签的曲线箭头
   */
  function addCurvedActionArrow(parent, d, lx, ly, action, opts = {}) {
    const g = svgEl('g', { class: opts.cls || '' });
    const color = opts.color || '#64748b';
    const marker = opts.marker || 'arrow-slate';
    g.appendChild(svgEl('path', {
      d, fill: 'none', stroke: color, 'stroke-width': opts.sw || 1.9,
      'stroke-dasharray': opts.dash || null,
      'marker-end': `url(#${marker})`,
      class: opts.flow ? 'flow-line' : ''
    }));
    if (action) {
      g.appendChild(svgEl('text', {
        x: lx, y: ly, 'text-anchor': 'middle',
        'font-size': opts.fontSize || 10.5, 'font-weight': 700,
        fill: opts.textColor || color,
        stroke: '#ffffff', 'stroke-width': 4, 'paint-order': 'stroke',
        class: 'svg-label'
      }, action));
    }
    parent.appendChild(g);
    return g;
  }

  // ==========================================================================
  // 安全单遍 Python 语法高亮
  // ==========================================================================
  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function highlightPython(line) {
    const esc = escapeHtml(line);
    const re = /(#.*$)|('(?:\\.|[^'])*'|"(?:\\.|[^"])*")|\b(def|class|if|else|elif|for|in|return|is|not|and|or|None|True|False)\b|\b(self)\b|\b(\d+(?:\.\d+)?)\b/g;
    return esc.replace(re, (m, cmt, str, kw, selfKw, num) => {
      if (cmt) return `<span class="tok-cmt">${cmt}</span>`;
      if (str) return `<span class="tok-str">${str}</span>`;
      if (kw) return `<span class="tok-kw">${kw}</span>`;
      if (selfKw) return `<span class="tok-self">${selfKw}</span>`;
      if (num) return `<span class="tok-num">${num}</span>`;
      return m;
    });
  }

  // ==========================================================================
  // 10 个步骤的宽敞清晰动态场景 (统一 viewBox 880 × 365)
  // ==========================================================================

  // ---------- STEP 1: 全局宏观总览 ----------
  function buildStep1(container) {
    const svg = createRootSvg(880, 350);

    // 1. idx 数据堆叠块 (特征维=1 ID, 厚度=B=2,T=4)
    const gIdx = addDataRect(svg, 64, 174, 38, 42, {
      title: 'idx', titleSize: 11, stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#f8fafc', stroke: '#475569', titleColor: '#0f172a',
      leftBrace: '1\nID', cls: 'svg-node-click svg-smooth'
    });
    gIdx.onclick = () => goToStep(1);

    addActionArrow(svg, 118, 195, 160, 195, '进入', { color: '#64748b', marker: 'arrow-slate' });

    // 2. wte 扩张梯形 (1 → 768)
    const gWte = addMappingTrap(svg, 164, 195, 86, 42, 102, {
      title: 'wte', sub: '词嵌入', inDim: '1', outDim: '768',
      fill: '#f5f3ff', stroke: '#7c3aed', titleColor: '#5b21b6',
      cls: 'svg-node-click svg-smooth'
    });
    gWte.onclick = () => goToStep(1);

    addActionArrow(svg, 254, 195, 298, 195, '查表', { color: '#2563eb', marker: 'arrow-blue', flow: true });

    // 3. 残差流数据堆叠块 x (高=768, 厚度=B=2,T=4)
    const gX0 = addDataRect(svg, 302, 144, 42, 102, {
      title: 'x', stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8',
      bottomBrace: 'C=768', cls: 'svg-node-click svg-smooth'
    });
    gX0.onclick = () => goToStep(2);

    addActionArrow(svg, 360, 195, 404, 195, '送入', { color: '#2563eb', marker: 'arrow-blue', flow: true });

    // 4. ×12 Decoder Blocks 容器
    const gBlocks = svgEl('g', { class: 'svg-node-click svg-smooth' });
    gBlocks.appendChild(svgEl('rect', {
      x: 408, y: 120, width: 152, height: 150, rx: 12,
      fill: '#f8fafc', stroke: '#7c3aed', 'stroke-width': 1.8, 'stroke-dasharray': '6 4', class: 'node-shape'
    }));
    gBlocks.appendChild(svgEl('text', {
      x: 484, y: 144, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#6d28d9', class: 'svg-label'
    }, '× 12 Decoder Blocks'));
    gBlocks.appendChild(svgEl('rect', { x: 422, y: 158, width: 124, height: 38, rx: 6, fill: '#eff6ff', stroke: '#93c5fd' }));
    gBlocks.appendChild(svgEl('text', { x: 484, y: 181, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 600, fill: '#1e40af', class: 'svg-label' }, 'GQA + RoPE + 残差'));
    gBlocks.appendChild(svgEl('rect', { x: 422, y: 206, width: 124, height: 38, rx: 6, fill: '#f5f3ff', stroke: '#c4b5fd' }));
    gBlocks.appendChild(svgEl('text', { x: 484, y: 229, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 600, fill: '#5b21b6', class: 'svg-label' }, 'SwiGLU FFN + 残差'));
    gBlocks.onclick = () => goToStep(3);
    svg.appendChild(gBlocks);

    addActionArrow(svg, 564, 195, 610, 195, '归一化后', { color: '#7c3aed', marker: 'arrow-purple', flow: true });

    // 5. lm_head 扩张梯形 (768 → 50304)
    const gHead = addMappingTrap(svg, 614, 195, 92, 92, 156, {
      title: 'lm_head', sub: '词表投影', inDim: '768', outDim: '50304',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857', dimColor: '#047857',
      cls: 'svg-node-click svg-smooth'
    });
    gHead.onclick = () => goToStep(9);

    addActionArrow(svg, 710, 195, 752, 195, '输出', { color: '#059669', marker: 'arrow-green', flow: true });

    // 6. logits 输出堆叠块 (高=50304, 厚度=B=2,T=4)
    const gOut = addDataRect(svg, 756, 117, 42, 156, {
      title: 'logits', titleSize: 10.5, stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857',
      rightBrace: 'V\n50304', cls: 'svg-node-click svg-smooth'
    });
    gOut.onclick = () => goToStep(9);

    // 顶部 Weight Tying 弧线（避开所有厚度标注）
    svg.appendChild(svgEl('path', {
      d: 'M 207 140 C 207 36, 660 36, 660 112',
      fill: 'none', stroke: '#94a3b8', 'stroke-width': 1.4, 'stroke-dasharray': '4 4'
    }));
    svg.appendChild(svgEl('text', {
      x: 434, y: 48, 'text-anchor': 'middle', 'font-size': 11, fill: '#64748b', class: 'svg-label'
    }, 'Weight Tying：wte 与 lm_head 共享权重 (50304 × 768)'));

    container.appendChild(svg);

    return {
      update(sub) {
        const op = [
          [1, 1, 1, 0.35, 0.35, 0.35],
          [0.35, 0.35, 0.85, 1, 0.35, 0.35],
          [0.35, 0.35, 0.35, 0.45, 1, 1]
        ][sub] || [1, 1, 1, 1, 1, 1];
        [gIdx, gWte, gX0, gBlocks, gHead, gOut].forEach((g, i) => { g.style.opacity = op[i]; });
      }
    };
  }

  // ---------- STEP 2: 词嵌入查表 (ID 堆叠块 → wte 扩张梯形 → 768 堆叠块) ----------
  function buildStep2(container) {
    const svg = createRootSvg(880, 355);

    // 左：idx 数据堆叠块 (高=1 标量ID, 厚度=B=2, T=4)
    addDataRect(svg, 94, 152, 58, 48, {
      title: 'idx', sub: '整数ID', stackLayers: 3, stackStep: 6,
      thicknessLabel: '厚度: B=2, T=4',
      fill: '#f8fafc', stroke: '#475569', titleColor: '#0f172a',
      leftBrace: '1\n标量'
    });

    addActionArrow(svg, 174, 176, 256, 176, '查表进入', { color: '#64748b', marker: 'arrow-slate' });

    // 中：wte 扩张梯形 (左=1 ID → 右=768 特征维，方向严格左窄右宽！)
    addMappingTrap(svg, 262, 176, 156, 48, 148, {
      title: 'wte 查表', sub: '词表 50304 × 768',
      inDim: '1 (ID)', outDim: 'C = 768',
      fill: '#f5f3ff', stroke: '#7c3aed', titleColor: '#5b21b6'
    });

    addActionArrow(svg, 424, 176, 514, 176, '抽取升维', { color: '#2563eb', marker: 'arrow-blue', flow: true });

    // 右：输出堆叠块 x (高=768, 厚度=B=2, T=4) — 4 个 token 切片平滑展开呈现厚度！
    const gOutWrap = svgEl('g', { class: 'svg-smooth' });
    const gOut = addDataRect(gOutWrap, 520, 102, 74, 148, {
      title: 'x', sub: '连续向量', stackLayers: 3, stackStep: 6,
      thicknessLabel: '厚度: B=2, T=4',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8',
      rightBrace: 'C = 768\n特征维度'
    });
    svg.appendChild(gOutWrap);

    // 底部（阶段 ③）：无 wpe + 同步切出 RoPE 频率表
    const gNoWpe = svgEl('text', {
      x: 240, y: 316, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 600, fill: '#b91c1c', class: 'svg-label svg-smooth'
    }, '✕ 已移除绝对位置编码 wpe（不在此处相加）');
    svg.appendChild(gNoWpe);

    const gRope = addDataRect(svg, 520, 286, 128, 44, {
      title: 'freqs_cos / sin', titleSize: 10.5, stackLayers: 2, stackStep: 4,
      thicknessLabel: 'T=4',
      fill: '#f5f3ff', stroke: '#8b5cf6', titleColor: '#6d28d9',
      rightBrace: 'D=64 (头维)', cls: 'svg-smooth'
    });

    container.appendChild(svg);

    return {
      update(sub) {
        if (sub === 0) {
          gOutWrap.style.opacity = '0.22';
          gOutWrap.style.transform = 'translateX(-22px)';
        } else {
          gOutWrap.style.opacity = '1';
          gOutWrap.style.transform = 'translateX(0px)';
        }
        gNoWpe.style.opacity = sub === 2 ? '1' : '0.22';
        gRope.style.opacity = sub === 2 ? '1' : '0.22';
      }
    };
  }

  // ---------- STEP 3: RMSNorm (768 堆叠块 → 768→1 压缩梯形 → 1→768 扩张梯形 → 768 堆叠块) ----------
  function buildStep3(container) {
    const svg = createRootSvg(880, 355);

    // 顶部残差旁路（从输入线上引出，绕过 RMSNorm 与子层直达后续残差相加点）
    const gResid = addCurvedActionArrow(
      svg,
      'M 186 193 L 186 42 L 826 42',
      506, 33, '残差直通（原 x 绕过子层，留待后续相加）',
      { color: '#475569', marker: 'arrow-slate', dash: '6 4', cls: 'svg-smooth' }
    );

    // 左：输入堆叠块 x (高=768, 厚度=B=2, T=4)
    addDataRect(svg, 96, 126, 52, 134, {
      title: 'x', stackLayers: 3, stackStep: 5,
      thicknessLabel: 'B=2, T=4',
      fill: '#f8fafc', stroke: '#475569', titleColor: '#0f172a',
      leftBrace: 'C=768\n特征维'
    });

    addActionArrow(svg, 168, 193, 232, 193, '升 fp32 进入', { color: '#0891b2', marker: 'arrow-cyan' });

    // 中左：归约压缩梯形 (768 → 1)
    const gTrap1 = addMappingTrap(svg, 238, 193, 122, 134, 34, {
      title: 'RMS', sub: '均方根归约', inDim: '768', outDim: '1',
      fill: '#ecfeff', stroke: '#0891b2', titleColor: '#0e7490', dimColor: '#0e7490',
      cls: 'svg-smooth'
    });

    addActionArrow(svg, 364, 193, 418, 193, '取倒数', { color: '#0891b2', marker: 'arrow-cyan' });

    // 中间标量胶囊 (1/RMS)
    const gScalar = addDataRect(svg, 422, 176, 56, 34, {
      title: '1/RMS', titleSize: 10.5, stackLayers: 2, stackStep: 4,
      fill: '#cffafe', stroke: '#0891b2', titleColor: '#0e7490',
      bottomBrace: '1 (标量)', cls: 'svg-smooth'
    });

    addActionArrow(svg, 490, 193, 542, 193, '广播', { color: '#d97706', marker: 'arrow-amber' });

    // 中右：广播扩张梯形 (1 → 768, × γ)
    const gTrap2 = addMappingTrap(svg, 546, 193, 114, 34, 134, {
      title: '× γ', sub: '通道缩放', inDim: '1', outDim: '768',
      fill: '#fef3c7', stroke: '#d97706', titleColor: '#b45309', dimColor: '#b45309',
      cls: 'svg-smooth'
    });

    addActionArrow(svg, 664, 193, 718, 193, '输出', { color: '#2563eb', marker: 'arrow-blue' });

    // 右：输出堆叠块 x_norm (高=768, 厚度=B=2, T=4)
    const gOut = addDataRect(svg, 722, 126, 52, 134, {
      title: 'x_norm', titleSize: 10.5, stackLayers: 3, stackStep: 5,
      thicknessLabel: 'B=2, T=4',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8',
      rightBrace: 'C=768\n不变', cls: 'svg-smooth'
    });

    container.appendChild(svg);

    return {
      update(sub) {
        gTrap1.style.opacity = '1';
        gScalar.style.opacity = '1';
        gTrap2.style.opacity = sub === 1 ? '1' : '0.3';
        gOut.style.opacity = sub === 1 ? '1' : '0.3';
        gResid.style.opacity = sub === 1 ? '1' : '0.45';
      }
    };
  }

  // ---------- STEP 4: GQA Q/K/V 不对称映射 (高=768 → Q 高768, K/V 高256，全部带 B,T 堆叠厚度) ----------
  function buildStep4(container) {
    const svg = createRootSvg(880, 365);

    // 左：输入堆叠块 x_norm (高=768, 厚度=B=2, T=4)
    addDataRect(svg, 86, 134, 56, 108, {
      title: 'x_norm', titleSize: 11, stackLayers: 3, stackStep: 5,
      thicknessLabel: 'B=2, T=4',
      fill: '#ecfeff', stroke: '#0891b2', titleColor: '#0e7490',
      leftBrace: 'C=768\n特征维'
    });

    // 三条带动作词的分发曲线
    addCurvedActionArrow(svg, 'M 158 164 C 210 164, 214 78, 274 78', 216, 104, '分发', { color: '#2563eb', marker: 'arrow-blue' });
    addActionArrow(svg, 158, 188, 274, 188, '分发', { color: '#059669', marker: 'arrow-green' });
    addCurvedActionArrow(svg, 'M 158 212 C 210 212, 214 298, 274 298', 216, 274, '分发', { color: '#d97706', marker: 'arrow-amber' });

    // 中：三个严格左→右方向的映射梯形
    // Q: 等维微束腰双梯形 (768 → 768)
    // K/V: 左宽右窄压缩梯形 (768 → 256)
    const mQ = addMappingTrap(svg, 280, 78, 144, 82, 82, {
      title: 'q_proj', inDim: '768', outDim: '768',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8', dimColor: '#1d4ed8', cls: 'svg-smooth'
    });
    const mK = addMappingTrap(svg, 280, 188, 144, 82, 34, {
      title: 'k_proj', inDim: '768', outDim: '256',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857', dimColor: '#047857', cls: 'svg-smooth'
    });
    const mV = addMappingTrap(svg, 280, 298, 144, 82, 34, {
      title: 'v_proj', inDim: '768', outDim: '256',
      fill: '#fffbeb', stroke: '#d97706', titleColor: '#b45309', dimColor: '#b45309', cls: 'svg-smooth'
    });

    // 右侧输出箭头（带动作词）
    addActionArrow(svg, 430, 78, 526, 78, '等维投影', { color: '#2563eb', marker: 'arrow-blue' });
    addActionArrow(svg, 430, 188, 526, 188, '压缩投影 (1/3)', { color: '#059669', marker: 'arrow-green' });
    addActionArrow(svg, 430, 298, 526, 298, '压缩投影 (1/3)', { color: '#d97706', marker: 'arrow-amber' });

    // 右：严格对应梯形右端高度的输出数据堆叠块 (Q 高82, K/V 高34)
    const gOut = svgEl('g', { class: 'svg-smooth' });
    addDataRect(gOut, 532, 37, 68, 82, {
      title: 'Q', stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8',
      rightBrace: '768\n12头 × 64'
    });
    addDataRect(gOut, 532, 171, 68, 34, {
      title: 'K', stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857',
      rightBrace: '256 (4头 × 64)'
    });
    addDataRect(gOut, 532, 281, 68, 34, {
      title: 'V', stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#fffbeb', stroke: '#d97706', titleColor: '#b45309',
      rightBrace: '256 (4头 × 64)'
    });
    svg.appendChild(gOut);

    container.appendChild(svg);

    return {
      update(sub) {
        if (sub === 0) {
          gOut.style.opacity = '0.22';
          gOut.style.transform = 'translateX(-16px)';
          [mQ, mK, mV].forEach(m => { m.style.opacity = '1'; });
        } else {
          gOut.style.opacity = '1';
          gOut.style.transform = 'translateX(0px)';
        }
      }
    };
  }

  // ---------- STEP 5: .view() 切分 + .transpose(1, 2) 换轴 (B=2 为堆叠厚度，T×C 平面变形) ----------
  function buildStep5(container) {
    const svg = createRootSvg(880, 365);

    // 顶部动态动作徽章
    const actionBadge = svgEl('g');
    actionBadge.appendChild(svgEl('rect', { x: 300, y: 12, width: 280, height: 28, rx: 14, fill: '#eff6ff', stroke: '#93c5fd', 'stroke-width': 1.3 }));
    const actionTxt = svgEl('text', {
      x: 440, y: 30, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#1d4ed8', class: 'svg-label'
    }, '');
    actionBadge.appendChild(actionTxt);
    svg.appendChild(actionBadge);

    // 右上角简洁 Batch 厚度图例（此步 T 与 H 均参与变形，仅 B=2 作为堆叠厚度）
    const gBatch = addDataRect(svg, 756, 30, 36, 26, {
      title: 'B', titleSize: 10, stackLayers: 2, stackStep: 4,
      thicknessLabel: '厚度: B=2',
      fill: '#f8fafc', stroke: '#94a3b8', titleColor: '#475569'
    });
    svg.appendChild(gBatch);

    // 阶段 ① 大括号（紧贴大矩形，背后带 B=2 叠层）
    const braceS0 = svgEl('g', { class: 'svg-smooth' });
    braceS0.appendChild(svgEl('rect', { x: 204, y: 86, width: 480, height: 156, rx: 5, fill: '#f1f5f9', stroke: '#cbd5e1' }));
    addBrace(braceS0, 184, 96, 184, 252, 'left', 'T=4\n序列');
    addBrace(braceS0, 194, 264, 674, 264, 'bottom', 'C = 256 (4 个头并排连续)');
    svg.appendChild(braceS0);

    // 阶段 ② 大括号（.view 逻辑切分）
    const braceS1 = svgEl('g', { class: 'svg-smooth' });
    addBrace(braceS1, 152, 96, 152, 252, 'left', 'T=4\n序列');
    addBrace(braceS1, 162, 84, 690, 84, 'top', '沿特征维切分：H_kv = 4 个头', { textColor: '#1d4ed8' });
    for (let h = 0; h < 4; h++) {
      addBrace(braceS1, 162 + h * 136, 264, 162 + h * 136 + 120, 264, 'bottom', 'D=64', { color: GROUP_COLORS[h], textColor: GROUP_COLORS[h] });
    }
    svg.appendChild(braceS1);

    // 阶段 ③ 大括号与外框（.transpose 换轴成 4 个独立 T×D 矩阵）
    const braceS2 = svgEl('g', { class: 'svg-smooth' });
    addBrace(braceS2, 96, 68, 784, 68, 'top', '换轴结果：H_kv = 4 个独立头 (每个头拥有一块 T×D 矩阵)', { textColor: '#6d28d9' });
    for (let h = 0; h < 4; h++) {
      const fx = 96 + h * 176;
      // 每个 Head 卡片背后的 B=2 堆叠薄层
      braceS2.appendChild(svgEl('rect', {
        x: fx + 6, y: 82, width: 156, height: 194, rx: 9,
        fill: '#f1f5f9', stroke: '#cbd5e1', 'stroke-width': 1
      }));
      braceS2.appendChild(svgEl('rect', {
        x: fx, y: 88, width: 156, height: 194, rx: 9,
        fill: GROUP_SOFT[h], 'fill-opacity': 0.4, stroke: GROUP_COLORS[h], 'stroke-width': 1.6, 'stroke-dasharray': '5 3'
      }));
      braceS2.appendChild(svgEl('text', {
        x: fx + 78, y: 108, 'text-anchor': 'middle', 'font-size': 11.5, 'font-weight': 700, fill: GROUP_COLORS[h], class: 'svg-mono'
      }, `Head ${h}`));
      addBrace(braceS2, fx + 18, 290, fx + 138, 290, 'bottom', 'D=64', { color: GROUP_COLORS[h], textColor: GROUP_COLORS[h] });
    }
    addBrace(braceS2, 86, 120, 86, 270, 'left', 'T=4\n序列');
    svg.appendChild(braceS2);

    // 16 个平滑移动的数据块
    const cells = [];
    for (let t = 0; t < 4; t++) {
      for (let h = 0; h < 4; h++) {
        const g = svgEl('g', { class: 'svg-smooth' });
        g.appendChild(svgEl('rect', {
          x: 0, y: 0, width: 120, height: 34, rx: 4,
          fill: GROUP_COLORS[h], opacity: 0.92, stroke: '#ffffff', 'stroke-width': 1.4
        }));
        g.appendChild(svgEl('text', {
          x: 60, y: 21, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: '#fff', class: 'svg-mono'
        }, `t${t} · h${h}`));
        svg.appendChild(g);
        cells.push({ g, t, h });
      }
    }

    container.appendChild(svg);

    return {
      update(sub) {
        const titles = [
          '初始形态：投影后的连续矩阵 (T=4, C=256)',
          '动作：切分 .view(B, T, 4, 64)',
          '动作：换轴 .transpose(1, 2) → (B, 4, T, 64)'
        ];
        actionTxt.textContent = titles[sub];
        braceS0.style.opacity = sub === 0 ? '1' : '0';
        braceS1.style.opacity = sub === 1 ? '1' : '0';
        braceS2.style.opacity = sub === 2 ? '1' : '0';

        cells.forEach(({ g, t, h }) => {
          if (sub === 0) {
            g.style.transform = `translate(${194 + h * 120}px, ${96 + t * 40}px)`;
          } else if (sub === 1) {
            g.style.transform = `translate(${162 + h * 136}px, ${96 + t * 40}px)`;
          } else {
            g.style.transform = `translate(${114 + h * 176}px, ${120 + t * 38}px)`;
          }
        });
      }
    };
  }

  // ---------- STEP 6: QK-Norm + RoPE rotate_half 对半切分翻转 ----------
  function buildStep6(container) {
    const svg = createRootSvg(880, 365);

    // 左上：单头数据向量 [x1 | x2]，用堆叠厚度清晰表达 B, H, T 批维！
    const gTop = svgEl('g');
    // 背后堆叠层
    gTop.appendChild(svgEl('rect', { x: 120, y: 50, width: 324, height: 42, rx: 5, fill: '#f1f5f9', stroke: '#cbd5e1' }));
    gTop.appendChild(svgEl('rect', { x: 114, y: 56, width: 324, height: 42, rx: 5, fill: '#f8fafc', stroke: '#cbd5e1' }));
    addThicknessMark(gTop, 108, 62, 12, 12, '厚度: B=2, H=12, T=4');

    gTop.appendChild(svgEl('rect', { x: 108, y: 62, width: 160, height: 42, rx: 5, fill: '#dbeafe', stroke: '#2563eb', 'stroke-width': 1.6 }));
    gTop.appendChild(svgEl('text', { x: 188, y: 87, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#1d4ed8', class: 'svg-mono' }, 'x1  [0 : 32]'));
    gTop.appendChild(svgEl('rect', { x: 272, y: 62, width: 160, height: 42, rx: 5, fill: '#f3e8ff', stroke: '#9333ea', 'stroke-width': 1.6 }));
    gTop.appendChild(svgEl('text', { x: 352, y: 87, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#7e22ce', class: 'svg-mono' }, 'x2  [32 : 64]'));
    addBrace(gTop, 444, 50, 444, 92, 'right', 'D=64\n(32+32)', { textColor: '#0f172a' });
    svg.appendChild(gTop);

    // QK-Norm 稳定环（阶段 ①）
    const gNorm = svgEl('g', { class: 'svg-smooth' });
    gNorm.appendChild(svgEl('rect', { x: 100, y: 55, width: 340, height: 56, rx: 10, fill: 'none', stroke: '#0891b2', 'stroke-width': 2.4, 'stroke-dasharray': '6 3' }));
    gNorm.appendChild(svgEl('text', { x: 52, y: 87, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: '#0e7490', class: 'svg-mono' }, 'QK-Norm'));
    svg.appendChild(gNorm);

    // 动作箭头 1：切分翻转
    addActionArrow(svg, 270, 110, 270, 152, '对半切分并翻转', { color: '#7c3aed', marker: 'arrow-purple', dx: 64, dy: 4 });

    // 左中：rotate_half 交叉滑动行
    const halfX1 = svgEl('g', { class: 'svg-smooth' });
    halfX1.appendChild(svgEl('rect', { x: 0, y: 0, width: 160, height: 42, rx: 5, fill: '#2563eb' }));
    halfX1.appendChild(svgEl('text', { x: 80, y: 25, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#fff', class: 'svg-mono' }, '+x1  (32)'));

    const halfX2 = svgEl('g', { class: 'svg-smooth' });
    const rectX2 = svgEl('rect', { x: 0, y: 0, width: 160, height: 42, rx: 5, fill: '#9333ea', class: 'svg-smooth' });
    const txtX2 = svgEl('text', { x: 80, y: 25, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#fff', class: 'svg-mono' }, 'x2  (32)');
    halfX2.append(rectX2, txtX2);
    svg.append(halfX1, halfX2);

    // 动作箭头 2：按位置旋转融合
    addActionArrow(svg, 270, 206, 270, 250, '乘 cos/sin 旋转融合', { color: '#2563eb', marker: 'arrow-blue', dx: 76, dy: 4 });

    // 左下：旋转融合输出矩形 q_rot (D=64)
    const gOut = addDataRect(svg, 108, 256, 324, 46, {
      title: 'q_rot = q·cos(mθ) + rotate_half(q)·sin(mθ)',
      titleSize: 11, fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8',
      bottomBrace: 'D = 64 (维度保持不变)', cls: 'svg-smooth'
    });

    // 右侧：二维平面旋转圆（x=690，与左侧留足间距）
    const cx = 696, cy = 178, r = 84;
    svg.appendChild(svgEl('text', { x: cx, y: 48, 'text-anchor': 'middle', 'font-size': 12.5, 'font-weight': 700, fill: '#0f172a', class: 'svg-label' }, '二维子平面 (x1ᵢ, x2ᵢ) 旋转'));
    svg.appendChild(svgEl('circle', { cx, cy, r, fill: '#ffffff', stroke: '#cbd5e1', 'stroke-width': 1.6 }));
    svg.appendChild(svgEl('line', { x1: cx - r - 14, y1: cy, x2: cx + r + 14, y2: cy, stroke: '#cbd5e1', 'stroke-dasharray': '3 3' }));
    svg.appendChild(svgEl('line', { x1: cx, y1: cy - r - 14, x2: cx, y2: cy + r + 14, stroke: '#cbd5e1', 'stroke-dasharray': '3 3' }));
    svg.appendChild(svgEl('text', { x: cx + r + 18, y: cy + 4, 'font-size': 10.5, fill: '#64748b', class: 'svg-mono' }, 'x1ᵢ'));
    svg.appendChild(svgEl('text', { x: cx - 10, y: cy - r - 18, 'font-size': 10.5, fill: '#64748b', class: 'svg-mono' }, 'x2ᵢ'));

    const rotArrows = [];
    const mIds = ['arrow-blue', 'arrow-green', 'arrow-amber', 'arrow-purple'];
    for (let m = 0; m < 4; m++) {
      const ag = svgEl('g', { class: 'svg-smooth', style: `transform-origin: ${cx}px ${cy}px;` });
      ag.appendChild(svgEl('line', {
        x1: cx, y1: cy, x2: cx + r - 8, y2: cy,
        stroke: GROUP_COLORS[m], 'stroke-width': 2.4, 'marker-end': `url(#${mIds[m]})`
      }));
      ag.appendChild(svgEl('text', {
        x: cx + r + 5, y: cy - 4, 'font-size': 10.5, 'font-weight': 700, fill: GROUP_COLORS[m], class: 'svg-mono'
      }, `m=${m}`));
      svg.appendChild(ag);
      rotArrows.push(ag);
    }
    svg.appendChild(svgEl('text', { x: cx, y: 304, 'text-anchor': 'middle', 'font-size': 11, fill: '#64748b', class: 'svg-mono' }, '角度 = m·θ，点积仅取决于 m − n'));

    container.appendChild(svg);

    return {
      update(sub) {
        if (sub === 0) {
          gNorm.style.opacity = '1';
          halfX1.style.transform = 'translate(108px, 158px)';
          halfX2.style.transform = 'translate(272px, 158px)';
          halfX1.style.opacity = '0.3';
          halfX2.style.opacity = '0.3';
          rectX2.setAttribute('fill', '#9333ea');
          txtX2.textContent = 'x2  (32)';
          gOut.style.opacity = '0.25';
          rotArrows.forEach((ag, m) => { ag.style.transform = 'rotate(0deg)'; ag.style.opacity = m === 0 ? '1' : '0.18'; });
        } else if (sub === 1) {
          gNorm.style.opacity = '0.35';
          halfX2.style.transform = 'translate(108px, 158px)';
          halfX1.style.transform = 'translate(272px, 158px)';
          halfX1.style.opacity = '1';
          halfX2.style.opacity = '1';
          rectX2.setAttribute('fill', '#dc2626');
          txtX2.textContent = '−x2 (左移取负)';
          gOut.style.opacity = '0.4';
          rotArrows.forEach((ag, m) => { ag.style.transform = 'rotate(0deg)'; ag.style.opacity = m === 0 ? '1' : '0.2'; });
        } else {
          gNorm.style.opacity = '0.35';
          halfX2.style.transform = 'translate(108px, 158px)';
          halfX1.style.transform = 'translate(272px, 158px)';
          halfX1.style.opacity = '1';
          halfX2.style.opacity = '1';
          rectX2.setAttribute('fill', '#dc2626');
          txtX2.textContent = '−x2  (32)';
          gOut.style.opacity = '1';
          rotArrows.forEach((ag, m) => { ag.style.transform = `rotate(${-m * 28}deg)`; ag.style.opacity = '1'; });
        }
      }
    };
  }

  // ---------- STEP 7: KV Cache 沿时间轴拼接 + GQA repeat_kv ----------
  function buildStep7(container) {
    const svg = createRootSvg(880, 365);

    // 左：past_k (4 × 3) 背后加 B=2, D=64 堆叠层
    svg.appendChild(svgEl('rect', { x: 100, y: 74, width: 150, height: 176, rx: 5, fill: '#f1f5f9', stroke: '#cbd5e1' }));
    addThicknessMark(svg, 92, 82, 8, 8, '厚度: B=2, D=64');
    addBrace(svg, 84, 82, 84, 258, 'left', 'H_kv=4\n缓存头数', { textColor: '#047857' });
    addBrace(svg, 92, 268, 240, 268, 'bottom', 'T_past = 3');

    for (let h = 0; h < 4; h++) {
      for (let t = 0; t < 3; t++) {
        svg.appendChild(svgEl('rect', {
          x: 92 + t * 50, y: 82 + h * 45, width: 46, height: 36, rx: 4,
          fill: GROUP_SOFT[h], stroke: GROUP_COLORS[h], 'stroke-width': 1.4
        }));
        svg.appendChild(svgEl('text', {
          x: 115 + t * 50, y: 104 + h * 45, 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 600, fill: GROUP_COLORS[h], class: 'svg-mono'
        }, `t${t}`));
      }
    }

    // 滑动拼接的新 token 列 k_new (4 × 1) + 拼接动作标注
    const newKGroup = svgEl('g', { class: 'svg-smooth' });
    for (let h = 0; h < 4; h++) {
      newKGroup.appendChild(svgEl('rect', {
        x: 0, y: 82 + h * 45, width: 46, height: 36, rx: 4,
        fill: GROUP_COLORS[h], stroke: '#0f172a', 'stroke-width': 1.4
      }));
      newKGroup.appendChild(svgEl('text', {
        x: 23, y: 104 + h * 45, 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 700, fill: '#fff', class: 'svg-mono'
      }, 't3*'));
    }
    addBrace(newKGroup, 0, 268, 46, 268, 'bottom', '新 1 位', { color: '#0f172a', textColor: '#0f172a' });
    svg.appendChild(newKGroup);

    // 拼接动作指示（置于新列正上方更高位置，与左上厚度标注完全错开）
    svg.appendChild(svgEl('text', {
      x: 266, y: 42, 'text-anchor': 'middle', 'font-size': 10.5, 'font-weight': 700, fill: '#047857', class: 'svg-label'
    }, '← 沿时间轴拼接 (cat dim=2)'));

    // 中间动作箭头：repeat_kv
    addActionArrow(svg, 312, 170, 442, 170, '分组复制 ×3 (repeat_kv)', {
      color: '#2563eb', marker: 'arrow-blue', flow: true, dy: -12
    });

    // 右：展开为 12 个头的数据矩形
    const repStrips = [];
    for (let g = 0; g < 4; g++) {
      for (let r = 0; r < 3; r++) {
        const idx12 = g * 3 + r;
        const sg = svgEl('g', { class: 'svg-smooth' });
        sg.appendChild(svgEl('rect', {
          x: 0, y: 0, width: 178, height: 17, rx: 3.5,
          fill: r === 0 ? GROUP_COLORS[g] : GROUP_SOFT[g],
          stroke: GROUP_COLORS[g], 'stroke-width': 1.2
        }));
        sg.appendChild(svgEl('text', {
          x: 89, y: 12.2, 'text-anchor': 'middle', 'font-size': 9.8, 'font-weight': 700,
          fill: r === 0 ? '#fff' : GROUP_COLORS[g], class: 'svg-mono'
        }, `K_attn[${idx12}] ← KV${g}`));
        svg.appendChild(sg);
        repStrips.push({ sg, g, r, idx12 });
      }
    }

    const gRightBrace = svgEl('g', { class: 'svg-smooth' });
    addBrace(gRightBrace, 646, 52, 646, 298, 'right', 'H = 12 头\n对齐 Q 头数', { textColor: '#1d4ed8' });
    addBrace(gRightBrace, 458, 308, 636, 308, 'bottom', 'T_k = 4 (厚度: B=2, D=64)');
    svg.appendChild(gRightBrace);

    container.appendChild(svg);

    return {
      update(sub) {
        if (sub === 0) {
          newKGroup.style.transition = 'none';
          newKGroup.style.transform = 'translate(292px, 0px)';
          newKGroup.style.opacity = '0.45';
          requestAnimationFrame(() => {
            requestAnimationFrame(() => {
              newKGroup.style.transition = '';
              newKGroup.style.transform = 'translate(242px, 0px)';
              newKGroup.style.opacity = '1';
            });
          });
          repStrips.forEach(({ sg, g, r }) => {
            sg.style.transform = `translate(458px, ${90 + g * 45}px)`;
            sg.style.opacity = r === 0 ? '0.85' : '0';
          });
          gRightBrace.style.opacity = '0.18';
        } else if (sub === 1) {
          newKGroup.style.transition = '';
          newKGroup.style.transform = 'translate(242px, 0px)';
          newKGroup.style.opacity = '1';
          repStrips.forEach(({ sg, g, r }) => {
            sg.style.transform = `translate(458px, ${48 + g * 68 + r * 19}px)`;
            sg.style.opacity = '1';
          });
          gRightBrace.style.opacity = '0.45';
        } else {
          newKGroup.style.transition = '';
          newKGroup.style.transform = 'translate(242px, 0px)';
          newKGroup.style.opacity = '1';
          repStrips.forEach(({ sg, idx12 }) => {
            sg.style.transform = `translate(458px, ${52 + idx12 * 21}px)`;
            sg.style.opacity = '1';
          });
          gRightBrace.style.opacity = '1';
        }
      }
    };
  }

  // ---------- STEP 8: 因果注意力 + 反向拼接 + o_proj 水平微束腰梯形 + 残差 ----------
  function buildStep8(container) {
    const svg = createRootSvg(880, 365);

    // 左：因果注意力矩阵 (T=4 × T_k=4)，背后带 B, H 堆叠厚度
    const gAttn = svgEl('g', { class: 'svg-smooth' });
    gAttn.appendChild(svgEl('rect', { x: 84, y: 74, width: 152, height: 152, rx: 5, fill: '#f1f5f9', stroke: '#cbd5e1' }));
    addThicknessMark(gAttn, 74, 84, 10, 10, '厚度: B=2, H=12');
    addBrace(gAttn, 66, 84, 66, 236, 'left', 'T=4\nQuery');
    addBrace(gAttn, 74, 246, 226, 246, 'bottom', 'T_k = 4 (Key)');
    const wVals = [
      ['1.0', '−∞', '−∞', '−∞'],
      ['.42', '.58', '−∞', '−∞'],
      ['.18', '.31', '.51', '−∞'],
      ['.12', '.25', '.28', '.35']
    ];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const masked = c > r;
        gAttn.appendChild(svgEl('rect', {
          x: 74 + c * 38, y: 84 + r * 38, width: 35, height: 35, rx: 4,
          fill: masked ? '#fef2f2' : '#dbeafe', stroke: masked ? '#fca5a5' : '#3b82f6', 'stroke-width': 1.2
        }));
        gAttn.appendChild(svgEl('text', {
          x: 91.5 + c * 38, y: 105 + r * 38, 'text-anchor': 'middle', 'font-size': 10, 'font-weight': 700,
          fill: masked ? '#dc2626' : '#1d4ed8', class: 'svg-mono'
        }, wVals[r][c]));
      }
    }
    svg.appendChild(gAttn);

    // 动作箭头 1：加权聚合 @ V
    const gAtV = addActionArrow(svg, 238, 160, 304, 160, '聚合 @V', {
      color: '#d97706', marker: 'arrow-amber', cls: 'svg-smooth'
    });

    // 中：16 块分头输出 y → 阶段 ③ 无缝拼回连续矩形 (T=4, C=768)
    const mergeBrace = svgEl('g', { class: 'svg-smooth' });
    mergeBrace.appendChild(svgEl('text', {
      x: 428, y: 66, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: '#1d4ed8', class: 'svg-label'
    }, '动作：反向拼接 (transpose + view)'));
    addBrace(mergeBrace, 316, 224, 548, 224, 'bottom', '拼接后 C = 768 (12×64)', { textColor: '#1d4ed8' });
    svg.appendChild(mergeBrace);

    const outCells = [];
    for (let h = 0; h < 4; h++) {
      for (let t = 0; t < 4; t++) {
        const g = svgEl('g', { class: 'svg-smooth' });
        g.appendChild(svgEl('rect', {
          x: 0, y: 0, width: 58, height: 29, rx: 4,
          fill: GROUP_COLORS[h], opacity: 0.9, stroke: '#fff', 'stroke-width': 1.2
        }));
        g.appendChild(svgEl('text', {
          x: 29, y: 18, 'text-anchor': 'middle', 'font-size': 9.5, 'font-weight': 700, fill: '#fff', class: 'svg-mono'
        }, `t${t}·h${h}`));
        svg.appendChild(g);
        outCells.push({ g, h, t });
      }
    }

    // 右：送入 o_proj 水平微束腰梯形 (768 → 768) → 残差相加 → 输出堆叠块
    const gTail = svgEl('g', { class: 'svg-smooth' });
    addActionArrow(gTail, 556, 148, 610, 148, '送入', { color: '#2563eb', marker: 'arrow-blue' });
    addMappingTrap(gTail, 614, 148, 88, 86, 86, {
      title: 'o_proj', inDim: '768', outDim: '768',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8', dimColor: '#1d4ed8'
    });
    addActionArrow(gTail, 706, 148, 766, 148, '残差相加', { color: '#059669', marker: 'arrow-green' });
    addDataRect(gTail, 770, 105, 48, 86, {
      title: 'x+y', titleSize: 11, stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857',
      rightBrace: '768'
    });
    svg.appendChild(gTail);

    container.appendChild(svg);

    return {
      update(sub) {
        if (sub === 0) {
          gAttn.style.opacity = '1';
          gAtV.style.opacity = '0.25';
          mergeBrace.style.opacity = '0';
          gTail.style.opacity = '0.15';
          outCells.forEach(({ g, h, t }) => {
            g.style.transform = `translate(${316 + h * 68}px, ${84 + t * 33}px)`;
            g.style.opacity = '0.18';
          });
        } else if (sub === 1) {
          gAttn.style.opacity = '0.85';
          gAtV.style.opacity = '1';
          mergeBrace.style.opacity = '0';
          gTail.style.opacity = '0.22';
          outCells.forEach(({ g, h, t }) => {
            g.style.transform = `translate(${316 + h * 68}px, ${84 + t * 33}px)`;
            g.style.opacity = '1';
          });
        } else {
          gAttn.style.opacity = '0.25';
          gAtV.style.opacity = '0.25';
          mergeBrace.style.opacity = '1';
          gTail.style.opacity = '1';
          outCells.forEach(({ g, h, t }) => {
            g.style.transform = `translate(${316 + h * 58}px, ${84 + t * 32}px)`;
            g.style.opacity = '1';
          });
        }
      }
    };
  }

  // ---------- STEP 9: SwiGLU (双扩张梯形 → 门控合并堆叠块 → 压缩梯形 → 残差相加) ----------
  function buildStep9(container) {
    const svg = createRootSvg(880, 370);

    // 顶部残差流（从输入右侧连线引出，汇入末端残差相加处，彻底避开两端厚度标注）
    const gResid = addCurvedActionArrow(
      svg,
      'M 148 192 L 148 32 L 716 32 L 716 184',
      432, 24, '残差直通 (原 x)',
      { color: '#475569', marker: 'arrow-slate', dash: '6 4', cls: 'svg-smooth' }
    );

    // 左：输入堆叠块 x_norm (高=768, 厚度=B=2, T=4)
    addDataRect(svg, 72, 154, 48, 76, {
      title: 'x_norm', titleSize: 10.5, stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#ecfeff', stroke: '#0891b2', titleColor: '#0e7490',
      leftBrace: '768\n特征维'
    });

    // 分叉进入两条扩张映射
    addCurvedActionArrow(svg, 'M 136 178 C 168 178, 172 112, 206 112', 170, 128, '分叉', { color: '#7c3aed', marker: 'arrow-purple' });
    addCurvedActionArrow(svg, 'M 136 206 C 168 206, 172 272, 206 272', 170, 260, '分叉', { color: '#2563eb', marker: 'arrow-blue' });

    // 中左：两个扩张梯形 (768 → 2048)
    addMappingTrap(svg, 210, 112, 102, 44, 88, {
      title: 'w_gate', inDim: '768', outDim: '2048',
      fill: '#f5f3ff', stroke: '#7c3aed', titleColor: '#5b21b6'
    });
    addMappingTrap(svg, 210, 272, 102, 44, 88, {
      title: 'w_up', inDim: '768', outDim: '2048',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8', dimColor: '#1d4ed8'
    });

    addActionArrow(svg, 316, 112, 370, 112, 'SiLU 激活', { color: '#7c3aed', marker: 'arrow-purple' });
    addActionArrow(svg, 316, 272, 370, 272, '扩张', { color: '#2563eb', marker: 'arrow-blue' });

    // 中间：两块 2048 高的数据堆叠块
    const gGateData = addDataRect(svg, 374, 68, 56, 88, {
      title: 'Gate', titleSize: 11, stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B, T',
      fill: '#f5f3ff', stroke: '#7c3aed', titleColor: '#6d28d9',
      bottomBrace: '2048', cls: 'svg-smooth'
    });
    const gUpData = addDataRect(svg, 374, 228, 56, 88, {
      title: 'Up', titleSize: 11, stackLayers: 3, stackStep: 4,
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8',
      bottomBrace: '2048', cls: 'svg-smooth'
    });

    // 门控相乘汇合点 ⊙（放在两块矩形右侧居中，完全不与 2048 标注碰撞）
    const gMul = svgEl('g', { class: 'svg-smooth' });
    gMul.appendChild(svgEl('path', { d: 'M 446 112 C 474 112, 480 162, 492 176', fill: 'none', stroke: '#d97706', 'stroke-width': 1.8, 'marker-end': 'url(#arrow-amber)' }));
    gMul.appendChild(svgEl('path', { d: 'M 446 272 C 474 272, 480 222, 492 208', fill: 'none', stroke: '#d97706', 'stroke-width': 1.8, 'marker-end': 'url(#arrow-amber)' }));
    gMul.appendChild(svgEl('circle', { cx: 498, cy: 192, r: 16, fill: '#fef3c7', stroke: '#d97706', 'stroke-width': 2 }));
    gMul.appendChild(svgEl('text', { x: 498, y: 198, 'text-anchor': 'middle', 'font-size': 17, 'font-weight': 700, fill: '#b45309' }, '⊙'));
    gMul.appendChild(svgEl('text', { x: 498, y: 168, 'text-anchor': 'middle', 'font-size': 10, 'font-weight': 700, fill: '#b45309', class: 'svg-label' }, '门控相乘'));
    svg.appendChild(gMul);

    // 中右：送入压缩梯形 w_down (2048 → 768) → 残差相加 → 输出堆叠块
    const gDown = svgEl('g', { class: 'svg-smooth' });
    addActionArrow(gDown, 518, 192, 566, 192, '送入', { color: '#7c3aed', marker: 'arrow-purple' });
    addMappingTrap(gDown, 570, 192, 102, 114, 66, {
      title: 'w_down', inDim: '2048', outDim: '768',
      fill: '#f5f3ff', stroke: '#7c3aed', titleColor: '#5b21b6'
    });
    addActionArrow(gDown, 676, 192, 748, 192, '残差相加', { color: '#059669', marker: 'arrow-green', dy: 18 });
    addDataRect(gDown, 752, 159, 48, 66, {
      title: 'x+ffn', titleSize: 10.5, stackLayers: 3, stackStep: 4,
      thicknessLabel: 'B=2, T=4',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857',
      rightBrace: '768'
    });
    svg.appendChild(gDown);

    container.appendChild(svg);

    return {
      update(sub) {
        if (sub === 0) {
          gGateData.style.transform = 'translateX(0px)';
          gUpData.style.transform = 'translateX(0px)';
          gMul.style.opacity = '0.22';
          gDown.style.opacity = '0.22';
          gResid.style.opacity = '0.4';
        } else if (sub === 1) {
          gGateData.style.transform = 'translateX(10px)';
          gUpData.style.transform = 'translateX(10px)';
          gMul.style.opacity = '1';
          gDown.style.opacity = '0.35';
          gResid.style.opacity = '0.5';
        } else {
          gGateData.style.transform = 'translateX(6px)';
          gUpData.style.transform = 'translateX(6px)';
          gMul.style.opacity = '0.9';
          gDown.style.opacity = '1';
          gResid.style.opacity = '1';
        }
      }
    };
  }

  // ---------- STEP 10: 输出头、厚度切片 (T=4 → T=1) 与自回归拼接闭环 ----------
  function buildStep10(container) {
    const svg = createRootSvg(880, 365);

    // 左：norm_f 输出堆叠块 x (高=768, 4 层可见切片体现厚度 T=4!)
    const gIn = addDataRect(svg, 86, 126, 54, 108, {
      title: 'x', sub: 'norm_f', stackLayers: 3, stackStep: 6,
      thicknessLabel: '厚度: B=2, T=4',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8',
      leftBrace: 'C=768\n特征维'
    });

    // 上分支：训练模式 (全厚度 T=4 进入 → lm_head → logits → 算 Loss)
    const gTrain = svgEl('g', { class: 'svg-smooth' });
    addCurvedActionArrow(gTrain, 'M 162 152 C 206 152, 210 98, 266 98', 214, 106, '全序列进入', { color: '#7c3aed', marker: 'arrow-purple' });
    addMappingTrap(gTrain, 272, 98, 112, 62, 112, {
      title: 'lm_head', sub: '词表投影', inDim: '768', outDim: '50304',
      fill: '#f5f3ff', stroke: '#7c3aed', titleColor: '#5b21b6'
    });
    addActionArrow(gTrain, 390, 98, 466, 98, '映射', { color: '#7c3aed', marker: 'arrow-purple' });
    addDataRect(gTrain, 472, 42, 54, 112, {
      title: 'logits', titleSize: 10.5, stackLayers: 3, stackStep: 5,
      thicknessLabel: 'B=2, T=4',
      fill: '#f5f3ff', stroke: '#7c3aed', titleColor: '#5b21b6',
      rightBrace: 'V=50304'
    });
    addActionArrow(gTrain, 624, 98, 704, 98, '展平算 Loss', { color: '#7c3aed', marker: 'arrow-purple' });
    addDataRect(gTrain, 710, 72, 106, 52, {
      title: 'Loss', sub: '标量交叉熵', fill: '#ede9fe', stroke: '#6d28d9', titleColor: '#5b21b6'
    });
    svg.appendChild(gTrain);

    // 下分支：推理模式 (切片厚度 T=4 → T=1，单薄一片进入 lm_head → 采样 → 拼接闭环)
    const gInfer = svgEl('g', { class: 'svg-smooth' });
    addCurvedActionArrow(gInfer, 'M 146 212 C 194 238, 214 246, 266 246', 206, 256, '切片取末位 (T=1)', { color: '#2563eb', marker: 'arrow-blue' });
    addMappingTrap(gInfer, 272, 246, 112, 50, 92, {
      title: 'lm_head', sub: '省 75% 计算', inDim: '768', outDim: '50304',
      fill: '#eff6ff', stroke: '#2563eb', titleColor: '#1d4ed8', dimColor: '#1d4ed8'
    });
    addActionArrow(gInfer, 390, 246, 466, 246, '映射', { color: '#059669', marker: 'arrow-green' });
    // 推理输出：单层薄片 (stackLayers: 1 仅表 B=2，T=1 明显更薄！)
    addDataRect(gInfer, 472, 200, 54, 92, {
      title: 'logits', titleSize: 10.5, stackLayers: 1, stackStep: 5,
      thicknessLabel: 'B=2, T=1',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857',
      rightBrace: 'V=50304'
    });

    const gSample = svgEl('g', { class: 'svg-smooth' });
    addActionArrow(gSample, 624, 246, 704, 246, 'Top-K/P 采样', { color: '#059669', marker: 'arrow-green' });
    addDataRect(gSample, 710, 222, 102, 48, {
      title: 'idx_next', titleSize: 11, sub: '新 Token', stackLayers: 1, stackStep: 4,
      thicknessLabel: 'B=2, T=1',
      fill: '#ecfdf5', stroke: '#059669', titleColor: '#047857'
    });
    // 底部自回归拼接闭环
    addCurvedActionArrow(
      gSample,
      'M 761 274 L 761 334 L 113 334 L 113 242',
      436, 326, '拼接回输入：torch.cat((idx, idx_next), dim=1) → T=5',
      { color: '#059669', marker: 'arrow-green', flow: true }
    );

    gInfer.appendChild(gSample);
    svg.appendChild(gInfer);

    container.appendChild(svg);

    return {
      update(sub) {
        // 推理切片时，让输入堆叠块背后的 3 层变淡，直观表达“厚度从 T=4 切为仅保留末位 T=1”！
        const backLayers = gIn._backLayers || [];
        if (sub === 0) {
          backLayers.forEach(r => { r.style.opacity = '1'; });
          gTrain.style.opacity = '1';
          gInfer.style.opacity = '0.16';
        } else if (sub === 1) {
          backLayers.forEach(r => { r.style.opacity = '0.16'; });
          gTrain.style.opacity = '0.14';
          gInfer.style.opacity = '1';
          gSample.style.opacity = '0.26';
        } else {
          backLayers.forEach(r => { r.style.opacity = '0.2'; });
          gTrain.style.opacity = '0.12';
          gInfer.style.opacity = '1';
          gSample.style.opacity = '1';
        }
      }
    };
  }

  const SCENE_BUILDERS = [
    buildStep1, buildStep2, buildStep3, buildStep4, buildStep5,
    buildStep6, buildStep7, buildStep8, buildStep9, buildStep10
  ];

  // ==========================================================================
  // 交互控制与状态同步
  // ==========================================================================
  function stopAutoPlay() {
    if (autoPlayTimer) { clearInterval(autoPlayTimer); autoPlayTimer = null; }
    if (replayTimer)   { clearTimeout(replayTimer);    replayTimer = null; }
    btnAutoPlay.classList.remove('active');
    btnAutoPlay.textContent = '▶ 自动';
  }

  function startAutoPlay() {
    stopAutoPlay();
    btnAutoPlay.classList.add('active');
    btnAutoPlay.textContent = '❚❚ 暂停';
    autoPlayTimer = setInterval(() => {
      const step = window.LLM_STEPS[currentStep];
      if (currentSub + 1 < step.substeps.length) {
        setSubstep(currentSub + 1);
      } else if (currentStep + 1 < window.LLM_STEPS.length) {
        goToStep(currentStep + 1, true);
      } else {
        stopAutoPlay();
      }
    }, 2400);
  }

  function renderStepNav() {
    elStepNav.innerHTML = '';
    window.LLM_STEPS.forEach((st, idx) => {
      const btn = document.createElement('button');
      btn.className = 'step-tab' + (idx === currentStep ? ' active' : '');
      btn.innerHTML = `
        <span class="num">${idx + 1}</span>
        <span>${st.shortTitle}</span>
        <span class="lvl-dot lvl-${st.level}" title="${st.levelLabel}"></span>
      `;
      btn.onclick = () => { stopAutoPlay(); goToStep(idx); };
      elStepNav.appendChild(btn);
    });
  }

  function renderCode(step, activeLines) {
    elCodeTitle.textContent = step.codeTitle;
    elCodeRange.textContent = step.lineRange;
    elAbsPill.textContent = step.levelLabel;
    elAbsPill.className = `abstraction-pill ${step.level}`;

    const activeSet = new Set(activeLines || []);
    elCodeContainer.innerHTML = step.codeLines
      .map(item => {
        const cls = activeSet.size === 0
          ? 'code-line'
          : (activeSet.has(item.ln) ? 'code-line sub-active' : 'code-line dimmed');
        return `<div class="${cls}"><span class="code-ln">${item.ln}</span><span class="code-text">${highlightPython(item.text)}</span></div>`;
      })
      .join('');

    elCodeCallout.innerHTML = step.codeCallout;
  }

  function renderSubstepTabs(step) {
    elSubTabs.innerHTML = '';
    step.substeps.forEach((sub, idx) => {
      const btn = document.createElement('button');
      btn.className = 'substep-btn' + (idx === currentSub ? ' active' : '');
      btn.textContent = sub.label;
      btn.onclick = () => { stopAutoPlay(); setSubstep(idx); };
      elSubTabs.appendChild(btn);
    });
  }

  function typesetMath() {
    if (window.MathJax && typeof window.MathJax.typesetPromise === 'function') {
      window.MathJax.typesetClear && window.MathJax.typesetClear([elMathContent, elCodeCallout, elExplainContent]);
      window.MathJax.typesetPromise([elMathContent, elCodeCallout, elExplainContent]).catch(() => {});
    }
  }

  function setSubstep(subIdx) {
    const step = window.LLM_STEPS[currentStep];
    currentSub = Math.max(0, Math.min(subIdx, step.substeps.length - 1));
    const sub = step.substeps[currentSub];

    Array.from(elSubTabs.children).forEach((btn, i) => {
      btn.classList.toggle('active', i === currentSub);
    });

    renderCode(step, sub.activeLines);
    elSubCaption.innerHTML = sub.caption;

    if (sceneHandle && typeof sceneHandle.update === 'function') {
      sceneHandle.update(currentSub);
    }

    if (window.MathJax && typeof window.MathJax.typesetPromise === 'function') {
      window.MathJax.typesetPromise([elCodeCallout]).catch(() => {});
    }
  }

  function goToStep(stepIdx, keepAuto = false) {
    if (!keepAuto) stopAutoPlay();
    currentStep = Math.max(0, Math.min(stepIdx, window.LLM_STEPS.length - 1));
    currentSub = 0;
    const step = window.LLM_STEPS[currentStep];

    renderStepNav();
    const activeTab = elStepNav.children[currentStep];
    if (activeTab && activeTab.scrollIntoView) {
      activeTab.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    }

    elStepIndexTag.textContent = `${String(currentStep + 1).padStart(2, '0')} / ${window.LLM_STEPS.length}`;
    elStepTitle.textContent = step.title;
    btnPrev.disabled = currentStep === 0;
    btnNext.disabled = currentStep === window.LLM_STEPS.length - 1;

    renderSubstepTabs(step);
    elMathContent.innerHTML = step.latex;
    elExplainContent.innerHTML = step.explain;

    elStageCanvas.innerHTML = '';
    sceneHandle = SCENE_BUILDERS[currentStep](elStageCanvas);

    setSubstep(0);
    typesetMath();
  }

  function replayCurrentStep() {
    stopAutoPlay();
    const step = window.LLM_STEPS[currentStep];
    if (step.substeps.length <= 1) { setSubstep(0); return; }
    setSubstep(0);
    let idx = 1;
    const tick = () => {
      if (idx < step.substeps.length) {
        setSubstep(idx);
        idx++;
        replayTimer = setTimeout(tick, 1300);
      } else {
        replayTimer = null;
      }
    };
    replayTimer = setTimeout(tick, 900);
  }

  btnPrev.onclick = () => goToStep(currentStep - 1);
  btnNext.onclick = () => goToStep(currentStep + 1);
  btnReplay.onclick = () => replayCurrentStep();
  btnAutoPlay.onclick = () => {
    if (autoPlayTimer) stopAutoPlay();
    else startAutoPlay();
  };

  window.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); goToStep(currentStep + 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); goToStep(currentStep - 1); }
    else if (e.key === ' ') {
      e.preventDefault();
      stopAutoPlay();
      const step = window.LLM_STEPS[currentStep];
      setSubstep((currentSub + 1) % step.substeps.length);
    }
    else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); replayCurrentStep(); }
    else if (e.key >= '1' && e.key <= '9') { goToStep(parseInt(e.key, 10) - 1); }
    else if (e.key === '0') { goToStep(9); }
  });

  const mjScript = document.getElementById('MathJax-script');
  if (mjScript) {
    mjScript.addEventListener('load', () => {
      if (window.MathJax && window.MathJax.startup && window.MathJax.startup.promise) {
        window.MathJax.startup.promise.then(typesetMath);
      } else {
        typesetMath();
      }
    });
  }

  goToStep(0);
})();
