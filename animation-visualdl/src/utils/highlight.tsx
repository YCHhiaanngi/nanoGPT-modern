import React from 'react';

/**
 * 单遍正则 Python 语法高亮（React 节点输出，避免链式正则破坏 HTML 标签）
 */
const PY_TOKEN_REGEX =
  /(#.*$)|('(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")|\b(def|if|else|elif|for|in|return|not|is|None|True|False|self|and|or|import|from|class)\b|\b(torch|nn|F|enumerate|int|range|len)\b|\b(\d+(?:\.\d+)?)\b/gm;

export function highlightPythonLine(line: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  let lastIndex = 0;
  let key = 0;

  PY_TOKEN_REGEX.lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = PY_TOKEN_REGEX.exec(line)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(line.slice(lastIndex, match.index));
    }

    const [full, comment, str, kw, builtin, num] = match;
    let cls = '';
    if (comment) cls = 'tok-comment';
    else if (str) cls = 'tok-str';
    else if (kw) cls = 'tok-kw';
    else if (builtin) cls = 'tok-builtin';
    else if (num) cls = 'tok-num';

    nodes.push(
      <span key={key++} className={cls}>
        {full}
      </span>,
    );
    lastIndex = match.index + full.length;
  }

  if (lastIndex < line.length) {
    nodes.push(line.slice(lastIndex));
  }

  return nodes.length > 0 ? nodes : ['\u00A0'];
}
