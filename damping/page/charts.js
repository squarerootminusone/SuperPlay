// Small SVG charts: lines with markers and error bars, dots, hover readout. Colours by role from the page's tokens.
const NS = 'http://www.w3.org/2000/svg';
const el = (t, a = {}, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const fmt = v => v === 0 ? '0' : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? (+v.toFixed(1)).toString() : (+v.toPrecision(3)).toString();
function chart(host, o) {
  // o: {w,h,x:{min,max,log,ticks,label,fmt},y:{...},series:[{name,color,dash,pts:[[x,y,sd]],marks,label}],refs:[{y|x,label}],title}
  host.innerHTML = '';
  const W = o.w || 340, H = o.h || 240, m = Object.assign({ l: 46, r: o.right ?? 14, t: o.title ? 28 : 12, b: 44 }, o.m || {});
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || o.title || '' }, host);
  const fx = v => o.x.log ? Math.log(v) : v, fy = v => o.y.log ? Math.log(v) : v;
  const X = v => m.l + (fx(v) - fx(o.x.min)) / (fx(o.x.max) - fx(o.x.min)) * (W - m.l - m.r);
  const Y = v => H - m.b - (fy(v) - fy(o.y.min)) / (fy(o.y.max) - fy(o.y.min)) * (H - m.t - m.b);
  if (o.title) { const t = el('text', { x: m.l, y: 15, class: 'ct' }, svg); t.textContent = o.title; }
  for (const v of o.y.ticks) { el('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'grid' }, svg); const t = el('text', { x: m.l - 7, y: Y(v) + 4, class: 'tick', 'text-anchor': 'end' }, svg); t.textContent = (o.y.fmt || fmt)(v); }
  for (const v of o.x.ticks) { const t = el('text', { x: X(v), y: H - m.b + 17, class: 'tick', 'text-anchor': 'middle' }, svg); t.textContent = (o.x.fmt || fmt)(v); el('line', { x1: X(v), x2: X(v), y1: H - m.b, y2: H - m.b + 4, class: 'axis' }, svg); }
  el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'axis' }, svg);
  let t = el('text', { x: (m.l + W - m.r) / 2, y: H - 6, class: 'lab', 'text-anchor': 'middle' }, svg); t.textContent = o.x.label;
  t = el('text', { x: 12, y: (m.t + H - m.b) / 2, class: 'lab', 'text-anchor': 'middle', transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, svg); t.textContent = o.y.label;
  const clip = 'c' + Math.random().toString(36).slice(2); const cp = el('clipPath', { id: clip }, el('defs', {}, svg)); el('rect', { x: m.l - 6, y: m.t - 6, width: W - m.l - m.r + 12, height: H - m.t - m.b + 8 }, cp);
  for (const r of o.refs || []) {
    if (r.y !== undefined) { el('line', { x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), class: 'ref' }, svg); t = el('text', { x: r.left ? m.l + 4 : W - m.r - 2, y: Y(r.y) - 5, class: 'note', 'text-anchor': r.left ? 'start' : 'end' }, svg); t.textContent = r.label || ''; }
    else { el('line', { x1: X(r.x), x2: X(r.x), y1: m.t, y2: H - m.b, class: 'ref' }, svg); t = el('text', { x: X(r.x) + (r.end ? -4 : 4), y: m.t + 11 + (r.dy || 0), class: 'note', 'text-anchor': r.end ? 'end' : 'start' }, svg); t.textContent = r.label || ''; }
  }
  const g = el('g', { 'clip-path': `url(#${clip})` }, svg), tip = host.ownerDocument.getElementById('tip');
  for (const s of o.series) {
    const P = s.pts.filter(p => isFinite(p[1]));
    if (!s.dots) el('path', { d: P.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join(''), fill: 'none', stroke: s.color, 'stroke-width': s.width || 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', ...(s.dash ? { 'stroke-dasharray': s.dash } : {}), ...(s.faint ? { opacity: .35 } : {}) }, g);
    if (s.marks || s.dots) for (const p of P) {
      if (p[2]) el('line', { x1: X(p[0]), x2: X(p[0]), y1: Y(Math.max(o.y.min, p[1] - p[2])), y2: Y(p[1] + p[2]), stroke: s.color, 'stroke-width': 1.5, opacity: .6 }, g);
      const c = el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: '#f8f8f8', 'stroke-width': 1.5 }, g);
      const hit = el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 11, fill: 'transparent' }, g);
      hit.addEventListener('pointerenter', e => { tip.textContent = `${s.name}: ${fmt(p[1])}${p[2] !== undefined ? ' ± ' + fmt(p[2]) : ''}${p[3] ? ' · ' + p[3] : ` at ${fmt(p[0])}`}`; tip.style.opacity = 1; c.setAttribute('r', 6); });
      hit.addEventListener('pointermove', e => { tip.style.left = Math.min(e.clientX + 12, innerWidth - 240) + 'px'; tip.style.top = (e.clientY - 30) + 'px'; });
      hit.addEventListener('pointerleave', () => { tip.style.opacity = 0; c.setAttribute('r', 4); });
    }
    if (s.label) { const p = P[s.at ?? P.length - 1]; t = el('text', { x: X(p[0]) + (s.dx ?? 8), y: Y(p[1]) + (s.dy ?? 4), class: 'sl', 'text-anchor': s.anchor || 'start' }, svg); t.textContent = s.label; }
  }
  return { svg, X, Y };
}
function bars(host, o) {
  // o: {rows:[{name, vals:[..seeds], mean, color, note}], max, label, w, ref, left}
  host.innerHTML = '';
  const W = o.w || 700, rh = o.rh || 30, left = o.left || 250, H = rh * o.rows.length + 44, R = 56;
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || o.label }, host), X = v => left + (v - 0) / o.max * (W - left - R);
  for (const v of o.ticks) { el('line', { x1: X(v), x2: X(v), y1: 4, y2: H - 38, class: 'grid' }, svg); const t = el('text', { x: X(v), y: H - 22, class: 'tick', 'text-anchor': 'middle' }, svg); t.textContent = fmt(v); }
  let t = el('text', { x: (left + W - R) / 2, y: H - 4, class: 'lab', 'text-anchor': 'middle' }, svg); t.textContent = o.label;
  const tip = document.getElementById('tip');
  o.rows.forEach((r, i) => {
    const y = 6 + i * rh, h = Math.min(18, rh - 8);
    t = el('text', { x: left - 10, y: y + h / 2 + 4, class: 'rowl', 'text-anchor': 'end' }, svg); t.textContent = r.name;
    const x1 = X(r.mean); el('path', { d: `M${left} ${y}H${Math.max(left, x1 - 4)}q4 0 4 4v${h - 8}q0 4 -4 4H${left}Z`, fill: r.color || 'var(--mute)' }, svg);
    for (const v of r.vals || []) el('circle', { cx: X(v), cy: y + h / 2, r: 4, fill: '#333', stroke: '#f8f8f8', 'stroke-width': 1.5 }, svg);
    t = el('text', { x: Math.max(x1, ...(r.vals || [0]).map(X)) + 9, y: y + h / 2 + 4, class: 'sl' }, svg); t.textContent = r.text || fmt(r.mean);
    const hit = el('rect', { x: 0, y, width: W, height: rh - 2, fill: 'transparent' }, svg);
    hit.addEventListener('pointermove', e => { tip.textContent = `${r.name}: ${fmt(r.mean)}${r.vals ? ' (' + r.vals.map(fmt).join(', ') + ')' : ''}${r.note ? ' · ' + r.note : ''}`; tip.style.opacity = 1; tip.style.left = Math.min(e.clientX + 12, innerWidth - 260) + 'px'; tip.style.top = (e.clientY - 34) + 'px'; });
    hit.addEventListener('pointerleave', () => { tip.style.opacity = 0; });
  });
  if (o.ref) { el('line', { x1: X(o.ref), x2: X(o.ref), y1: 2, y2: H - 38, class: 'ref' }, svg); }
}
