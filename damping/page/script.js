const $ = id => document.getElementById(id), HOUR = 0;
const C = { ppo: 'var(--ppo)', bptt: 'var(--bptt)', bc: 'var(--bc)', mbrl: 'var(--mb)' }, NAME = { ppo: 'PPO', bptt: 'Backpropagation', bc: 'Imitation', mbrl: 'Learned model' };
const mean = a => a.reduce((x, y) => x + y, 0) / a.length, sd = a => Math.sqrt(mean(a.map(x => (x - mean(a)) ** 2)));
const leg = (id, items) => { $(id).innerHTML = items.map(([n, c]) => `<span style="--c:${c}">${n}</span>`).join(''); };
const pick = (sweep, method, f = {}, opts = '') => D.toy.filter(r => r.s === sweep && r.m === method && r.o === opts && Object.keys(f).every(k => Math.abs(r[k] - f[k]) < 1e-6 * Math.max(1, Math.abs(f[k]))));
const pts = (rows, x, key = 'g') => rows.map(r => [r[x], r[key][0], r[key][1]]).sort((a, b) => a[0] - b[0]);
// ---- Figure 1: a joint on a servo
function servo(z, w, u, T, n, ff, z0) { // u(t) -> [target, speed]; returns [t, x]
  const h = T / n, out = []; let x = 0, v = 0;
  for (let i = 0; i <= n; i++) { const [g, gd] = u(i * h); out.push([i * h, x]); for (let j = 0; j < 8; j++) { v += h / 8 * (w * w * (g - x) + 2 * z * w * ((ff ? gd : 0) - v)); x += h / 8 * v; } }
  return out;
}
function fig1() {
  const z = Math.exp(+$('z').value), w = +$('wn').value, ff = $('ff').checked, lag = ff ? 0 : 2 * z / w;
  $('zo').textContent = z.toFixed(2); $('wo').textContent = w.toFixed(1) + ' rad/s';
  const st = servo(z, w, t => [t > 0.1 ? 1 : 0, 0], 2, 500, ff), rp = servo(z, w, t => [Math.min(t, 1.2) * 1.0, t < 1.2 ? 1 : 0], 2, 500, ff);
  chart($('f1a'), { title: 'Target jumps', w: 320, h: 235, x: { min: 0, max: 2, ticks: [0, .5, 1, 1.5, 2], label: 'time (s)' }, y: { min: 0, max: 1.8, ticks: [0, .5, 1, 1.5], label: 'joint angle' }, series: [{ name: 'target', color: '#888', dash: '6 4', width: 1.5, pts: [[0, 0], [.1, 0], [.1, 1], [2, 1]] }, { name: 'joint', color: 'var(--hi)', pts: st }] });
  chart($('f1b'), { title: 'Target moves steadily, then stops', w: 320, h: 235, x: { min: 0, max: 2, ticks: [0, .5, 1, 1.5, 2], label: 'time (s)' }, y: { min: 0, max: 1.6, ticks: [0, .5, 1, 1.5], label: 'joint angle' }, series: [{ name: 'target', color: '#888', dash: '6 4', width: 1.5, pts: [[0, 0], [1.2, 1.2], [2, 1.2]] }, { name: 'joint', color: 'var(--hi)', pts: rp }] });
  const G = []; let pk = [0, 0]; for (let i = 0; i <= 160; i++) { const f = 0.2 * Math.pow(50, i / 160), o = 2 * Math.PI * f, n2 = w ** 4 + (ff ? (2 * z * w * o) ** 2 : 0), d2 = (w * w - o * o) ** 2 + (2 * z * w * o) ** 2, g = Math.sqrt(n2 / d2); G.push([f, g]); if (g > pk[1]) pk = [f, g]; }
  chart($('f1c'), { title: 'Target swings', w: 320, h: 235, x: { min: .2, max: 10, log: true, ticks: [.2, .5, 1, 2, 5, 10], label: 'swings per second (Hz, log scale)' }, y: { min: .05, max: 6, log: true, ticks: [.05, .1, .2, .5, 1, 2, 5], label: 'joint swing / target swing (log)' }, refs: [{ y: 1, label: 'follows exactly', left: false }], series: [{ name: 'gain', color: 'var(--hi)', pts: G }] });
  const os = Math.max(0, Math.max(...st.map(p => p[1])) - 1), far = st.filter(p => Math.abs(p[1] - 1) > .05).pop()[0] - .1;
  $('r1').textContent = `Overshoot after a jump ${(100 * os).toFixed(0)} %. Within 5 % of the target after ${far > 1.85 ? 'more than 1.9' : far.toFixed(2)} s. Lag behind a moving target ${(1000 * lag).toFixed(0)} ms. Largest amplification ${pk[1] > 1.005 ? pk[1].toFixed(1) + '× at ' + pk[0].toFixed(1) + ' Hz' : 'none'}.`;
}
['z', 'wn', 'ff'].forEach(i => $(i).addEventListener('input', fig1)); fig1();
// ---- Figure 2: a proportional policy around the servo
const W2 = 10;
function kmax(z, d) { // phase of the open loop k w^2 e^{-sd} / (s (s^2 + 2 z w s + w^2)) reaches -180 degrees
  const ph = o => o * d + Math.PI / 2 + Math.atan2(2 * z * W2 * o, W2 * W2 - o * o); let a = 1e-3, b = 400; for (let i = 0; i < 80; i++) { const m = Math.sqrt(a * b); ph(m) < Math.PI ? a = m : b = m; }
  const o = a; return o * Math.hypot(W2 * W2 - o * o, 2 * z * W2 * o) / (W2 * W2);
}
function fig2() {
  const z = Math.exp(+$('z2').value), k = +$('k').value, d = +$('dl').value / 1000, h = .001, n = 4000, hist = new Float64Array(n + 1); let x = 0, v = 0, u = 0; const P = [], U = [];
  for (let i = 0; i <= n; i++) { hist[i] = x; const seen = i * h >= d ? hist[i - Math.round(d / h)] : 0; if (i % 8 === 0) { P.push([i * h, Math.max(-9, Math.min(9, x))]); } u += h * k * (1 - seen); v += h * (W2 * W2 * (u - x) - 2 * z * W2 * v); x += h * v; if (Math.abs(x) > 1e3) { break; } }
  $('z2o').textContent = z.toFixed(2); $('ko').textContent = k.toFixed(1) + ' /s'; $('dlo').textContent = (1000 * d).toFixed(0) + ' ms';
  chart($('f2a'), { w: 470, h: 260, x: { min: 0, max: 4, ticks: [0, 1, 2, 3, 4], label: 'time (s)' }, y: { min: -.5, max: 2.5, ticks: [0, 1, 2], label: 'joint angle' }, refs: [{ y: 1, label: 'goal' }], series: [{ name: 'joint', color: 'var(--hi)', pts: P }] });
  const L = []; for (let i = 0; i <= 80; i++) { const q = Math.exp(-2.3 + i / 80 * 3.4); L.push([q, kmax(q, d)]); }
  const L0 = L.map(p => [p[0], 2 * p[0] * W2]);
  chart($('f2b'), { w: 470, h: 260, x: { min: .1, max: 3, log: true, ticks: [.1, .2, .5, 1, 2, 3], label: 'damping ratio ζ (log scale)' }, y: { min: 0, max: 15, ticks: [0, 5, 10, 15], label: 'largest stable policy gain k (1/s)' }, series: [{ name: 'without delay', color: '#999', dash: '2 4', width: 1.5, pts: L0 }, { name: 'limit', color: 'var(--hi)', pts: L }, { name: 'this setting', color: k < kmax(z, d) ? 'var(--bc)' : 'var(--bptt)', dots: true, pts: [[z, Math.min(k, 15)]] }] });
  const m = kmax(z, d); $('r2').textContent = `This policy may use a gain of up to ${m.toFixed(1)} per second. At ${k.toFixed(1)} the loop ${k < m * .97 ? 'settles' : k > m * 1.03 ? 'oscillates and grows' : 'is at its limit'}.`;
}
['z2', 'k', 'dl'].forEach(i => $(i).addEventListener('input', fig2)); fig2();
// ---- Figure 3
const ZX = { min: .08, max: 6.5, log: true, ticks: [.1, .25, .5, 1, 2.5, 5], label: 'damping ratio ζ (log scale)' }, GY = (m, t) => ({ min: 0, max: m, ticks: t, label: 'goals per episode' });
leg('l3', [['Backpropagation', C.bptt], ['PPO', C.ppo], ['Learned model with planning', C.mbrl], ['Imitation', C.bc]]);
const ser = (sw, f, ms, x = 'zeta') => ms.map(([m, o]) => ({ name: NAME[m], color: C[m], marks: true, pts: pts(pick(sw, m, f, o || ''), x) }));
chart($('f3a'), { title: 'Free motion', w: 470, h: 290, x: ZX, y: GY(14, [0, 2, 4, 6, 8, 10, 12, 14]), series: ser('zeta', {}, [['bptt'], ['ppo'], ['mbrl'], ['bc', 'demos=3']]) });
chart($('f3b'), { title: 'With a load that slips', w: 470, h: 290, x: ZX, y: GY(14, [0, 2, 4, 6, 8, 10, 12, 14]), series: [...ser('zeta_alim', { alim: 6 }, [['bptt'], ['ppo'], ['mbrl']]), ...ser('bc_slip', {}, [['bc', 'demos=3']])] });
// ---- Figure 4
const shades = { 3: '#007a62', 10: '#00b894', 40: '#7fdac7' };
const dm = (sw) => [3, 10, 40].map(n => ({ name: n + ' demonstrations', color: shades[n], marks: true, pts: pts(pick(sw, 'bc', {}, n === 10 && sw === 'zeta' ? '' : 'demos=' + n), 'zeta'), label: n + ' demos', at: sw === 'zeta' ? 0 : 7, dx: sw === 'zeta' ? 4 : -4, dy: sw === 'zeta' ? (n === 10 ? 20 : n === 40 ? -10 : 22) : -12, anchor: sw === 'zeta' ? 'start' : 'end' }));
chart($('f4a'), { title: 'Free motion', w: 470, h: 270, x: ZX, y: GY(14, [0, 4, 8, 12]), series: dm('zeta') });
chart($('f4b'), { title: 'With a load that slips', w: 470, h: 270, x: ZX, y: GY(6, [0, 2, 4, 6]), series: dm('bc_slip') });
// ---- Figure 5
const ZS = [[.1, '#f9b48f'], [.7, '#f47230'], [1, '#c04f14'], [5, '#5f2406']];
const gr = z => D.grad.find(r => Math.abs(r.zeta - z) < 1e-6);
chart($('f5a'), { title: 'Effect of one action over time', w: 470, h: 270, right: 44, x: { min: 0, max: 64, ticks: [0, 16, 32, 48, 64], label: 'control steps after the action (20 ms each)' }, y: { min: 0, max: .32, ticks: [0, .1, .2, .3], label: 'change of the joint angles per unit' }, series: ZS.map(([z, c]) => ({ name: 'ζ = ' + z, color: c, pts: gr(z).impulse.slice(0, 65).map((v, i) => [i + 1, v]), label: 'ζ = ' + z, at: { .1: 5, .7: 8, 1: 3, 5: 60 }[z], dx: { .1: 10, .7: 12, 1: -2, 5: -20 }[z], dy: { .1: -8, .7: 4, 1: 34, 5: -10 }[z] })) });
chart($('f5b'), { title: 'Share of the effect inside the window', w: 470, h: 270, right: 70, x: ZX, y: { min: 0, max: 1, ticks: [0, .25, .5, .75, 1], label: 'share', fmt: v => (100 * v) + ' %' }, series: [[8, 'in8', '#f9b48f'], [16, 'in16', '#f47230'], [32, 'in32', '#c04f14'], [64, 'in64', '#5f2406']].map(([n, k, c]) => ({ name: n + ' steps', color: c, marks: true, pts: D.grad.map(r => [r.zeta, r[k]]), label: n + ' steps' })) });
// ---- Figure 6
leg('l6', [['Backpropagation', C.bptt], ['PPO', C.ppo], ['Backpropagation, ζ = 1.5', '#8a3a0b']]);
chart($('f6a'), { title: 'Stiffness', w: 320, h: 260, x: { min: 4.5, max: 45, log: true, ticks: [5, 10, 20, 40], label: 'ωₙ (rad/s, log scale)' }, y: GY(12, [0, 3, 6, 9, 12]), series: ser('wn_alim', {}, [['bptt'], ['ppo']], 'wn') });
chart($('f6b'), { title: 'Speed limit of the target', w: 320, h: 260, x: { min: .011, max: .23, log: true, ticks: [.0125, .025, .05, .1, .2], fmt: v => v.toString().replace(/^0/, ''), label: 'rad per step (log scale)' }, y: GY(12, [0, 3, 6, 9, 12]), series: [...ser('scale_alim', { zeta: .7 }, [['bptt'], ['ppo']], 'scale'), ...(pick('scale_alim2', 'bptt', { zeta: 1.5 }).length ? [{ name: 'Backpropagation, ζ = 1.5', color: '#8a3a0b', marks: true, pts: pts(pick('scale_alim2', 'bptt', { zeta: 1.5 }), 'scale') }] : [])] });
chart($('f6c'), { title: 'Delay, free motion', w: 320, h: 260, x: { min: 0, max: 8.4, ticks: [0, 2, 4, 6, 8], label: 'control steps (20 ms each)' }, y: GY(12, [0, 3, 6, 9, 12]), series: ser('delay', {}, [['bptt'], ['ppo']], 'delay') });
// ---- Figure 7
leg('l7', [['Backpropagation', C.bptt], ['PPO', C.ppo], ['Imitation, 10 demonstrations', C.bc]]);
chart($('f7'), { w: 640, h: 300, x: ZX, y: GY(14, [0, 2, 4, 6, 8, 10, 12, 14]), series: ['bptt', 'ppo', 'bc'].flatMap(m => [{ name: NAME[m] + ', no delay', color: C[m], faint: true, pts: pts(pick('zeta', m), 'zeta') }, { name: NAME[m] + ', 40 ms late', color: C[m], marks: true, pts: pts(pick('zeta', m), 'zeta', 'l') }]) });
// ---- Figure 8 (servo set by the learner)
leg('l7b', [['from ζ = 0.7', C.bptt], ['from ζ = 1.5', '#8a3a0b']]);
const waysOf = (a, key) => [.7, 1.5].map((z, j) => ({ name: 'ζ = ' + z, color: j ? '#8a3a0b' : C.bptt, dots: true, pts: [[pick('start', 'bptt', { zeta: z, alim: a })[0], 'fixed'], [pick('ff', 'bptt', { zeta: z, alim: a, ff: .8 })[0], 'feed-forward'], [pick('start', 'bptt', { zeta: z, alim: a }, 'learn=1')[0], 'trained'], [pick('start', 'bptt', { zeta: z, alim: a }, 'choose=1')[0], 'chosen each step']].map(([r, n], i) => [i + 1 + (j ? .13 : -.13), r[key][0], r[key][1], n]) }));
[['f7a', 'Free motion', 1e9, 'g'], ['f7b', 'Free motion, 40 ms late', 1e9, 'l'], ['f7c', 'Load that slips', 6, 'g']].forEach(([h, t, a, k]) => chart($(h), { title: t, w: 320, h: 260, x: { min: .5, max: 4.5, ticks: [1, 2, 3, 4], fmt: v => ['fixed', 'feed-fwd', 'trained', 'chosen'][v - 1], label: 'servo' }, y: GY(25, [0, 5, 10, 15, 20, 25]), series: waysOf(a, k) }));
