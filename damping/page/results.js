
// ---- Figure 10: final scores
const hue = { default: '#333333', capfit: 'var(--ppo)', fit: 'var(--bc)', p2pgain: 'var(--bptt)' };
bars($('f10'), { rows: D.runs.map(r => ({ name: r.name, vals: r.vals, mean: r.mean, text: (r.mean + 1e-6).toFixed(1), color: r.key === 'default' ? '#777' : 'var(--mute)', note: r.desc })), max: Math.ceil(Math.max(...D.runs.flatMap(r => r.vals)) + 1), ticks: [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20].filter(v => v <= Math.max(...D.runs.flatMap(r => r.vals)) + 1), label: 'goals per episode', left: 330, w: 800, ref: D.runs.find(r => r.key === 'default').mean });
// ---- Figure 11: learning curves
const LC = [['cap1', 'var(--fast)'], ['capfit', 'var(--ppo)'], ['ff08', 'var(--bc)'], ['default', '#4a4a4a'], ['p2pgain', 'var(--bptt)']];
leg('l11', LC.map(([k, c]) => [D.curves.find(r => r.key === k).name, c]));
const yTop = Math.ceil(Math.max(...D.curves.flatMap(c => c.pts.map(p => p[1])))) + 1;
chart($('f11'), { w: 640, h: 300, x: { min: 0, max: 9400, ticks: [0, 2000, 4000, 6000, 8000], label: 'policy updates' }, y: { min: 0, max: yTop, ticks: [0, 3, 6, 9, 12, 15, 18].filter(v => v <= yTop), label: 'goals per episode' }, series: LC.map(([k, c]) => ({ name: D.curves.find(r => r.key === k).name, color: c, pts: D.curves.find(r => r.key === k).pts })) });
// ---- Figure 12: late commands
const LT = [['cap1', 'var(--fast)'], ['capfit', 'var(--ppo)'], ['capff', 'var(--bc)'], ['default', '#4a4a4a'], ['p2pgain', 'var(--bptt)']].filter(([k]) => D.late[k]);
if ($('f12')) {
leg('l12', LT.map(([k, c]) => [D.curves.find(r => r.key === k).name, c]));
chart($('f12'), { w: 640, h: 300, x: { min: -2, max: 62, ticks: [0, 20, 40, 60], label: 'commands late by (ms)' }, y: { min: 0, max: yTop, ticks: [0, 3, 6, 9, 12, 15, 18].filter(v => v <= yTop), label: 'goals per episode' }, series: LT.map(([k, c]) => ({ name: D.curves.find(r => r.key === k).name, color: c, marks: true, pts: [0, 1, 2, 3].map(d => [20 * d, ...D.late[k][d]]) })) });
}
// ---- Figure 13: scored with Play2Perfect's delays and noise, trained without and with them
if ($('f13') && D.p2p && D.p2p.length) {
leg('l13', [['trained without delays', 'var(--mute)'], ['trained with delays', 'var(--ppo)']]);
const M13 = Math.ceil(Math.max(...D.p2p.flatMap(r => r.vals)) + 1);
bars($('f13'), { rows: D.p2p.map(r => ({ name: r.name, vals: r.vals, mean: r.mean, text: r.text, color: r.w ? 'var(--ppo)' : 'var(--mute)' })), max: M13, ticks: [0, 2, 4, 6, 8, 10, 12, 14].filter(v => v <= M13), label: 'goals per episode with Play2Perfect’s delays and noise', left: 330, w: 800 });
}
