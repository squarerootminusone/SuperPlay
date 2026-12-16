"""The tool-task half of the report page: text, figures and tables from results/runs.jsonl, transfer*.jsonl, diag/."""
import json
from collections import defaultdict
m = lambda x: sum(x) / len(x)
sd = lambda x: (sum((v - m(x)) ** 2 for v in x) / len(x)) ** .5
T = lambda head, rows, cap: ('<div class="tw' + (" wide num" if len(head) > 7 else "") + '"><table><caption>' + cap + "</caption><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
                             + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")
pm = lambda x, d=1: f"{x[0]:.{d}f} ± {x[1]:.{d}f}"
ARMS = [  # key, name on the page, what changes against the default
    ("default", "Default (plain damping fix)", "ζ = 0.8 on joints 1 to 4"),
    ("p2pgain", "Play2Perfect's own gains", "ζ about 0.25 on joints 1 and 2, 0.5 on joint 4"),
    ("stiff", "Stiff servo", "gain 2,000 and damping 200 on every joint"),
    ("ff08", "Velocity feed-forward", "the damper acts on 80% of the target's speed"),
    ("modal", "Constant damping ratio", "damping recomputed every step from the arm's inertia and the tool's mass"),
    ("capfit", "Speed limits from the goals", "0.21 to 0.70 rad/s per joint in place of 0.15"),
    ("fit", "Full fit to the goals", "speed limits, gains and torque limits computed from the goals"),
    ("span", "Stiffness chosen by the policy", "a factor of 1/4 to 4 on the stiffness at constant ζ"),
    ("ema25", "Faster fingers", "finger filter 0.25 in place of 0.12"),
    ("learned", "Servo tuned by gradient", "gains and limits from gradient descent through the simulator"),
    ("cap1", "One limit of 1.0 rad/s", "1.0 rad/s on every joint in place of 0.15"),
    ("cap2x", "Speed limits from the goals, doubled", "0.42 to 1.4 rad/s per joint"),
    ("capuni", "One limit of 0.43 rad/s", "the mean of the fitted limits on every joint"),
    ("capp2p", "Speed limits from the goals, Play2Perfect's gains", "the fitted limits without the damping fix"),
    ("capff", "Speed limits from the goals with feed-forward", "the fitted limits and 80% feed-forward"),
]


def load(R, window=(7200, 9300)):
    g = defaultdict(list)
    for l in open(R / "runs.jsonl"):
        r = json.loads(l)
        x = [v for u, v in zip(r["u"], r["goals"]) if window[0] <= u <= window[1]]
        if x: g[r["run"][:-3]].append(dict(r, final=m(x)))
    return g


def small_tables(toy):
    h = []
    Z = [.1, .25, .5, .7, 1, 1.5, 2.5, 5]
    def line(name, s, meth, o="", x="zeta", X=Z, key="g", **f):
        rows = [r for r in toy if r["s"] == s and r["m"] == meth and r["o"] == o and all(abs(r[k] - v) < 1e-6 for k, v in f.items())]
        c = {round(r[x], 6): r for r in rows}
        return [name] + [pm(c[v][key]) if v in c and key in c[v] else "" for v in X]
    H = ["ζ"] + [str(z) for z in Z]
    free = [line("PPO", "zeta", "ppo"), line("Backpropagation", "zeta", "bptt"), line("Learned model and planning", "zeta", "mbrl"), line("&nbsp;&nbsp;planning with the true model", "zeta", "mbrl", key="or"),
            line("Imitation, 3 demonstrations", "zeta", "bc", "demos=3"), line("Imitation, 10", "zeta", "bc"), line("Imitation, 40", "zeta", "bc", "demos=40"),
            line("PPO, commands 40 ms late in the test", "zeta", "ppo", key="l"), line("Backpropagation, 40 ms late", "zeta", "bptt", key="l"), line("Imitation (10), 40 ms late", "zeta", "bc", key="l")]
    h.append(T(H, free, "Goals per 4 s episode on the small arm in free motion, ωₙ = 10 rad/s. Mean ± spread of five seeds."))
    slip = []
    for a in (3, 6, 12):
        slip += [line(f"PPO, slips at {a} m/s²", "zeta_alim", "ppo", alim=a), line(f"Backpropagation, {a} m/s²", "zeta_alim", "bptt", alim=a), line(f"Learned model, {a} m/s²", "zeta_alim", "mbrl", alim=a)]
    slip += [line(f"Gentle imitation ({n}), 6 m/s²", "bc_slip", "bc", f"demos={n}") for n in (3, 10, 40)]
    slip += [line("Share of loads kept, PPO, 6 m/s²", "zeta_alim", "ppo", key="h", alim=6), line("Share kept, backpropagation, 6 m/s²", "zeta_alim", "bptt", key="h", alim=6)]
    h.append(T(H, slip, "The same with a load that slips above a fingertip acceleration."))
    W = [3, 5, 7, 10, 15, 20, 40]
    h.append(T(["ωₙ (rad/s)"] + [str(w) for w in W], [line("PPO", "wn", "ppo", x="wn", X=W), line("Backpropagation", "wn", "bptt", x="wn", X=W), line("Learned model", "wn", "mbrl", x="wn", X=W), line("Imitation (10)", "wn", "bc", x="wn", X=W),
               line("PPO, slips at 6 m/s²", "wn_alim", "ppo", x="wn", X=W), line("Backpropagation, slips", "wn_alim", "bptt", x="wn", X=W)], "Stiffness at ζ = 0.7."))
    S = [.00625, .0125, .025, .05, .1, .2]
    h.append(T(["rad per step"] + [str(w) for w in S], [line("PPO", "scale", "ppo", x="scale", X=S), line("Backpropagation", "scale", "bptt", x="scale", X=S),
               line("PPO, slips at 6 m/s²", "scale_alim", "ppo", x="scale", X=S, zeta=.7), line("Backpropagation, slips", "scale_alim", "bptt", x="scale", X=S, zeta=.7)], "Speed limit of the target at ζ = 0.7."))
    L = [0, 1, 2, 4, 6, 8]
    h.append(T(["steps of 20 ms"] + [str(w) for w in L], [line("PPO", "delay", "ppo", x="delay", X=L), line("Backpropagation", "delay", "bptt", x="delay", X=L), line("Learned model, planner unaware", "delay", "mbrl", "aware=0", x="delay", X=L),
               line("Learned model, planner aware", "delay", "mbrl", "aware=1", x="delay", X=L), line("Imitation (10)", "delay", "bc", x="delay", X=L)], "Delay present in training and test, ζ = 0.7, free motion."))
    W2 = [(1200, 16), (300, 64), (150, 128)]
    rows = [line(f"{k}", "zeta", "bptt", o) for k, o in sorted({(int(r["o"].split("window=")[1]), r["o"]) for r in toy if r["m"] == "bptt" and r["s"] == "zeta" and "window=" in r["o"]})]
    h.append(T(["window (steps)"] + [str(z) for z in Z], [[f"{r[0]}"] + r[1:] for r in rows], "Backpropagation with other training windows and the same number of simulated steps, free motion, by ζ. The runs above use 32 steps."))
    ns = [(z, n) for z in (.25, .7, 2.5) for n in (0, 1, 3)]
    def nl(name, meth):
        c = {(r["zeta"], r["noise"]): r for r in toy if r["s"] == "noise" and r["m"] == meth and r["o"] == ""}
        return [name] + [pm(c[k]["g"]) if k in c else "" for k in ns]
    h.append(T(["noise × base, ζ"] + [f"{n}×, {z}" for z, n in ns], [nl("PPO", "ppo"), nl("Backpropagation", "bptt"), nl("Imitation (10)", "bc")], "Sensor noise."))
    return h


SOURCES = [
    ("Bronars, Park and Agrawal 2026", "https://arxiv.org/abs/2604.02523", "servo gains for imitation, reinforcement learning and transfer. The sim-to-real part measures trajectory mismatch."),
    ("Seo 2026", "https://arxiv.org/abs/2604.14484", "damping, stiffness and imitation failure in robosuite; three seeds; the damping ratio there assumes unit inertia."),
    ("Eßer et al. 2024", "https://proceedings.mlr.press/v270/", "action gain and damping on a Go1 quadruped (CoRL 2024). A second robot in the same paper showed nearly the opposite trend."),
    ("Smith et al. 2022", "https://arxiv.org/abs/2208.07860", "a quadruped learning to walk, with four damping values in simulation."),
    ("Kim et al. 2023", "https://arxiv.org/abs/2304.09434", "torque and position actions on quadrupeds; lower gains were more robust."),
    ("Aljalbout et al. 2023", "https://arxiv.org/abs/2312.03673", "action spaces for manipulation and transfer; warns about limits that the policy cannot observe."),
    ("Simchowitz et al. 2018", "https://arxiv.org/abs/1802.08334", "learning linear systems from one trajectory."),
    ("Block et al. 2023", "https://arxiv.org/abs/2307.14619", "imitation with stabilising low-level controllers."),
    ("Chen et al. 2020", "https://arxiv.org/abs/2005.05440", "delay-aware model-based reinforcement learning."),
    ("Suh et al. 2022", "https://arxiv.org/abs/2202.00817", "when simulator gradients mislead."),
    ("Xu et al. 2022 (SHAC)", "https://arxiv.org/abs/2204.07137", "short windows and a critic for backpropagation through a simulator."),
    ("Hogan 1985, part III", "https://doi.org/10.1115/1.3140701", "impedance control; the optimum damping of 0.707 holds for a one-joint problem without a penalty on speed."),
    ("Kim et al. 2023b", "https://arxiv.org/abs/2309.02754", "a limit on the action that shrinks as the policy succeeds."),
    ("Kiemel and Kröger 2020", "https://arxiv.org/abs/2011.00563", "an action space for the iiwa arm that cannot break its limits."),
    ("PAKT 2026", "https://arxiv.org/abs/2609.25630", "damping from the mass matrix at ζ = 0.7 on a Franka arm."),
    ("ExtremControl 2026", "https://arxiv.org/abs/2602.11321", "velocity feed-forward for humanoid tracking."),
    ("DexCtrl 2025", "https://arxiv.org/abs/2505.00991", "a hand policy that also chooses its gains."),
    ("Bogdanovic et al. 2019", "https://arxiv.org/abs/1907.07500", "gains chosen by the policy."),
    ("Martín-Martín et al. 2019 (VICES)", "https://arxiv.org/abs/1906.08880", "variable impedance as the action space."),
    ("DiffTune 2022", "https://arxiv.org/abs/2209.10021", "controller gains tuned through a differentiable simulator."),
    ("ImpedanceMimic 2026", "https://arxiv.org/abs/2611.19153", "learned gains held up better than fixed ones under 20 ms of extra delay."),
]

INTRO = r"""
<h2>The tool task</h2>
<p>Our main task comes from Play2Perfect. A KUKA iiwa arm with a 22-joint Sharpa hand picks up one of 1,200 hammer-like tools and brings it to a goal pose. Each time it succeeds the next goal appears, up to 10 cm and 90° away. The policy is trained by backpropagation through a contact simulator, in windows of 32 steps over 1,024 parallel scenes. The score is the number of goals reached per episode at 2 cm tolerance. An episode ends when ten seconds pass without a new goal or when the tool leaves the workspace.</p>
<p>The arm's joints are position servos. With Play2Perfect's gains the two shoulder joints have a damping ratio near 0.25 and ring at about 1.5 Hz. Our current default raises \(\zeta\) to 0.8 on joints 1 to 4. It is therefore already the plain damping fix, and the question is whether something better exists.</p>
<p>Damping had looked like the change with the largest effect in our earlier runs. In the biggest jump, from 49% to 76% of episodes with a goal, the servo, its speed limit and a penalty on arm speed changed together, so that jump cannot be credited to damping alone.</p>

<h3>What the goals ask of the arm</h3>
<p>Before training anything I measured what the task needs. I took about 2,000 goal changes from two trained policies and computed how far each arm joint would have to move if the hand held the tool rigidly.</p>
<figure class="wide"><div class="leg" id="l8"></div><div class="row" style="--n:2"><div id="f8a"></div><div id="f8b"></div></div>
<figcaption>Figure 9. Left, the joint speeds needed to follow three quarters of the goal changes in 1.2 s, the policies' median time per goal, against the arm's speed limit of 0.15 rad/s. Right, the servo torque that the policies use (99th percentile, the higher of two policies) against what the real arm can deliver.</figcaption></figure>
<p>At the present speed limit the arm alone would need about five seconds for the median goal change. The policies need 1.2. They manage because the fingers do most of the turning, and only %%reach%% of the next goals could be reached at all without changing the grasp. The speed limit is therefore a real constraint, while the torque limits are far away. A torque limit fitted to the task would mostly do nothing.</p>
<p>The fingers' servos turned out to be in order, with \(\zeta\) near 0.9 and 40 to 60 rad/s of bandwidth. Their commands pass through a smoothing filter, though, and that filter makes the fingers about 0.2 s late.</p>

<h3>Ways to fit the arm to the task</h3>
<p>From these measurements and from the literature I put together the following changes. None of them needs a new simulator, since each one can be written as a shift of the position target that the servo receives.</p>
%%IDEAS%%
"""

IDEAS = [
    ("Speed limits from the goals", "Each joint gets the speed that three quarters of the goal changes need.", "Kim et al. shrink the limit as the policy succeeds, and a fixed small limit failed on two of their three domains. Kiemel and Kröger build limits into the action space. I found no one who computes them per joint from the goals."),
    ("Full fit to the goals", "Speed limits as above, gains that settle within a quarter of the time per goal, and torque limits at twice the torque used.", "Torque limits have a mixed record. Emergent Dexterity reports that clipping torque hurt learning."),
    ("Constant damping ratio", r"The damper is recomputed at every step from the arm's inertia at its current pose with the tool's mass included, so that \(\zeta\) stays at 0.8.", "The formula is standard. PAKT uses it at 0.7 on a Franka, but its comparison also changes the learner. I found no test that changes only this."),
    ("Velocity feed-forward", "The damper acts on the difference between the joint's speed and 80% of the target's speed. Overshoot stays low and the lag drops from 137 to 21 ms.", "ExtremControl removes about 70 ms of delay on a humanoid this way. Its tracking error grew unless the rewards were adapted."),
    ("Stiffness chosen by the policy", r"One more action scales the stiffness between a quarter and four times, with \(\zeta\) held constant.", "VICES, Bogdanovic et al. and DexCtrl find it helps in contact. VICES saw no gain in speed on door opening."),
    ("Servo tuned by gradient", "With a trained policy held fixed, gradient descent through the simulator adjusts stiffness, damping and speed limits of the arm.", "DiffTune does this for drones and cars without contact. I found no case with a contact-rich hand."),
]


def parts(R, toy, q, data, V):
    N = json.loads((R / "diag/needs.json").read_text()); A, B = N["rec_default_s0"], N["rec_damp08_s0"]
    V["reach"] = f"{100 * (A['reachable'] + B['reachable']) / 2:.0f}%"
    data["need"] = [round((a + b) / 2 / 1.2, 3) for a, b in zip(A["dq_50_75_90_95"][1], B["dq_50_75_90_95"][1])]
    data["torque"] = [max(a, b) for a, b in zip(A["arm_torque_50_95_99"][2], B["arm_torque_50_95_99"][2])]
    data["real"] = [320, 320, 176, 176, 110, 40, 40]
    task = INTRO.replace("%%IDEAS%%", T(["Change", "What it does", "Prior work"], IDEAS, "Proposed changes and what others found."))
    tables = small_tables(toy)
    out = dict(LEAD="", TASK=task, TABLES="".join(tables), SOURCES='<ul class="src">' + "".join(f'<li><a href="{u}">{n}</a>: {t}</li>' for n, u, t in SOURCES) + "</ul>", SCRIPT=SCRIPT)
    import importlib.util, pathlib
    f = pathlib.Path(__file__).parent / "results_part.py"
    if f.exists():
        s = importlib.util.spec_from_file_location("results_part", f); k = importlib.util.module_from_spec(s); s.loader.exec_module(k); k.add(R, out, data, V, globals())
    return out


SCRIPT = r"""
// ---- Figure 9
leg('l8', [['needed or used', 'var(--hi)'], ['limit', 'var(--mute)']]);
const J = [1, 2, 3, 4, 5, 6, 7], pair = (host, a, b, o) => {
  const S = a.map((v, i) => ({ v, b: b[i] }));
  const c = chart($(host), Object.assign({ w: 470, h: 260, x: { min: .5, max: 7.5, ticks: J, label: 'arm joint' }, series: [] }, o));
  const tip = $('tip');
  S.forEach((s, i) => [[s.b, 'var(--mute)', -15, 'limit'], [s.v, 'var(--hi)', 1, o.what]].forEach(([v, col, dx, nm]) => {
    const x = c.X(i + 1) + dx, y0 = c.Y(0), y = c.Y(v), r = Math.min(4, y0 - y);
    const e = el('path', { d: `M${x} ${y0}V${y + r}q0 ${-r} ${r} ${-r}h${14 - 2 * r}q${r} 0 ${r} ${r}V${y0}Z`, fill: col }, c.svg);
    e.addEventListener('pointermove', ev => { tip.textContent = `Joint ${i + 1}, ${nm}: ${fmt(v)} ${o.unit}`; tip.style.opacity = 1; tip.style.left = Math.min(ev.clientX + 12, innerWidth - 240) + 'px'; tip.style.top = (ev.clientY - 30) + 'px'; });
    e.addEventListener('pointerleave', () => { tip.style.opacity = 0; });
  }));
};
pair('f8a', D.need, D.need.map(() => .15), { title: 'Speed', unit: 'rad/s', what: 'needed', y: { min: 0, max: .8, ticks: [0, .2, .4, .6, .8], label: 'joint speed (rad/s)' } });
pair('f8b', D.torque, D.real, { title: 'Torque', unit: 'N m', what: 'used', y: { min: 0, max: 330, ticks: [0, 100, 200, 300], label: 'torque (N m)' } });
"""
