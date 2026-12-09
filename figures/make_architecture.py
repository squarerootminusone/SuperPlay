"""Draws figures/supermimic_play_architecture.svg: SuperMimic-style training of Play2Perfect's play stage.

  python3 make_architecture.py OUT.svg      (then: rsvg-convert -z 2 OUT.svg -o OUT.png)
"""
import sys

W, H = 1360, 930
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
C = {  # fill, stroke
    "p2p": ("#E3EEFB", "#2F6FB5"),      # kept from Play2Perfect
    "sm": ("#E1F3E6", "#2E8B57"),       # kept from SuperMimic
    "sim": ("#FDEBD6", "#D07A1F"),      # the differentiable simulator (given)
    "new": ("#EEE4F8", "#7B4FB3"),      # takes over what PPO's exploration did
}
INK, MUTED, GRAD = "#1F2933", "#52606D", "#C0392B"
out = []


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=13, weight="normal", fill=INK, anchor="start", style=""):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
               f'text-anchor="{anchor}" {style}>{s}</text>')


def sub(base, s):
    """base with a subscript s."""
    return f'{base}<tspan dy="4" font-size="72%">{s}</tspan><tspan dy="-4" font-size="1"> </tspan>'


def box(x, y, w, h, kind, num, title, lines, title_size=16):
    f, s = C[kind]
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{f}" stroke="{s}" stroke-width="1.8"/>')
    out.append(f'<circle cx="{x + 24}" cy="{y + 25}" r="12" fill="{s}"/>')
    text(x + 24, y + 30, str(num), 13, "bold", "#FFFFFF", "middle")
    text(x + 44, y + 31, title, title_size, "bold")
    for i, ln in enumerate(lines):
        text(x + 18, y + 58 + 19 * i, ln, 13, fill=INK)


def arrow(pts, label=None, lx=None, ly=None, color=INK, dash=False, anchor="start", width=1.8, lines=None):
    d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
    m = "ah_red" if color == GRAD else "ah"
    da = ' stroke-dasharray="7 5"' if dash else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} marker-end="url(#{m})"/>')
    for i, ln in enumerate(lines or ([label] if label else [])):
        text(lx, ly + 16 * i, ln, 12.5, fill=color if color == GRAD else MUTED, anchor=anchor)


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="{FONT}">')
out.append('<defs>'
           f'<marker id="ah" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="{INK}"/></marker>'
           f'<marker id="ah_red" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0 L10 4 L0 8 z" fill="{GRAD}"/></marker>'
           '</defs>')
out.append(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
text(40, 42, "SuperMimic-style training of Play2Perfect's play stage (stage 1)", 23, "bold")
text(40, 68, "PPO is removed. The policy learns by backpropagation through a learned world model, and the "
     "differentiable simulator is the source of truth that trains that model.", 14, fill=MUTED)

# ---- row A
yA, hA = 130, 150
box(40, yA, 340, hA, "p2p", 1, "Task generator",
    ["Procedural objects: two joined primitives,", "random size, mass and friction.",
     "Goal poses: up to 10 cm and 90° from the", "current pose, up to 50 goals in a row.",
     "Success tolerance: 2 cm, tightened to 1 cm."])
box(480, yA, 380, hA, "sim", 2, "Differentiable simulator (given)",
    ["Ground-truth contact physics in thousands of", "parallel worlds. Runs the current policy with",
     "action noise. Returns the next state s′ and its", "derivatives ∂s′/∂s and ∂s′/∂a."])
box(950, yA, 370, hA, "new", 3, "Replay of visited states",
    ["Recent states from the simulator: object on", "the table, half grasped, held in the hand.",
     "Training windows start from these, so the", "policy practises from in-hand states it has", "already reached."])
arrow([(380, yA + 75), (478, yA + 75)], lines=["objects,", "goals"], lx=429, ly=yA + 42, anchor="middle")
arrow([(860, yA + 75), (948, yA + 75)], lines=["visited", "states"], lx=905, ly=yA + 42, anchor="middle")
# evaluation feedback 2 -> 1
arrow([(600, yA), (600, 98), (250, 98), (250, yA - 2)], label="goals reached per episode in the simulator decide when "
      "the tolerance tightens", lx=262, ly=92)

# ---- row B
yB, hB = 370, 130
box(40, yB, 340, hB, "p2p", 4, "Policy π(a | s, goal)",
    ["Sees joint state, object pose and goal pose.", "Outputs changes of the joint targets.",
     "One network for all objects and goals."])
box(480, yB, 380, hB, "sm", 5, f"World model f{sub('', 'φ')}",
    ["Network that predicts the next state from", "state, action and object shape. Trained to",
     "match the simulator's next state and its", "derivatives."], )
box(950, yB, 370, hB, "sm", 6, "Critic V(s, goal)",
    ["Predicts the reward still to come after a", "window ends. Fit on the windows' returns", "with TD(λ)."])
arrow([(670, yA + hA), (670, yB - 2)], lines=["transitions (s, a, s′)", "and derivatives"], lx=682, ly=yA + hA + 38)
arrow([(380, yB + 30), (455, yB + 30), (455, yA + 120), (478, yA + 120)],
      lines=["actions", "with noise"], lx=446, ly=yB - 44, anchor="end")

# ---- row C: the imagined window
yC, hC = 590, 250
f, s = C["sm"]
out.append(f'<rect x="40" y="{yC}" width="1280" height="{hC}" rx="10" fill="#F4FBF6" stroke="{s}" stroke-width="1.8"/>')
out.append(f'<circle cx="64" cy="{yC + 25}" r="12" fill="{s}"/>')
text(64, yC + 30, "7", 13, "bold", "#FFFFFF", "middle")
text(84, yC + 31, "Policy update on imagined windows (no simulator calls)", 16, "bold")
text(84, yC + 53, "Thousands of windows of 16 to 32 steps per update. Object and goal stay fixed inside a window.", 13,
     fill=MUTED)
yN = yC + 150


def node(x, label, kind, w=64):
    f, s = C[kind]
    out.append(f'<rect x="{x - w / 2}" y="{yN - 22}" width="{w}" height="44" rx="8" fill="{f}" stroke="{s}" stroke-width="1.6"/>')
    text(x, yN + 6, label, 16, "bold", anchor="middle")


def state(x, label, kind="new"):
    f, s = C[kind]
    out.append(f'<circle cx="{x}" cy="{yN}" r="24" fill="{f}" stroke="{s}" stroke-width="1.6"/>')
    text(x, yN + 6, label, 16, "bold", anchor="middle")


def link(x0, x1):
    out.append(f'<path d="M {x0} {yN} L {x1} {yN}" stroke="{INK}" stroke-width="1.6" marker-end="url(#ah)"/>')


xs = dict(s0=120, p1=220, f1=320, s1=425, p2=525, f2=625, s2=730, dots=830, sH=930, V=1045)
state(xs["s0"], sub("s", "0"))
node(xs["p1"], "π", "p2p")
node(xs["f1"], sub("f", "φ"), "sm")
state(xs["s1"], sub("s", "1"), "sm")
node(xs["p2"], "π", "p2p")
node(xs["f2"], sub("f", "φ"), "sm")
state(xs["s2"], sub("s", "2"), "sm")
text(xs["dots"], yN + 6, "· · ·", 20, "bold", anchor="middle")
state(xs["sH"], sub("s", "H"), "sm")
node(xs["V"], "V", "sm")
for a, b, ra, rb in (("s0", "p1", 24, 32), ("p1", "f1", 32, 32), ("f1", "s1", 32, 24), ("s1", "p2", 24, 32),
                     ("p2", "f2", 32, 32), ("f2", "s2", 32, 24), ("s2", "dots", 24, 34), ("dots", "sH", 34, 24),
                     ("sH", "V", 24, 32)):
    link(xs[a] + ra, xs[b] - rb - 2)
# rewards
f, s = C["p2p"]
out.append(f'<rect x="330" y="{yC + 66}" width="700" height="30" rx="6" fill="{f}" stroke="{s}" stroke-width="1.4"/>')
text(680, yC + 86, "dense play reward r: fingers near the object · lift · keypoint distance to the goal · bonus at the goal",
     12.5, anchor="middle")
for k, lab in (("s1", sub("r", "1")), ("s2", sub("r", "2")), ("sH", sub("r", "H"))):
    out.append(f'<path d="M {xs[k]} {yC + 96} L {xs[k]} {yN - 26}" stroke="{s}" stroke-width="1.4" marker-end="url(#ah)"/>')
    text(xs[k] + 9, yC + 114, lab, 12.5, fill=MUTED)
text(xs["s0"], yN + 46, "from 3", 12, fill=MUTED, anchor="middle")
text(xs["V"], yN + 46, "from 6", 12, fill=MUTED, anchor="middle")
# backward pass
yG = yC + 208
arrow([(xs["V"], yG), (xs["p1"], yG)], color=GRAD, dash=True, width=2.2)
text(xs["p1"] + 10, yG + 20, "Backward pass: the gradient of "
     f"{sub('r', '1')} + γ {sub('r', '2')} + … + γ<tspan dy=\"-5\" font-size=\"72%\">H</tspan><tspan dy=\"5\"> · V({sub('s', 'H')})</tspan>"
     " flows back through every world-model step into the policy weights.", 13, fill=GRAD)
# side note
text(1110, yN - 26, "The world model is cheap", 12.5, fill=MUTED)
text(1110, yN - 10, "to run and smooth to", 12.5, fill=MUTED)
text(1110, yN + 6, "differentiate; the simulator", 12.5, fill=MUTED)
text(1110, yN + 22, "keeps it honest.", 12.5, fill=MUTED)

# arrows into / out of the window box
arrow([(1010, yA + hA), (1010, 330), (905, 330), (905, yC - 2)], lines=["window start", "states"], lx=915, ly=yB + hB + 34)
arrow([(670, yB + hB), (670, yC - 2)], label="used at every step", lx=682, ly=yB + hB + 50)
arrow([(1135, yB + hB), (1135, yC - 2)], lines=["value at the", "window end"], lx=1147, ly=yB + hB + 34)
arrow([(210, yC), (210, yB + hB + 2)], label="updated weights", lx=222, ly=yB + hB + 50)

# ---- legend
yL = yC + hC + 34
x = 40
for kind, lab in (("p2p", "kept from Play2Perfect"), ("sm", "kept from SuperMimic"), ("sim", "differentiable simulator, assumed to work"),
                  ("new", "takes over the job of PPO's exploration")):
    f, s = C[kind]
    out.append(f'<rect x="{x}" y="{yL - 13}" width="18" height="18" rx="4" fill="{f}" stroke="{s}" stroke-width="1.6"/>')
    text(x + 26, yL + 1, lab, 13)
    x += 46 + 7.1 * len(lab)
out.append(f'<path d="M {x} {yL - 4} L {x + 40} {yL - 4}" stroke="{GRAD}" stroke-width="2.2" stroke-dasharray="7 5" marker-end="url(#ah_red)"/>')
text(x + 50, yL + 1, "gradient", 13)
text(40, yL + 30, "Removed: the PPO / SAPG update and its exploration blocks. "
     "Symbols: s state, a action, s′ next state, H window length, γ discount.", 13, fill=MUTED)
out.append("</svg>")
open(sys.argv[1], "w").write("\n".join(out))
