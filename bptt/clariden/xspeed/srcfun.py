"""Where one kernel launch spends its time, by engine function: an Nsight Compute source page (--page source
--print-source cuda --csv, of a build with -lineinfo whose .cu was kept) summed per enclosing device function of the
generated source, and inside substep_pre per phase between its SUBPROF(n) / PROF(n) marks. Stall samples are the time
proxy (warp sampling); executed instructions are shown too.

  python3 srcfun.py SRC_cuda.csv SRC_cs.csv [--top 30]
SRC_cuda.csv: --print-source cuda (the whole generated source); SRC_cs.csv: --print-source cuda,sass (per line metrics).
"""
import csv
import re
import sys
from collections import defaultdict

def num(x):
    try:
        return float(x.replace(",", ""))
    except ValueError:
        return 0.0


src_path, cs_path = sys.argv[1], sys.argv[2]
top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 30
src = {}
for r in csv.reader(open(src_path, newline="", errors="replace")):
    if len(r) >= 2 and r[0].isdigit():
        src[int(r[0])] = r[1]
rows = list(csv.reader(open(cs_path, newline="", errors="replace")))
hi = next(i for i, r in enumerate(rows) if r[:2] == ["Line No", "Source"])
head = rows[hi]
cw = next(i for i, c in enumerate(head) if c.startswith("Warp Stall Sampling (All"))
ce = head.index("Instructions Executed")
cn = head.index("stall_no_inst") if "stall_no_inst" in head else None
stat = {}
for r in rows[hi + 1:]:
    if r and r[0].isdigit() and len(r) > ce:
        stat[int(r[0])] = (num(r[cw]), num(r[ce]), num(r[cn]) if cn is not None else 0.0)


FN = re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:static\s+)?(?:inline\s+)?(?:__device__|__global__)[^;{]*?\b([A-Za-z_]\w*)\s*\(")
MARK = re.compile(r"\b(?:SUBPROF|PROF)\((\d+)\)")
# each line belongs to the nearest function header above it (headers: a line that opens a __device__ / __global__
# definition; one-line helpers such as RF's operators are their own function)
HDR = re.compile(r"^\s*(?:template\s*<.*>\s*)?(?:static\s+)?(?:__device__|__global__)\b.*?\b(operator\s*\S+?|[A-Za-z_]\w*)\s*\(")
fn, phase = "(file scope)", None
by_fn, by_phase, by_line = defaultdict(lambda: [0.0, 0.0, 0.0]), defaultdict(lambda: [0.0, 0.0, 0.0]), []
total = [0.0, 0.0, 0.0]
for ln in sorted(src):
    text = src[ln]
    code = text.split("//")[0]
    m = HDR.match(code)
    if m and not code.rstrip().endswith(";"):
        fn, phase = m.group(1), "start"
        if "operator" in fn or fn.startswith("t_"):
            fn = "RF/T arithmetic: " + fn
    w, e, ni = stat.get(ln, (0.0, 0.0, 0.0))
    for i, v in enumerate((w, e, ni)):
        total[i] += v
        by_fn[fn][i] += v
    if fn == "substep_pre":
        for i, v in enumerate((w, e, ni)):
            by_phase[phase][i] += v
        mk = MARK.search(code)
        if mk:
            phase = f"after mark {mk.group(1)}"
    if w or e:
        by_line.append((w, e, ln, fn, text.strip()[:100]))

tw, te, tn = total
print(f"{cs_path}: {tw:.0f} stall samples ({100 * tn / max(tw, 1):.0f}% waiting for instructions), {te:.4g} instructions executed")
print("\n== by function: share of samples, of executed instructions, of instruction-fetch stalls")
for f, (w, e, ni) in sorted(by_fn.items(), key=lambda x: -x[1][0])[:top]:
    print(f"  {100 * w / tw:5.1f}%  {100 * e / max(te, 1):5.1f}%  {100 * ni / max(tn, 1):5.1f}%  {f}")
if by_phase:
    print("\n== inside substep_pre, by phase (code after each SUBPROF/PROF mark): share of all samples / instructions")
    for p, (w, e, ni) in by_phase.items():
        print(f"  {100 * w / tw:5.1f}%  {100 * e / max(te, 1):5.1f}%  {p}")
print("\n== hottest lines")
for w, e, ln, f, t in sorted(by_line, key=lambda x: -x[0])[:top]:
    print(f"  {100 * w / tw:5.1f}%  line {ln:>6}  {f:22s}  {t}")
