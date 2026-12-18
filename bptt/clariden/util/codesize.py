"""Where a kernel's machine code comes from: SASS instructions per source line and per device function of a kept
NablaEngine build (DK_KEEP_WORK=1, DK_NVCC_EXTRA=-lineinfo), optionally joined with an Nsight Compute source page
(--page source --print-source sass, CSV) of the same build for executed instructions and instruction-fetch stalls.

  python codesize.py WORKDIR UNIT KERNEL [--ncu SASS.csv] [--top 40] > out.txt

WORKDIR: the kept build directory (UNIT.cu and UNIT.cu.o in it); KERNEL: a substring of the kernel's mangled name
(k_adjoint). Needs cuobjdump and nvdisasm on PATH.
"""
import argparse
import collections
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def sass_with_lines(obj, kernel):
    d = Path(tempfile.mkdtemp())
    subprocess.run(["cuobjdump", "-xelf", "all", str(obj)], cwd=d, check=True, stdout=subprocess.DEVNULL)
    cub = sorted(d.glob("*.cubin")) or sorted(d.glob("*sm_90*"))
    out = []
    for c in cub:
        txt = subprocess.run(["nvdisasm", "-gi", "-c", str(c)], stdout=subprocess.PIPE, universal_newlines=True).stdout
        fn, line, chain = None, None, []
        for ln in txt.splitlines():
            m = re.match(r"\s*\.text\.(\S+):", ln) or re.match(r"^(\S+):\s*$", ln)
            if m and ("_Z" in m.group(1) or "k_" in m.group(1)):
                fn = m.group(1)
                continue
            m = re.search(r'//## File ".*?", line (\d+)(.*)', ln)
            if m:
                line = int(m.group(1))
                chain = [int(x) for x in re.findall(r"line (\d+)", m.group(2))]
                continue
            m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", ln)
            if m and fn and kernel in fn:
                out.append((int(m.group(1), 16), line, chain, m.group(2).strip()))
    return out


def functions(cu):
    """line -> name of the device function whose body holds it (a brace-depth scan of the unit)."""
    names, depth, cur = {}, 0, None
    pat = re.compile(r"(?:__device__|__global__)[^;{]*?\b(\w+)\s*\(")
    for i, ln in enumerate(Path(cu).read_text(errors="replace").splitlines(), 1):
        if depth == 0:
            m = pat.search(ln)
            if m:
                cur = m.group(1)
        depth += ln.count("{") - ln.count("}")
        names[i] = cur if depth > 0 or "{" in ln else None
        if depth == 0 and "}" in ln:
            cur = None
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("unit")
    ap.add_argument("kernel")
    ap.add_argument("--ncu")
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    W = Path(a.work)
    obj = next(p for p in (W / f"{a.unit}.o", W / f"{a.unit}.cu.o") if p.exists())
    ins = sass_with_lines(obj, a.kernel)
    fmap = functions(W / a.unit)
    print(f"{len(ins)} SASS instructions ({len(ins) * 16 / 1024:.0f} KB) in kernels matching {a.kernel}")
    exe, stall = {}, {}
    if a.ncu:
        rows = list(csv.reader(open(a.ncu)))
        h = {k: i for i, k in enumerate(rows[1])}
        r2 = [r for r in rows[2:] if r and r[0].startswith("0x")]
        base = min(int(r[0], 16) for r in r2)
        for r in r2:
            off = int(r[0], 16) - base
            exe[off] = float(r[h["Instructions Executed"]].replace(",", "") or 0)
            stall[off] = float(r[h["stall_no_inst"]].replace(",", "") or 0)
        print(f"ncu rows {len(r2)} (same build: {len(r2) == len(ins)})")
    # attribute to the outermost source line of the inline chain that lies in a named function (else the line itself)
    by_line, by_fn = collections.defaultdict(lambda: [0, 0.0, 0.0]), collections.defaultdict(lambda: [0, 0.0, 0.0])
    by_top = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for off, line, chain, op in ins:
        e, s = exe.get(off, 0.0), stall.get(off, 0.0)
        for key, d in ((line, by_line), (fmap.get(line), by_fn)):
            d[key][0] += 1
            d[key][1] += e
            d[key][2] += s
        # the call site inside adj_substep / the kernel: the last line of the inline chain
        top = chain[-1] if chain else line
        by_top[(top, fmap.get(top))][0] += 1
        by_top[(top, fmap.get(top))][1] += e
        by_top[(top, fmap.get(top))][2] += s
    E, S = sum(exe.values()) or 1, sum(stall.values()) or 1
    for title, d in (("by device function (innermost)", by_fn), ("by call site in the outermost function", by_top),
                     ("by source line", by_line)):
        print(f"\n== {title}: instructions, KB, share of executed, share of no_inst stalls")
        for k, (n, e, s) in sorted(d.items(), key=lambda x: -x[1][0])[:a.top]:
            print(f"{n:7d} {n * 16 / 1024:6.1f} KB  exe {100 * e / E:5.1f}%  noinst {100 * s / S:5.1f}%  {k}")


if __name__ == "__main__":
    main()
