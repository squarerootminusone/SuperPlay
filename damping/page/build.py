"""Build the report page: python build.py OUT.html (needs the mathjax-full folder in $MJ)."""
import glob, json, os, re, subprocess, sys
from pathlib import Path
H = Path(__file__).parent; R = H.parent / "results"
m = lambda x: sum(x) / len(x)
sd = lambda x: (sum((v - m(x)) ** 2 for v in x) / len(x)) ** .5
toy, grad, seen = [], [], set()
for f in sorted(glob.glob(str(R / "toy2/*.jsonl"))):
    for l in open(f):
        r = json.loads(l)
        o = ",".join(f"{k}={v}" for k, v in sorted(r["opts"].items()))
        if r["method"] == "grad":
            if r["sweep"] == "zeta": grad.append(r)
            continue
        if o == "demos=10" and r["sweep"] == "zeta": o = ""
        k = (r["method"], r["sweep"], o, r["zeta"], r["wn"], r["scale"], r["delay"], r["noise"], r["alim"], r.get("ff", 0))
        if k in seen: continue
        seen.add(k)
        e = dict(m=r["method"], s=r["sweep"], o=o, **{a: r[a] for a in ("zeta", "scale", "delay", "noise")}, wn=round(r["wn"], 3), alim=r["alim"], ff=r.get("ff", 0.0), g=[round(m(r["goals"]), 3), round(sd(r["goals"]), 3)])
        for a, b in (("held", "h"), ("late2", "l"), ("late1", "l1"), ("heavy", "hv"), ("light", "lt"), ("oracle", "or"), ("err25_mrad", "e25"), ("expert", "ex"), ("val_loss", "vl"), ("l_zeta", "lz"), ("l_wn", "lw"), ("l_scale", "ls")):
            if a in r: e[b] = [round(m(r[a]), 4), round(sd(r[a]), 4)]
        e['v'] = [round(x, 2) for x in r['goals']]; toy.append(e)
if not grad:
    grad = [r for r in map(json.loads, open(R / "toy/extra.jsonl")) if r["method"] == "grad" and r["sweep"] == "zeta"]
grad = [dict(zeta=r["zeta"], impulse=[round(x, 4) for x in r["impulse"][0]], **{k: round(r[k][0], 3) for k in ("in8", "in16", "in32", "in64", "t99")}) for r in grad]


def q(s, meth, o="", **f):
    x = [r for r in toy if r["s"] == s and r["m"] == meth and r["o"] == o and all(abs(r[k] - v) < 1e-6 for k, v in f.items())]
    assert x, (s, meth, o, f)
    return x[0]


F = lambda x: f"{x:.1f}"
V = dict(bc3lo=F(q("zeta", "bc", "demos=3", zeta=.1)["g"][0]), bc3hi=F(q("zeta", "bc", "demos=3", zeta=1.5)["g"][0]),
         mb_lo=F(q("zeta", "mbrl", zeta=.1)["e25"][0]), mb_hi=F(q("zeta", "mbrl", zeta=1.0)["e25"][0]),
         mbd0=F(q("delay", "mbrl", "aware=0", delay=0)["g"][0]), mbd8=F(q("delay", "mbrl", "aware=0", delay=8)["g"][0]), mbd8a=F(q("delay", "mbrl", "aware=1", delay=8)["g"][0]),
         bps_lo=F(q("zeta_alim", "bptt", zeta=.25, alim=6)["g"][0]), ppos_lo=F(q("zeta_alim", "ppo", zeta=.25, alim=6)["g"][0]), bps_hi=F(q("zeta_alim", "bptt", zeta=1.5, alim=6)["g"][0]),
         cap_half=F(q("scale_alim", "bptt", zeta=.7, scale=.025)["g"][0]),
         tr_lo0=F(q("zeta", "bptt", zeta=.1)["g"][0]), tr_lo2=F(q("zeta", "bptt", zeta=.1)["l"][0]), tr_hi0=F(q("zeta", "bptt", zeta=1.5)["g"][0]), tr_hi2=F(q("zeta", "bptt", zeta=1.5)["l"][0]))
V.update(ln0=F(q("start", "bptt", "learn=1", zeta=.7, alim=1e9)["g"][0]), ln2=F(q("start", "bptt", "learn=1", zeta=.7, alim=1e9)["l"][0]),
         ch6=F(q("start", "bptt", "choose=1", zeta=.7, alim=6)["g"][0]), bs6=F(q("start", "bptt", zeta=.7, alim=6)["g"][0]))
t = (H / "template.html").read_text()
data = dict(toy=toy, grad=grad)
parts = {}
if (H / "task.py").exists():
    sys.path.insert(0, str(H)); import task
    parts = task.parts(R, toy, q, data, V)
for k in ("LEAD", "TASK", "TABLES", "SOURCES"): t = t.replace(f"%%{k}%%", parts.get(k, ""))
t = t.replace("%%CHARTS%%", (H / "charts.js").read_text()).replace("%%SCRIPT%%", (H / "script.js").read_text() + parts.get("SCRIPT", "")).replace("%%DATA%%", json.dumps(data, separators=(",", ":")))
for k, v in V.items(): t = t.replace(f"%%{k}%%", v)
left = re.findall(r"%%\w+%%", t); assert not left, left
# maths: rendered here, so that the page is complete without a library
body, rest = t.split("<script>", 1)
tex = [(a, d) for a, d in re.findall(r"(\\\[.+?\\\]|\\\(.+?\\\))()", body, re.S)]
items = [x[0] for x in tex]
js = """const {mathjax}=require('mathjax-full/js/mathjax.js'),{TeX}=require('mathjax-full/js/input/tex.js'),{SVG}=require('mathjax-full/js/output/svg.js'),{liteAdaptor}=require('mathjax-full/js/adaptors/liteAdaptor.js'),{RegisterHTMLHandler}=require('mathjax-full/js/handlers/html.js'),{AllPackages}=require('mathjax-full/js/input/tex/AllPackages.js');
const ad=liteAdaptor();RegisterHTMLHandler(ad);const doc=mathjax.document('',{InputJax:new TeX({packages:AllPackages}),OutputJax:new SVG({fontCache:'none'})});
const I=JSON.parse(require('fs').readFileSync(0,'utf8'));console.log(JSON.stringify(I.map(s=>{const d=s.startsWith('\\\\[');return ad.innerHTML(doc.convert(s.slice(2,-2).trim(),{display:d,em:17,ex:8.5}))})));"""
out = json.loads(subprocess.run(["node", "-e", js], input=json.dumps(items), capture_output=True, text=True, check=True, cwd=os.environ["MJ"]).stdout)
for s, h in zip(items, out):
    h = h.replace("<svg ", '<svg class="mj" aria-label="%s" ' % s[2:-2].strip().replace('"', "").replace("\\", "").replace("<", "&lt;"), 1)
    body = body.replace(s, f'<span class="eq">{h}</span>' if s.startswith("\\[") else h, 1)
Path(sys.argv[1]).write_text(body + "<script>" + rest)
print("written", sys.argv[1], len(body) + len(rest))
