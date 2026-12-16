"""Print the toy sweeps as tables: python show.py DIR SWEEP [SWEEP ...]"""
import json,sys,glob,statistics as st
from collections import defaultdict
m=lambda x:sum(x)/len(x)
R=[json.loads(l) for f in sorted(glob.glob(sys.argv[1]+"/*.jsonl")) for l in open(f)]
AX=("zeta","wn","scale","delay","alim","noise")
for sw in sys.argv[2:]:
    g=defaultdict(dict)
    for r in R:
        if r["sweep"]==sw: g[tuple((k,round(r[k],2)) for k in AX)][(r["method"],tuple(sorted(r["opts"].items())))]=r
    vary=[k for i,k in enumerate(AX) if len({c[i] for c in g})>1]
    cols=sorted({c for v in g.values() for c in v})
    print("\n##",sw); print(" "*26+" ".join(f"{c[0]+','.join(f'{a}{b}' for a,b in c[1]):>22}" for c in cols))
    for c,v in g.items():
        print(f"{str({k:x for k,x in c if k in vary}):26}"+" ".join(f"{m(v[k]['goals']):6.2f}±{st.pstdev(v[k]['goals']):4.2f} "+(f"h{m(v[k]['held']):.2f} l{m(v[k]['late2']):4.1f}" if 'held' in v[k] else f"o{m(v[k]['oracle']):5.1f}     " if 'oracle' in v[k] else " "*10) if k in v else " "*23 for k in cols))
