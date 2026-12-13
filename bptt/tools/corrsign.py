"""Does a gradient term point the right way? For swcheck results of the plain gradient (BASE) and of a variant (VAR)
on the same run and perturbations: the correction dg = g_var - g_base and the residual r = slope - g_base, the slope
being the least-squares slope of the measured return over each range. Prints, per range, the share of environments
where dg has the sign of r (environments where dg is not zero), and the median relative error of g_base and g_var in
the top 10% of |dg|.

  python tools/corrsign.py OUT/swcheck_plain.npz OUT/swcheck_exact.npz
"""
import json
import sys

import numpy as np

b, v = np.load(sys.argv[1]), np.load(sys.argv[2])
gb, gv = b["g"], v["g"]
out = {}
for k in b.files:
    if not k.startswith("fit_"):
        continue
    s, fit = k[4:], b[k]
    dg, r = gv - gb, fit - gb
    ok = np.isfinite(dg) & np.isfinite(r) & (np.abs(dg) > 1e-9 * np.maximum(1.0, np.abs(gb)))
    row = dict(nonzero=int(ok.sum()), sign_agree=float(np.mean(np.sign(dg[ok]) == np.sign(r[ok]))) if ok.any() else None)
    if ok.sum() >= 10:
        top = ok & (np.abs(dg) >= np.percentile(np.abs(dg[ok]), 90))
        rel = lambda g: float(np.median(np.abs(g[top] - fit[top]) / np.maximum(np.abs(fit[top]), 1e-12)))
        row.update(top10_err_base=rel(gb), top10_err_var=rel(gv))
    out[s] = row
print(json.dumps(dict(base=sys.argv[1].rsplit("/", 1)[-1], var=sys.argv[2].rsplit("/", 1)[-1], ranges=out)))
