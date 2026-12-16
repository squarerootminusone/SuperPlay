"""How accurately can a contact switch of the object be dated inside a substep? A benchmark against fine re-simulation.

  python tools/ctime.py RUN OUT [--envs 128] [--t0 40] [--steps 8] [--truth 256] [--fine 2 4 8 16] [--set task.x=y]

States come from RUN's last policy (as tools/swcheck.py): rolled out from the table to control step t0, then STEPS
more control steps, substep by substep (one engine call per substep, bitwise the training's step). At every substep
start the contacts of the object that started or ended since the previous start are found (as the switch-time term
does), and each switch is dated inside the previous substep [-h, 0] by:

  mid        the middle of the substep, -h/2 (no information)
  lin        the carried-point gap at the two starts, its straight line (task.jump=1)
  cub        the carried-point gap at the last four starts, its cubic (task.jump=3)
  loc        the gap's exact second-order Taylor at the contact's own table time, along the motion with the substep's
             velocity and acceleration (task.jump_local)
  loc0       loc without the acceleration (the straight path of the discrete step)
  fineR      the substep re-simulated in R steps of h/R from its start: the middle of the first fine step whose start
             has the new pattern (task.jump_fine=R)
  fineR+lin  as fineR, then the carried-point gap at the two fine starts around the switch, its straight line

Truth: fine re-simulation with --truth steps (the middle of the fine step, error at most h / (2 truth)). A switch the
truth run does not have inside the substep is counted apart (no time). Also counted: object contacts that the truth run
has at some fine start but neither coarse start has (contact episodes shorter than a substep, which the coarse
simulation never sees).

Writes OUT/ctime_<tag>.npz (one row per switch) and prints one JSON summary line: per predictor the median and 90th
percentile of |t - t_true| / h and the share within h/10, overall and split by started/ended, by floor/hand contact
and by the gap's rate (grazing: |rate| below 0.02 m/s).
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--t0", type=int, default=40)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--truth", type=int, default=256)
    ap.add_argument("--fine", type=int, nargs="*", default=[2, 4, 8, 16])
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="cube180")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor
    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = dataclasses.replace(cfg.task, jump=3, jump_local=True)
    for kv in a.set:
        k, v = kv.split("=", 1)
        k = k[5:]
        cur = getattr(tcfg, k)
        tcfg = dataclasses.replace(tcfg, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    arrays, _ = checkpoint.read(cks[max(cks)])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk, n = env.task, a.envs
    noise = float(cfg.learner.window.act_noise)
    key = jax.random.PRNGKey(a.seed)
    sg = jax.lax.stop_gradient

    def policy(s, k):
        o, g = env.policy_obs(s)
        uu = act(actor, o, g)
        return uu + noise * jax.random.normal(k, uu.shape)

    @jax.jit
    def advance(s, k):
        def body(s, kk):
            return env.batch_step(s, policy(s, kk)), None
        return jax.lax.scan(body, s, jax.random.split(k, a.t0))[0]

    jc = tk._jconsts()
    npair, ob = jc["npair"], jc["ob"]
    b1a, b2a = jnp.asarray(jc["b1"]), jnp.asarray(jc["b2"])
    h = float(tk.model.opt.timestep)
    match = float(tcfg.jump_match)
    com = jnp.zeros((n, tk._com_words), jnp.float32)
    one = jnp.ones((n,), jnp.float32)

    def matched(A, Bt):
        same = (A["pair"][:, :, None] == Bt["pair"][:, None, :]) & (Bt["pair"][:, None, :] >= 0)
        d = jnp.sqrt(jnp.sum((A["pos"][:, :, None, :] - Bt["pos"][:, None, :, :]) ** 2, -1))
        return jnp.any(same & (d < match), -1)

    def frames(q):
        F = tk.kin.fk(tk.o, q)
        return F.xpos, F.xmat

    def take(Xs, Rs, b):
        return jnp.take_along_axis(Xs, b[..., None], 1), jnp.take_along_axis(Rs, b[..., None, None], 1)

    def resim(q, v, w, ctl, R):
        """Tables at -h + j h / R, j = 0..R, and the fine positions there, from the substep's start."""
        tabs, qs = [], []
        for j in range(R + 1):
            qs.append(q)
            q2, v2, w2, c = tk._one(q, v, w, ctl, one / R, com)
            tabs.append(c)
            q, v, w = q2, v2, w2
        return tabs, qs

    def bisect(fn, lo, hi):
        flo, fhi = fn(lo), fn(hi)
        br = jnp.sign(flo) != jnp.sign(fhi)

        def body(_, c):
            lo, hi, flo = c
            mid = 0.5 * (lo + hi)
            fm = fn(mid)
            left = jnp.sign(fm) == jnp.sign(flo)
            return jnp.where(left, mid, lo), jnp.where(left, hi, mid), jnp.where(left, fm, flo)
        lo, hi, _ = jax.lax.fori_loop(0, 40, body, (lo, hi, flo))
        return 0.5 * (lo + hi), br

    @jax.jit
    def evaluate(qh, vm1, v0, wm1, ctlm1, prev, now):
        """qh: positions at the starts 0, -h, -2h, -3h. Returns per-slot arrays (B, M) for both kinds of switch."""
        q0, qm1 = qh[0], qh[1]
        Fr = [frames(x) for x in qh]
        acc = (v0 - vm1) / h
        truth_tabs, truth_qs = resim(qm1, vm1, wm1, ctlm1, a.truth)
        fines = {R: resim(qm1, vm1, wm1, ctlm1, R) for R in a.fine}
        res = {}
        for name, con, other, ref, started in (("s", now, prev, 0, True), ("e", prev, now, 1, False)):
            valid = con["pair"] >= 0
            ev = valid & ~matched(con, other)
            pr = jnp.where(valid, con["pair"], npair)
            b1, b2 = b1a[pr], b2a[pr]
            ev = ev & ((b1 == ob) | (b2 == ob)) & (pr < npair)
            v3 = valid[..., None]
            x, nn = jnp.where(v3, con["pos"], 0.0), jnp.where(v3, con["normal"], 0.0)
            d = jnp.where(valid, con["dist"], 1.0)
            ok = jnp.isfinite(d) & jnp.all(jnp.isfinite(x) & jnp.isfinite(nn), -1)
            x, nn, d = jnp.where(ok[..., None], x, 0.0), jnp.where(ok[..., None], nn, 0.0), jnp.where(ok, d, 1.0)
            ev = ev & ok
            (X1r, R1r), (X2r, R2r) = take(*Fr[ref], b1), take(*Fr[ref], b2)
            m1 = jnp.einsum("bcji,bcj->bci", R1r, x - X1r)
            m2 = jnp.einsum("bcji,bcj->bci", R2r, x - X2r)
            P1r, P2r = X1r + jnp.einsum("bcij,bcj->bci", R1r, m1), X2r + jnp.einsum("bcij,bcj->bci", R2r, m2)

            def gap_at(Xs, Rs):
                (X1, R1), (X2, R2) = take(Xs, Rs, b1), take(Xs, Rs, b2)
                P1, P2 = X1 + jnp.einsum("bcij,bcj->bci", R1, m1), X2 + jnp.einsum("bcij,bcj->bci", R2, m2)
                return d + jnp.sum(nn * ((P2 - P2r) - (P1 - P1r)), -1)
            g = [gap_at(*Fr[k]) for k in range(4)]                       # at 0, -h, -2h, -3h
            lo, hi = jnp.full_like(d, -h), jnp.zeros_like(d)
            t = {"mid": jnp.full_like(d, -0.5 * h)}
            br = {}
            # lin: straight line through (-h, g1), (0, g0)
            t["lin"], br["lin"] = bisect(lambda tt: g[0] + (g[0] - g[1]) * tt / h, lo, hi)
            tau = [0.0, -h, -2 * h, -3 * h]

            def cubic(tt):
                o = 0.0
                for k in range(4):
                    L = 1.0
                    for i in range(4):
                        if i != k:
                            L = L * (tt - tau[i]) / (tau[k] - tau[i])
                    o = o + g[k] * L
                return o
            t["cub"], br["cub"] = bisect(cubic, lo, hi)
            qa, tr = (q0, 0.0) if started else (qm1, -h)
            for nm, ac in (("loc", acc), ("loc0", jnp.zeros_like(acc))):
                def G(s):
                    return gap_at(*frames(tk._integrate(qa, v0 * s + 0.5 * ac * (s * s))))

                def dG(s):
                    return jax.jvp(G, (s,), (jnp.ones_like(s),))[1]
                s0 = jnp.zeros((), jnp.float32)
                c0 = G(s0)
                c1, c2 = jax.jvp(dG, (s0,), (jnp.ones_like(s0),))
                t[nm], br[nm] = bisect(lambda tt: c0 + c1 * (tt - tr) + 0.5 * c2 * (tt - tr) ** 2, lo, hi)
                if nm == "loc":
                    rate = c1
            # fine re-simulations
            def first_switch(tabs):
                R = len(tabs) - 1
                P = jnp.stack([matched(con, tabs[j]) for j in range(1, R + 1)])
                hit = P if started else ~P
                return jnp.argmax(hit, 0) + 1, jnp.any(hit, 0), R

            jT, fT, RT = first_switch(truth_tabs)
            t_true = -h + (jT - 0.5) * (h / RT)
            for R, (tabs, qs) in fines.items():
                j, fnd, _ = first_switch(tabs)
                t[f"fine{R}"] = jnp.where(fnd, -h + (j - 0.5) * (h / R), -0.5 * h)
                br[f"fine{R}"] = fnd
                # carried-point gap at the fine starts j-1 and j: its straight line inside that fine step
                gq = jnp.stack([gap_at(*frames(qq)) for qq in qs])                      # (R+1, B, M)
                ga = jnp.take_along_axis(gq, (j - 1)[None], 0)[0]
                gb = jnp.take_along_axis(gq, j[None], 0)[0]
                ta = -h + (j - 1) * (h / R)
                den = jnp.where(jnp.abs(ga - gb) > 1e-12, ga - gb, 1e-12)
                tl = jnp.clip(ta + ga / den * (h / R), ta, ta + h / R)
                t[f"fine{R}+lin"] = jnp.where(fnd & (jnp.sign(ga) != jnp.sign(gb)), tl, t[f"fine{R}"])
                br[f"fine{R}+lin"] = fnd
            other_body = jnp.where(b1 == ob, b2, b1)
            res[name] = dict(ev=ev, found=fT, t_true=t_true, rate=rate, floor=(other_body == 0), pair=pr,
                             **{f"t_{k}": v for k, v in t.items()}, **{f"br_{k}": v for k, v in br.items()})
        # object contacts in the truth run that neither coarse start has
        tr_new = []
        for tab in truth_tabs[1:-1]:
            valid = tab["pair"] >= 0
            pr = jnp.where(valid, tab["pair"], npair)
            objp = ((b1a[pr] == ob) | (b2a[pr] == ob)) & (pr < npair) & valid
            tr_new.append(jnp.sum(objp & ~matched(tab, prev) & ~matched(tab, now), -1))
        res["transient"] = jnp.max(jnp.stack(tr_new), 0)
        return res

    s0 = env.batch_reset(jax.random.fold_in(key, 1), n)
    s = advance(s0, jax.random.fold_in(key, 2))
    ts = s.ts
    q, v, w = ts.qpos, ts.qvel, ts.warm
    qh = [q] * 4
    vm1, wm1, ctlm1 = v, w, None
    tab_prev = None
    rows = {"s": [], "e": []}
    transient, chain_same = [], []
    keys = jax.random.split(jax.random.fold_in(key, 3), a.steps)
    for st in range(a.steps):
        u = policy(s, keys[st])
        tgt = tk.targets(s.ts, u)
        for j in range(tk.n_sub * tk.refine):
            q2, v2, w2, con = tk._one(q, v, w, tgt, one, com)     # con: the table at q (this start)
            con = {kk: con[kk] for kk in ("pair", "pos", "normal", "dist", "force")}
            if tab_prev is not None and ctlm1 is not None:
                r = evaluate(jnp.stack([q] + qh[:3]), vm1, v, wm1, ctlm1, tab_prev, con)
                for k in ("s", "e"):
                    rows[k].append({kk: np.asarray(vv) for kk, vv in r[k].items()})
                transient.append(np.asarray(r["transient"]))
            qh = [q] + qh[:3]
            vm1, wm1, ctlm1, tab_prev = v, w, tgt, con
            q, v, w = q2, v2, w2
        s = env.batch_step(s, u)
        same = np.all(np.abs(np.asarray(s.ts.qpos) - np.asarray(q)) < 1e-5, -1)
        chain_same.append(float(same.mean()))
        q, v, w = s.ts.qpos, s.ts.qvel, s.ts.warm                 # follow the env (resets) from here

    def cat(k):
        return {kk: np.concatenate([rr[kk][rr["ev"]] for rr in rows[k]]) for kk in rows[k][0]}
    S, E = cat("s"), cat("e")
    allr = {k: np.concatenate([S[k], E[k]]) for k in S}
    allr["started"] = np.concatenate([np.ones(len(S["ev"]), bool), np.zeros(len(E["ev"]), bool)])
    preds = [k[2:] for k in allr if k.startswith("t_") and k != "t_true"]
    found = allr["found"]

    def summ(mask):
        m = mask & found
        o = dict(n=int(m.sum()))
        for p in preds:
            e = np.abs(allr[f"t_{p}"][m] - allr["t_true"][m]) / h
            if len(e):
                o[p] = dict(med=round(float(np.median(e)), 4), p90=round(float(np.percentile(e, 90)), 4),
                            within10=round(float(np.mean(e < 0.1)), 3))
        return o
    graze = np.abs(allr["rate"]) < 0.02
    summary = dict(run=run.name, tag=a.tag, envs=n, steps=a.steps, truth=a.truth, h=h,
                   chain_same_as_env=round(float(np.mean(chain_same)), 4), switches=int(len(found)), truth_has_switch=round(float(found.mean()), 3),
                   transient_per_substep=round(float(np.mean(np.concatenate(transient))), 4),
                   transient_share_substeps=round(float(np.mean(np.concatenate(transient) > 0)), 4),
                   all=summ(np.ones_like(found)), started=summ(allr["started"]), ended=summ(~allr["started"]),
                   floor=summ(allr["floor"]), hand=summ(~allr["floor"]), grazing=summ(graze), steep=summ(~graze))
    np.savez_compressed(out / f"ctime_{a.tag}.npz", **allr)
    print(json.dumps(summary), flush=True)
    print("CTIME_OK", flush=True)


if __name__ == "__main__":
    main()
