"""Offline gradient noise scale (B_crit), half-batch cosine, and antithetic K-perturbation diagnostic for P2P.

  python tools/bcrit.py RUN OUT [--updates -1] [--chunk 1024] [--chunks 4] [--min-group 256]
                                [--burn 100] [--clips 3 6 12 0] [--antithetic 2 4]

For a saved checkpoint of RUN, rolls out N = chunk * chunks worlds (in chunk-sized passes to stay within one GPU's
memory) from replay-like states (collector-noisy burn-in of --burn steps), then measures:
  1. For each cotangent clip in --clips (0 = unclipped), using the exact NablaPO window and action-target rule:
       - Unbiased gradient noise scale B_noise (in worlds) = m * V_m / S^2 (McCandlish et al.)
       - Pairwise cosine similarity between disjoint world groups of size m in {min_group, ..., N/2}
     for BOTH the action-target regression gradient dL_reg/dtheta and the direct BPTT gradient dJ/dtheta.
  2. For each K in --antithetic (even, dividing chunk): replicates M = chunk // K start states K times with paired
     antithetic (+eps, -eps) action noise (Common Random Numbers on delays/pushes/goals), measuring:
       - Intra-state noise fraction vs inter-state signal fraction of dJ/da_t at t = 0 (exact shared state) and t = 0..3
       - Pairwise cosine and B_noise of K-antithetic vs K = 1 independent worlds at equal total worlds N.

Outputs JSON summaries to OUT/bcrit_u<update>.json and prints compact summary tables.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def group_stats(grads, base_m):
    """Exact unbiased B_noise (in worlds) and pairwise cosine similarity across group sizes m = base_m * 2^k <= N/2.

    grads: (G, P) float64 array of G disjoint chunk gradients, each averaged over base_m worlds (G a power of 2 >= 2).
    """
    G, _ = grads.shape
    N = G * base_m
    out = {"total_worlds": int(N), "base_m": int(base_m), "groups": {}}
    # Unbiased B_noise from the finest disjoint partition (maximum degrees of freedom G - 1)
    gbar = grads.mean(axis=0)
    diffs = grads - gbar[None]
    vm = float(np.sum(diffs * diffs) / max(G - 1, 1))
    g2 = float(np.dot(gbar, gbar))
    s2 = g2 - vm / G
    out["b_noise_worlds"] = float(base_m * vm / s2) if s2 > 1e-30 else None
    out["signal_norm"] = float(np.sqrt(max(s2, 0.0)))
    out["noise_norm_per_world"] = float(np.sqrt(max(base_m * vm, 0.0)))
    out["snr_at_1024"] = float(1024.0 * s2 / (base_m * vm)) if vm > 1e-30 and s2 > 0 else 0.0

    k = 1
    while base_m * k * 2 <= N:
        m = base_m * k
        ng = G // k
        gm = grads.reshape(ng, k, -1).mean(axis=1)
        nrm = np.linalg.norm(gm, axis=1)
        cos = []
        for i in range(ng):
            for j in range(i + 1, ng):
                d = nrm[i] * nrm[j]
                if d > 1e-30:
                    cos.append(float(np.dot(gm[i], gm[j]) / d))
        gm_bar = gm.mean(axis=0)
        vm_k = float(np.sum((gm - gm_bar[None]) ** 2) / max(ng - 1, 1))
        s2_k = float(np.dot(gm_bar, gm_bar)) - vm_k / ng
        out["groups"][str(m)] = {
            "n_groups": int(ng),
            "cos_mean": float(np.mean(cos)) if cos else None,
            "cos_min": float(np.min(cos)) if cos else None,
            "cos_max": float(np.max(cos)) if cos else None,
            "grad_norm_mean": float(np.mean(nrm)),
            "b_noise_est": float(m * vm_k / s2_k) if s2_k > 1e-30 else None,
        }
        k *= 2
    return out


def intra_inter_stats(g_mk, mask_mk=None):
    """For gradients shaped (..., M, K, nu), decompose variance into intra-state (across K perturbations of the same
    start state) and inter-state (across M distinct states). Returns mean intra-state noise fraction Var_intra / Var_total."""
    # Move leading axes into (T, M, K, nu)
    g = np.asarray(g_mk, np.float64)
    if mask_mk is not None:
        m = np.asarray(mask_mk, bool)
        g = np.where(m[..., None], g, 0.0)
    # Per (t, m), variance across K replicates (unbiased, ddof=1)
    mean_k = g.mean(axis=-2, keepdims=True)
    K = g.shape[-2]
    intra = float(np.sum((g - mean_k) ** 2) / max(g.shape[0] * g.shape[1] * max(K - 1, 1), 1))
    mean_all = mean_k.mean(axis=-3, keepdims=True)
    # Between-state variance of the K-means has E[MS_between] = Var_inter + Var_intra / K
    M = g.shape[-3]
    ms_between = float(np.sum((mean_k - mean_all) ** 2) / max(g.shape[0] * max(M - 1, 1), 1))
    inter = max(ms_between - intra / K, 0.0)
    tot = intra + inter
    return {
        "var_intra": intra,
        "var_inter": inter,
        "intra_frac": float(intra / tot) if tot > 1e-30 else None,
        "target_var_ratio_k_vs_1": float((inter + intra / K) / tot) if tot > 1e-30 else None,
    }


def _fmt(v, fmt=".0f"):
    return "None" if v is None else format(v, fmt)


def _find_checkpoints(run: Path):
    full = sorted((int(p.stem.split("_")[1]), p) for p in (run / "ckpt").glob("full_*.npz"))
    light = sorted((int(p.stem.split("_")[1]), p) for p in (run / "ckpt").glob("actor_*.npz"))
    return dict(full), dict(light)


def _flatten_tree(tree):
    import jax
    import jax.numpy as jnp
    leaves = [x.reshape(-1).astype(jnp.float32) for x in jax.tree_util.tree_leaves(tree)
              if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact)]
    return jnp.concatenate(leaves) if leaves else jnp.zeros((1,), jnp.float32)


def _make_antithetic_rollout(env, wcfg, gamma, actor_fns, critic_apply, g_max, remat_policy, eps, K):
    """Clone of nablapo.core.windows.make_window with paired antithetic (+eps, -eps) action noise across K replicates.

    Worlds [m*K .. (m+1)*K - 1] share the same start state (replicated outside); adjacent pairs (2j, 2j+1) receive exact
    opposite Gaussian perturbations (+z, -z) at every step t.
    """
    import jax
    import jax.numpy as jnp
    from nablapo.core.critic import normalize as _normalize
    from nablapo.core.tree import select
    from nablapo.core.windows import batched, clip_rows_to_median

    assert K >= 2 and K % 2 == 0, f"antithetic K must be even >= 2, got {K}"
    act_apply, _, _ = actor_fns
    horizon = wcfg.horizon
    mem = getattr(env, "mem_dim", 0)
    normalize = lambda nrm, x: _normalize(nrm, x, eps)

    def rollout(actor, critic, cnorm, state, reset_state, key, tables, delta):
        f = batched(env, tables)
        n = jax.tree_util.tree_leaves(state)[0].shape[0]
        assert n % K == 0, f"chunk {n} must be divisible by K={K}"
        signs = jnp.tile(jnp.array([1.0, -1.0], jnp.float32), n // 2)[:, None]

        def body(c, xs):
            k, d = xs
            state, acc, gam, total, surv = c
            hist, goal = f["policy_obs"](state, jax.random.split(k, n))
            a = act_apply(actor, hist, goal)
            if mem:
                a, m2 = a[:, :-mem], a[:, -mem:]
                if wcfg.cot_clip > 0:
                    m2 = clip_rows_to_median(m2, wcfg.cot_clip)
            a_pi = a
            if wcfg.act_noise > 0:
                z = jax.random.normal(jax.random.fold_in(k, 7), (n // 2, a.shape[-1]))
                a = a + wcfg.act_noise * (jnp.repeat(z, 2, axis=0) * signs)
            if wcfg.cot_clip > 0:
                a = clip_rows_to_median(a, wcfg.cot_clip)
            a = a + d
            if mem:
                a = jnp.concatenate([a, m2], -1)
            s2 = f["step"](state, a)
            r, _ = f["reward"](state, s2, a)
            term = f["terminated"](s2)
            trunc = f["truncated"](s2)
            done = term | trunc | (s2.ep >= wcfg.max_episode_steps)
            cob = f["critic_obs"](s2)
            v2 = critic_apply(critic, normalize(cnorm, cob))
            r = jnp.where(jnp.isfinite(r), r, 0.0)
            v2 = jnp.where(jnp.isfinite(v2), v2, 0.0)
            if g_max is not None:
                v2 = jnp.clip(v2, -g_max, g_max)
            acc = acc + gam * surv * r
            gam = gam * gamma
            total = total + jnp.where(done, acc + gam * surv * v2 * (1.0 - term), 0.0)
            if wcfg.mask_after_done:
                surv = jnp.where(done, 0.0, surv)
            acc = jnp.where(done, 0.0, acc)
            gam = jnp.where(done, 1.0, gam)
            s_next = select(done, reset_state, s2, None)
            out = dict(
                hist=jax.lax.stop_gradient(hist).astype(jnp.float32),
                goal=jax.lax.stop_gradient(goal).astype(jnp.float32),
                a_pi=jax.lax.stop_gradient(a_pi),
                done=done,
            )
            return (s_next, acc, gam, total, surv), out

        step_fn = jax.checkpoint(body, policy=remat_policy) if wcfg.remat else body
        init = (state, jnp.zeros(n), jnp.ones(n), jnp.zeros(n), jnp.ones(n))
        (state, acc, gam, total, surv), outs = jax.lax.scan(step_fn, init, (jax.random.split(key, horizon), delta))
        v_h = critic_apply(critic, normalize(cnorm, f["critic_obs"](state)))
        if not wcfg.restart_value:
            v_h = jnp.where(outs["done"][-1], 0.0, v_h)
        if g_max is not None:
            v_h = jnp.clip(v_h, -g_max, g_max)
        total = total + acc + gam * surv * jnp.where(jnp.isfinite(v_h), v_h, 0.0)
        return -jnp.mean(total), outs

    return rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="training run directory (contains config.resolved.toml and ckpt/)")
    ap.add_argument("out", help="output directory for JSON diagnostics")
    ap.add_argument("--updates", type=int, nargs="+", default=[-1], help="checkpoints to probe (-1: latest)")
    ap.add_argument("--chunk", type=int, default=1024, help="worlds per compiled GPU batch (default 1024)")
    ap.add_argument("--chunks", type=int, default=4, help="number of independent chunks (total N = chunk * chunks)")
    ap.add_argument("--min-group", type=int, default=256, help="finest disjoint world group size (must divide chunk)")
    ap.add_argument("--burn", type=int, default=100, help="collector-noisy burn-in steps from reset (0: start at reset)")
    ap.add_argument("--clips", type=float, nargs="+", default=[3.0, 6.0, 12.0, 0.0],
                    help="cot_clip / targets.clip values to sweep (0: unclipped)")
    ap.add_argument("--antithetic", type=int, nargs="*", default=[2, 4],
                    help="even K replicate counts for antithetic CRN test (empty to skip)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-critic", action="store_true", help="skip critic bootstrap (zero critic)")
    args = ap.parse_args()

    assert args.chunk % args.min_group == 0, "chunk must be a multiple of min-group"
    total_groups = (args.chunk // args.min_group) * args.chunks
    assert total_groups >= 2 and (total_groups & (total_groups - 1)) == 0, \
        f"total disjoint groups ({total_groups}) must be a power of 2 >= 2"

    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core import checkpoint, critic as critic_mod
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.core.tree import select
    from nablapo.core.windows import batched, make_window
    from nablapo.nets import actor as actor_net, critic as critic_net
    from nablapo.tasks import registry
    from handplay.task import install_value_grad

    jax_setup()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml").config
    L = cfg.learner
    W, T, C, Kcfg = L.window, L.targets, L.critic, L.collector

    if cfg.task.value_grad != 1.0:
        install_value_grad(float(cfg.task.value_grad))

    task = registry.get(cfg.task.family)(cfg.task)
    built = task.build({"batch_sizes": (args.chunk,)})
    env = built.env
    tables = env.tables()
    spec = actor_spec_for(env, cfg, task.actor_family)
    assert spec.family == "mlp", f"bcrit.py currently supports mlp actors (got {spec.family})"
    act_apply, act_encode, act_decode = actor_net.make(spec)
    crit_apply = critic_net.make(L.actor.precision, C.activation, C.norm)
    g_max = float(env.max_reward * (1 - L.gamma ** W.max_episode_steps) / (1 - L.gamma)) if C.value_bound else None
    remat_policy = built.remat_policy if W.remat else None
    action_scale = jnp.asarray(env.action_scale, jnp.float32)

    full_cks, light_cks = _find_checkpoints(run)
    all_u = sorted(set(full_cks) | set(light_cks))
    assert all_u, f"no checkpoints in {run / 'ckpt'}"

    # Collector-like burn-in to populate diverse in-episode states across N = chunk * chunks worlds
    @jax.jit
    def make_starts(actor, key, tables):
        k0, k1, k2 = jax.random.split(key, 3)
        s = env.bind(tables).batch_reset(k0, args.chunk)
        rpool = env.bind(tables).batch_reset(k1, args.chunk)
        if args.burn <= 0:
            return s, rpool
        f = batched(env, tables)
        noise = float(Kcfg.noise if Kcfg.replay_steps > 0 else W.act_noise)

        def step(st, k):
            ka, kb = jax.random.split(k)
            h, g = f["policy_obs"](st, jax.random.split(ka, args.chunk))
            a = act_apply(actor, h, g) + noise * jax.random.normal(kb, (args.chunk, env.action_dim))
            s2 = f["step"](st, a)
            done = f["terminated"](s2) | f["truncated"](s2) | (s2.ep >= W.max_episode_steps)
            return select(done, rpool, s2, None), None

        s, _ = jax.lax.scan(step, s, jax.random.split(k2, args.burn))
        return s, rpool

    # Helper: given per-step action gradients gd (H, chunk, nu) and recorded obs/a_pi, compute per-sub-group
    # regression gradients and direct-BPTT gradients cleanly without extra physics calls.
    n_sub = args.chunk // args.min_group
    m_sub = args.min_group
    H = W.horizon
    bound = float(T.action_bound)
    delta_rms = float(T.step_rms)

    def make_grad_extractors(kappa):
        @jax.jit
        def extract(actor, gd, hist, goal, a_pi):
            # gd is d(-J)/da_t; ascent direction is -gd (matching core/targets.py)
            g = -gd
            g = jnp.where(jnp.isfinite(g), g, 0.0)
            nrm = jnp.sqrt(jnp.sum(g ** 2, -1))
            live = nrm > 0
            if kappa > 0:
                thr = kappa * jnp.nanmedian(jnp.where(live, nrm, jnp.nan))
                thr = jnp.where(jnp.isfinite(thr), thr, jnp.inf)
                sc = jnp.minimum(1.0, thr / (nrm + 1e-30))
                g = g * sc[..., None]
            else:
                sc = jnp.ones_like(nrm)
            cl_frac = jnp.sum(live & (sc < 1.0)) / jnp.maximum(jnp.sum(live), 1)
            norm_cut = 1.0 - jnp.sum(nrm * sc) / (jnp.sum(nrm) + 1e-30)

            s2 = action_scale ** 2
            ss = jnp.sum(jnp.where(live[..., None], g ** 2 * s2, 0.0))
            cnt = jnp.maximum(jnp.sum(live), 1).astype(g.dtype) * g.shape[-1]
            eta = delta_rms / jnp.sqrt(ss / cnt + 1e-30)
            if bound > 0:
                tgt = jnp.clip(jnp.clip(a_pi, -bound, bound) + eta * g, -bound, bound)
                w_rows = (live | jnp.any(jnp.abs(a_pi) > bound, -1)).astype(jnp.float32)
            else:
                tgt = a_pi + eta * g
                w_rows = live.astype(jnp.float32)

            # Reshape world axis into (n_sub, m_sub) so we get exact disjoint m_sub-world gradients
            def reg_grad_one(hs, gs, ys, ws):
                n_row = hs.shape[0] * hs.shape[1]
                hf = hs.reshape(n_row, hs.shape[-1]).astype(jnp.float32)
                gf = gs.reshape(n_row, gs.shape[-1]).astype(jnp.float32)
                yf = ys.reshape(n_row, ys.shape[-1])
                wf = ws.reshape(n_row)

                def lf(p):
                    err = (act_apply(p, hf, gf) - yf) * action_scale
                    return jnp.sum(wf * jnp.mean(err ** 2, -1)) / jnp.maximum(jnp.sum(wf), 1.0)

                loss, gr = jax.value_and_grad(lf)(actor)
                return _flatten_tree(gr), loss

            def direct_grad_one(hs, gs, g_asc):
                # Chain rule: d(-J)/dtheta = sum_{t,e} (-g_asc_{t,e}) * d(a_pi)/dtheta / m_sub
                n_row = hs.shape[0] * hs.shape[1]
                hf = hs.reshape(n_row, hs.shape[-1]).astype(jnp.float32)
                gf = gs.reshape(n_row, gs.shape[-1]).astype(jnp.float32)
                cot = (-g_asc).reshape(n_row, g_asc.shape[-1]) / float(m_sub)

                def lin(p):
                    return jnp.sum(act_apply(p, hf, gf) * cot)

                return _flatten_tree(jax.grad(lin)(actor))

            # (H, n_sub, m_sub, ...) -> transpose to (n_sub, H, m_sub, ...)
            rs = lambda x: jnp.swapaxes(x.reshape(H, n_sub, m_sub, *x.shape[2:]), 0, 1)
            hs_s, gs_s, ys_s, ws_s, ga_s = rs(hist), rs(goal), rs(tgt), rs(w_rows), rs(g)
            # Scale g_asc back by chunk so direct BPTT matches mean over worlds
            reg_gs, reg_ls = jax.vmap(reg_grad_one)(hs_s, gs_s, ys_s, ws_s)
            dir_gs = jax.vmap(direct_grad_one)(hs_s, gs_s, ga_s * float(args.chunk))
            return reg_gs, dir_gs, jnp.mean(reg_ls), cl_frac, norm_cut, g

        return extract

    # Build compiled window functions per clip value
    win_fns = {}
    ext_fns = {}
    for clip in args.clips:
        wcfg = dataclasses.replace(W, cot_clip=float(clip))
        wfn = make_window(env, wcfg, L.gamma, (act_apply, act_encode, act_decode), crit_apply,
                          g_max=g_max, record_pre=False, record_obs=True, remat_policy=remat_policy,
                          skip=None, eps=C.norm_eps)

        @jax.jit
        def run_win(actor, critic, cnorm, start, rpool, key, tables, _w=wfn):
            (loss, (_, outs)), gd = jax.value_and_grad(_w, argnums=8, has_aux=True)(
                actor, critic, cnorm, start, rpool, key, tables, None,
                jnp.zeros((H, args.chunk, env.action_dim)), None)
            return loss, gd, outs["hist"], outs["goal"], outs["a_pi"]

        win_fns[clip] = run_win
        ext_fns[clip] = make_grad_extractors(float(clip))

    anti_fns = {}
    for K in args.antithetic:
        assert K >= 2 and K % 2 == 0 and args.chunk % K == 0 and args.min_group % K == 0, \
            f"antithetic K={K} must be even and divide both chunk={args.chunk} and min_group={args.min_group}"
        wcfg = dataclasses.replace(W, cot_clip=float(args.clips[0]))
        afn = _make_antithetic_rollout(env, wcfg, L.gamma, (act_apply, act_encode, act_decode),
                                       crit_apply, g_max, remat_policy, C.norm_eps, K)

        @jax.jit
        def run_anti(actor, critic, cnorm, start_m, rpool, key, tables, _a=afn, _K=K):
            rep = lambda x: jnp.repeat(x, _K, axis=0) if (hasattr(x, "ndim") and x.ndim >= 1) else x
            start = jax.tree_util.tree_map(rep, start_m)
            (loss, outs), gd = jax.value_and_grad(_a, argnums=7, has_aux=True)(
                actor, critic, cnorm, start, rpool, key, tables,
                jnp.zeros((H, args.chunk, env.action_dim)))
            return loss, gd, outs["hist"], outs["goal"], outs["a_pi"]

        anti_fns[K] = run_anti

    key0 = jax.random.PRNGKey(args.seed)
    actor_tpl = actor_net.init(jax.random.PRNGKey(0), spec)
    critic_tpl = critic_net.init(jax.random.PRNGKey(1), env.obs.critic_dim, C.hidden, C.init, C.norm, C.out_scale)
    cnorm_tpl = critic_mod.init_norm(env.obs.critic_dim)

    for want in args.updates:
        u = max(all_u) if want < 0 else min(all_u, key=lambda x: abs(x - want))
        t0 = time.time()
        critic = critic_tpl
        cnorm = cnorm_tpl
        critic_src = "zero_init"
        if u in full_cks:
            arr, meta = checkpoint.read(full_cks[u])
            actor = checkpoint.restore(arr, "actor_ema" if "actor_ema" in checkpoint.names(arr) else "actor", actor_tpl)
            if not args.no_critic and "critic" in checkpoint.names(arr):
                critic = checkpoint.restore(arr, "critic", critic_tpl)
                cnorm = checkpoint.restore(arr, "cnorm", cnorm_tpl)
                critic_src = f"full_{u:06d}"
        else:
            arr, meta = checkpoint.read(light_cks[u])
            actor = checkpoint.restore(arr, "actor", actor_tpl)
            # Fall back to nearest full checkpoint for critic/cnorm if available and requested
            if not args.no_critic and full_cks:
                uf = min(full_cks, key=lambda x: abs(x - u))
                farr, _ = checkpoint.read(full_cks[uf])
                critic = checkpoint.restore(farr, "critic", critic_tpl)
                cnorm = checkpoint.restore(farr, "cnorm", cnorm_tpl)
                critic_src = f"nearest_full_{uf:06d}"

        # Generate identical start states across chunks so all clip values compare on the exact same states
        starts_list = []
        for ci in range(args.chunks):
            st, rp = make_starts(actor, jax.random.fold_in(key0, 1000 * ci + 1), tables)
            starts_list.append((st, rp))

        report = {
            "run": run.name,
            "update": int(u),
            "critic_source": critic_src,
            "value_grad": float(cfg.task.value_grad),
            "horizon": int(H),
            "chunk": int(args.chunk),
            "chunks": int(args.chunks),
            "total_worlds": int(args.chunk * args.chunks),
            "burn_steps": int(args.burn),
            "clips": {},
            "antithetic": {},
        }

        for clip in args.clips:
            reg_all, dir_all = [], []
            cl_fracs, norm_cuts, reg_losses = [], [], []
            for ci, (st, rp) in enumerate(starts_list):
                _, gd, hist, goal, a_pi = win_fns[clip](
                    actor, critic, cnorm, st, rp, jax.random.fold_in(key0, 2000 + ci), tables)
                rg, dg, rl, cf, nc, _ = ext_fns[clip](actor, gd, hist, goal, a_pi)
                reg_all.append(np.asarray(jax.device_get(rg), np.float64))
                dir_all.append(np.asarray(jax.device_get(dg), np.float64))
                cl_fracs.append(float(cf))
                norm_cuts.append(float(nc))
                reg_losses.append(float(rl))
            reg_mat = np.concatenate(reg_all, axis=0)
            dir_mat = np.concatenate(dir_all, axis=0)
            rec = {
                "clip": float(clip),
                "clip_row_frac": float(np.mean(cl_fracs)),
                "clip_norm_removed": float(np.mean(norm_cuts)),
                "reg_loss_over_delta2": float(np.mean(reg_losses) / max(delta_rms ** 2, 1e-30)),
                "targets_reg": group_stats(reg_mat, args.min_group),
                "direct_bptt": group_stats(dir_mat, args.min_group),
            }
            report["clips"][str(clip)] = rec
            g1024_r = rec["targets_reg"]["groups"].get("1024", {}).get("cos_mean")
            g1024_d = rec["direct_bptt"]["groups"].get("1024", {}).get("cos_mean")
            print(f"[u={u} clip={clip:g}] row_clip={rec['clip_row_frac']:.2f} norm_cut={rec['clip_norm_removed']:.2f} | "
                  f"REG B_noise={_fmt(rec['targets_reg']['b_noise_worlds'])} cos@1024={_fmt(g1024_r, '.3f')} | "
                  f"BPTT B_noise={_fmt(rec['direct_bptt']['b_noise_worlds'])} cos@1024={_fmt(g1024_d, '.3f')}", flush=True)

        # Antithetic K-perturbation test (same total worlds N, M = chunk // K unique states per chunk)
        base_clip = float(args.clips[0])
        for K in args.antithetic:
            M = args.chunk // K
            reg_all, reg_avg_all = [], []
            intra0_list, intra4_list = [], []
            for ci, (st, rp) in enumerate(starts_list):
                st_m = jax.tree_util.tree_map(lambda x: x[:M], st)
                _, gd, hist, goal, a_pi = anti_fns[K](
                    actor, critic, cnorm, st_m, rp, jax.random.fold_in(key0, 3000 + 100 * K + ci), tables)
                rg, _, _, _, _, g_clipped = ext_fns[base_clip](actor, gd, hist, goal, a_pi)
                reg_all.append(np.asarray(jax.device_get(rg), np.float64))

                # Also test pre-clip averaging of raw dJ/da_0 across the K replicates (exact same state s_0)
                gd_fin = jnp.where(jnp.isfinite(gd[:1]), gd[:1], 0.0).reshape(1, M, K, env.action_dim)
                gd0_avg = jnp.repeat(jnp.mean(gd_fin, axis=2, keepdims=True), K, axis=2).reshape(1, args.chunk, env.action_dim)
                gd_avg0 = jnp.concatenate([gd0_avg, gd[1:]], axis=0)
                rg_avg, _, _, _, _, _ = ext_fns[base_clip](actor, gd_avg0, hist, goal, a_pi)
                reg_avg_all.append(np.asarray(jax.device_get(rg_avg), np.float64))

                g_np = np.asarray(jax.device_get(g_clipped.reshape(H, M, K, env.action_dim)), np.float64)
                intra0_list.append(intra_inter_stats(g_np[:1]))
                intra4_list.append(intra_inter_stats(g_np[:min(4, H)]))

            reg_mat = np.concatenate(reg_all, axis=0)
            reg_avg_mat = np.concatenate(reg_avg_all, axis=0)
            arec = {
                "K": int(K),
                "clip": base_clip,
                "t0_intra_frac": float(np.mean([x["intra_frac"] for x in intra0_list if x["intra_frac"] is not None])),
                "t0_target_var_ratio": float(np.mean([x["target_var_ratio_k_vs_1"] for x in intra0_list if x["target_var_ratio_k_vs_1"] is not None])),
                "t0_3_intra_frac": float(np.mean([x["intra_frac"] for x in intra4_list if x["intra_frac"] is not None])),
                "targets_reg_paired": group_stats(reg_mat, args.min_group),
                "targets_reg_t0_avg": group_stats(reg_avg_mat, args.min_group),
            }
            report["antithetic"][str(K)] = arec
            c_pair = arec["targets_reg_paired"]["groups"].get("1024", {}).get("cos_mean")
            print(f"[u={u} anti K={K} clip={base_clip:g}] t0_intra_noise={arec['t0_intra_frac']:.2f} "
                  f"var_ratio={arec['t0_target_var_ratio']:.2f} | "
                  f"REG_paired B_noise={_fmt(arec['targets_reg_paired']['b_noise_worlds'])} cos@1024={_fmt(c_pair, '.3f')}", flush=True)

        report["seconds"] = round(time.time() - t0, 1)
        out_f = out / f"bcrit_u{u}.json"
        out_f.write_text(json.dumps(report, indent=2))
        print(f"WROTE {out_f} ({report['seconds']} s)", flush=True)

    print("BCRIT_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
