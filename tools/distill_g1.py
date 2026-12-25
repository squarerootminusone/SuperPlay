"""Multi-teacher on-policy DAgger / BC distillation for G1 two-hand play:
distills three specialist actors (ball, bigbox, tool) into one shared generalist MLP actor,
using NablaPO's exact ActorSpec, Muon+muP optimizer, EMA, observation normaliser, and evaluator.

Usage:
  python tools/distill_g1.py \
      --config configs/g1_play.toml \
      --ball RUN_OR_NPZ --bigbox RUN_OR_NPZ --tool RUN_OR_NPZ \
      --out OUT_DIR \
      [--set task.g1_bank='"g1_bank_v4.npz"' ...] \
      [--updates 4000] [--minutes 15] [--kind-weights 1,1,1]

Outputs in OUT_DIR are NablaPO-compatible (config.resolved.toml, policy_spec.json,
ckpt/actor_<u:06d>.npz, ckpt/full_<u:06d>.npz, eval_<proto>.json, log.jsonl, DONE),
so the distilled generalist can be evaluated with tools/eval_checkpoints.py, audited with
tools/g1toolgrip.py / g1handover.py, or fine-tuned with:
  nablapo-train --out OUT_DIR --resume latest --set ...
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def resolve_ckpt(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_file():
        return p
    cks = sorted((p / "ckpt").glob("actor_*.npz"))
    if not cks:
        cks = sorted(p.glob("actor_*.npz"))
    assert cks, f"no actor_*.npz checkpoint found under {p}"
    return cks[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/g1_play.toml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--ball", required=True, help="ball specialist run dir or actor_*.npz")
    ap.add_argument("--bigbox", required=True, help="bigbox specialist run dir or actor_*.npz")
    ap.add_argument("--tool", required=True, help="tool specialist run dir or actor_*.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="configs/eval_p2pchain_2cm_15deg.toml")
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--minutes", type=float, default=0.0, help=">0: wall-clock training budget in minutes")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--rollout", type=int, default=16, help="steps per env per DAgger update")
    ap.add_argument("--buf-windows", type=int, default=4, help="FIFO windows kept in regression buffer")
    ap.add_argument("--reg-steps", type=int, default=8, help="minibatch regression steps per update")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr-floor", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--bc-updates", type=int, default=200, help="pure teacher rollout warmup updates (beta=1)")
    ap.add_argument("--beta-decay", type=int, default=600, help="linear decay updates from beta=1 to beta=0")
    ap.add_argument("--noise", type=float, default=0.03, help="Gaussian rollout noise (action units)")
    ap.add_argument("--kind-weights", default="1,1,1", help="loss weights for ball,bigbox,tool")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-teachers", action="store_true", help="evaluate the 3-teacher oracle upper bound at u=0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from handplay import two_hand_objects as tho
    from nablapo.config import resolve, write_record
    from nablapo.core import checkpoint, critic as critic_mod, ema as ema_mod
    from nablapo.core.schedules import policy_schedule
    from nablapo.core.trainer import actor_optimizer, actor_spec_for, jax_setup
    from nablapo.core.tree import ema_update, select
    from nablapo.core.windows import batched
    from nablapo.eval.runner import load_protocol
    from nablapo.nets import actor as actor_net, critic as critic_net
    from nablapo.policy.spec import write_spec
    from nablapo.tasks import registry

    jax_setup()
    out = Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)

    kw = [float(x) for x in a.kind_weights.split(",")]
    assert len(kw) == 3, "--kind-weights must be 3 floats: ball,bigbox,tool"
    # Map KINDS = ("ball", "bigbox", "bar", "tool") -> [w_ball, w_bigbox, 1.0, w_tool]
    kind_w_arr = jnp.asarray([kw[0], kw[1], 1.0, kw[2]], dtype=jnp.float32)

    resolved = resolve(a.config, a.set)
    cfg = resolved.config
    write_record(resolved, out)

    task = registry.get(cfg.task.family)(cfg.task)
    n = a.envs
    built = task.build({"batch_sizes": (n,)})
    env = built.env
    tables = env.tables()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act_apply, _, _ = actor_net.make(spec)
    assert spec.family == "mlp", f"g1distill expects mlp actor, got {spec.family}"

    # Pool oid -> kind index in tho.KINDS = ("ball", "bigbox", "bar", "tool")
    oid_to_kind = jnp.asarray(env.task.spec.pool["kind"], dtype=jnp.int32)
    i_ball = tho.KINDS.index("ball")
    i_box = tho.KINDS.index("bigbox")
    i_tool = tho.KINDS.index("tool")

    # Load 3 specialist teachers
    tmpl = actor_net.init(jax.random.PRNGKey(0), spec)
    t_paths = {"ball": resolve_ckpt(a.ball), "bigbox": resolve_ckpt(a.bigbox), "tool": resolve_ckpt(a.tool)}
    teachers = {}
    for k, p in t_paths.items():
        arrs, meta = checkpoint.read(p)
        teachers[k] = checkpoint.restore(arrs, "actor", tmpl)
        print(f"loaded teacher {k:6s} from {p} (u={meta.get('update')}, actor={meta.get('actor')})", flush=True)
    t_ball, t_box, t_tool = teachers["ball"], teachers["bigbox"], teachers["tool"]

    # Student actor, EMA, and Muon+muP optimizer (matching NablaPO)
    key = jax.random.PRNGKey(a.seed)
    key, ks, kr = jax.random.split(key, 3)
    student = actor_net.init(ks, spec)
    student_ema = student
    obs_dim = env.obs.hist_dim + env.obs.goal_dim
    cnorm = critic_mod.init_norm(obs_dim)

    S = dataclasses.replace(cfg.learner.schedule, warmup_steps=a.warmup, decay_steps=a.updates,
                            decay_to=a.lr_floor, decay_start=0)
    opt = actor_optimizer(cfg.learner.optim, policy_schedule(S, a.lr, a.reg_steps), eps=cfg.learner.targets.eps)
    opt_st = opt.init(student)

    # Evaluator (reuses the process's single engine model, matching trainer.py)
    proto = load_protocol(a.protocol)
    ev = task.evaluator(proto, {"actor_spec": spec, "env": env})
    eval_file = out / f"eval_{proto['name']}.json"
    eval_res = {"run": out.name, "protocol": proto, "results": {}}
    write_spec(out / "policy_spec.json", task, env, spec)

    bound = float(cfg.learner.targets.action_bound)
    act_scale = env.action_scale
    max_ep = int(cfg.learner.window.max_episode_steps)
    H = a.rollout
    K = a.buf_windows

    def teacher_action(hist, goal, kind):
        ab = act_apply(t_ball, hist, goal)
        ax = act_apply(t_box, hist, goal)
        at = act_apply(t_tool, hist, goal)
        a_t = jnp.where((kind == i_ball)[:, None], ab,
                        jnp.where((kind == i_box)[:, None], ax, at))
        if bound > 0:
            a_t = jnp.clip(a_t, -bound, bound)
        return a_t

    @jax.jit
    def reset_pool(k, tbl):
        return env.bind(tbl).batch_reset(k, n)

    @jax.jit
    def init_state(k, pool_st):
        ages = jax.random.randint(k, (n,), 0, max_ep)
        return env.with_age(pool_st, ages) if hasattr(env, "with_age") else pool_st._replace(ep=ages.astype(pool_st.ep.dtype))

    @jax.jit
    def collect_rollout(stud, state, rpool, key_, tbl, beta):
        f = batched(env, tbl)
        ks = jax.random.split(key_, H)

        def body(s, k):
            k1, k2, k3, k4 = jax.random.split(k, 4)
            hist, goal = f["policy_obs"](s, jax.random.split(k1, n))
            oid = s.ts.aux["oid"].astype(jnp.int32)
            kind = oid_to_kind[oid]
            a_t = teacher_action(hist, goal, kind)
            a_s = act_apply(stud, hist, goal)
            if bound > 0:
                a_s = jnp.clip(a_s, -bound, bound)
            use_t = jax.random.uniform(k2, (n,)) < beta
            a_exec = jnp.where(use_t[:, None], a_t, a_s)
            if a.noise > 0:
                a_exec = a_exec + a.noise * jax.random.normal(k3, a_exec.shape)
                if bound > 0:
                    a_exec = jnp.clip(a_exec, -bound, bound)
            s2 = f["step"](s, a_exec)
            term = f["terminated"](s2)
            done = term | f["truncated"](s2) | (s2.ep >= max_ep)
            # Random cyclic offset into reset pool
            off = jax.random.randint(k4, (), 0, n)
            rst = jax.tree_util.tree_map(lambda x: x[(jnp.arange(n) + off) % n], rpool)
            s_next = select(done, rst, s2, None)
            return s_next, (hist.astype(jnp.bfloat16), goal.astype(jnp.bfloat16), a_t, kind.astype(jnp.int8), term)

        s_end, (h_seq, g_seq, at_seq, k_seq, term_seq) = jax.lax.scan(body, state, ks)
        return s_end, h_seq, g_seq, at_seq, k_seq, jnp.mean(term_seq)

    @jax.jit
    def update_obs_norm(cn, h_seq, g_seq):
        x = jnp.concatenate([h_seq.astype(jnp.float32), g_seq.astype(jnp.float32)], -1).reshape(-1, obs_dim)
        return critic_mod.update_norm(cn, x, 0.01, "count")

    # Ring buffer of K windows of (H, n, ...)
    buf = {
        "hist": jnp.zeros((K, H, n, env.obs.hist_dim), jnp.bfloat16),
        "goal": jnp.zeros((K, H, n, env.obs.goal_dim), jnp.bfloat16),
        "tgt": jnp.zeros((K, H, n, env.action_dim), jnp.float32),
        "kind": jnp.zeros((K, H, n), jnp.int8),
        "count": jnp.int32(0),
    }

    @jax.jit
    def push_and_regress(stud, st_opt, buf_, h_seq, g_seq, at_seq, k_seq, key_):
        j = buf_["count"] % K
        buf_ = {
            "hist": buf_["hist"].at[j].set(h_seq),
            "goal": buf_["goal"].at[j].set(g_seq),
            "tgt": buf_["tgt"].at[j].set(at_seq),
            "kind": buf_["kind"].at[j].set(k_seq),
            "count": buf_["count"] + 1,
        }
        nfill = jnp.minimum(buf_["count"], K)
        tot_rows = nfill * H * n
        h_flat = buf_["hist"].reshape(K * H * n, -1)
        g_flat = buf_["goal"].reshape(K * H * n, -1)
        t_flat = buf_["tgt"].reshape(K * H * n, -1)
        k_flat = buf_["kind"].reshape(K * H * n)

        def loss_fn(p, hb, gb, tb, kb):
            pred = act_apply(p, hb.astype(jnp.float32), gb.astype(jnp.float32))
            err2 = jnp.mean(((pred - tb) * act_scale) ** 2, axis=-1)
            w = kind_w_arr[kb.astype(jnp.int32)]
            loss = jnp.sum(err2 * w) / jnp.maximum(jnp.sum(w), 1e-8)
            # per-kind unweighted MSE for logging
            mb = jnp.sum(jnp.where(kb == i_ball, err2, 0.0)) / jnp.maximum(jnp.sum(kb == i_ball), 1)
            mx = jnp.sum(jnp.where(kb == i_box, err2, 0.0)) / jnp.maximum(jnp.sum(kb == i_box), 1)
            mt = jnp.sum(jnp.where(kb == i_tool, err2, 0.0)) / jnp.maximum(jnp.sum(kb == i_tool), 1)
            return loss, jnp.stack([mb, mx, mt])

        def reg_step(carry, k):
            p, st = carry
            idx = jax.random.randint(k, (a.batch,), 0, tot_rows)
            (lv, kmse), g = jax.value_and_grad(loss_fn, has_aux=True)(p, h_flat[idx], g_flat[idx], t_flat[idx], k_flat[idx])
            upd, st = opt.update(g, st, p)
            p = optax.apply_updates(p, upd)
            return (p, st), (lv, kmse)

        (stud, st_opt), (lvs, kmses) = jax.lax.scan(reg_step, (stud, st_opt), jax.random.split(key_, a.reg_steps))
        return stud, st_opt, buf_, jnp.mean(lvs), jnp.mean(kmses, axis=0)

    j_ema = jax.jit(ema_update)

    # Initial reset pool + short teacher warmup for obs_norm
    rpool = reset_pool(kr, tables)
    state = init_state(jax.random.fold_in(kr, 1), rpool)
    t0 = time.time()
    for w in range(4):
        state, hs, gs, ats, ks_, _ = collect_rollout(student, state, rpool, jax.random.fold_in(kr, 10 + w), tables, jnp.float32(1.0))
        cnorm = update_obs_norm(cnorm, hs, gs)
    student = {**student, "obs_norm": (cnorm[0], cnorm[1])}
    student_ema = {**student_ema, "obs_norm": (cnorm[0], cnorm[1])}
    print(f"compiled & warmed up obs_norm in {time.time() - t0:.1f} s", flush=True)

    def save_actor(it, wall_s):
        checkpoint.save(out / "ckpt" / f"actor_{it:06d}.npz", {"actor": student_ema},
                        {"update": it, "wall_s": wall_s, "env_steps": it * H * n, "actor": "ema"})

    def save_full_for_resume(it, wall_s):
        """Save a NablaPO full checkpoint so nablapo-train --resume latest can fine-tune the distilled policy."""
        L = cfg.learner
        C = L.critic
        import inspect
        crit_out = C.bins if C.loss == "twohot" else 1
        ckw = dict(out_dim=crit_out)
        if "ensemble" in inspect.signature(critic_net.init).parameters:
            ckw["ensemble"] = getattr(C, "ensemble", 1)
        crit = critic_net.init(jax.random.PRNGKey(a.seed + 99), env.obs.critic_dim, C.hidden, C.init, C.norm, C.out_scale,
                               **ckw)
        from nablapo.core.optim.adam import adam
        from nablapo.core.optim.muon import mup_scale
        from nablapo.core.schedules import critic_floor, lr_schedule
        OP, SC = L.optim, L.schedule
        opt_a = actor_optimizer(OP, policy_schedule(SC, OP.lr, 1))
        opt_r = actor_optimizer(OP, policy_schedule(SC, L.targets.lr, L.targets.steps), eps=L.targets.eps)
        opt_c = adam(lr_schedule(SC, OP.lr if C.lr < 0 else C.lr, C.epochs * C.minibatches, critic_floor(SC)),
                     C.b1, C.b2, OP.global_clip if C.grad_clip < 0 else C.grad_clip, 0.0)
        if OP.mup_scale:
            opt_c = optax.chain(opt_c, mup_scale(OP.mup_base, False))
        # Build critic cnorm: first obs_dim dims match student obs_norm; any extra priv dims default to (0, 1)
        # If c_dim > obs_dim, cap cnorm count so privileged dims adapt smoothly instead of freezing under 6e7 count.
        c_dim = env.obs.critic_dim
        cm = jnp.zeros(c_dim).at[:obs_dim].set(cnorm[0][:min(c_dim, obs_dim)])
        cv = jnp.ones(c_dim).at[:obs_dim].set(cnorm[1][:min(c_dim, obs_dim)])
        cnt = jnp.minimum(cnorm[2], jnp.float32(1000.0)) if c_dim > obs_dim else cnorm[2]
        cn_full = (cm, cv, cnt)
        trees = {
            "actor": student_ema,
            "actor_ema": student_ema,
            "critic": crit,
            "cnorm": cn_full,
            "opt_actor": opt_a.init(student_ema),
            "opt_critic": opt_c.init(crit),
            "opt_targets": opt_r.init(student_ema),
            "sampler": {"none": jnp.zeros(())},
        }
        checkpoint.save(out / "ckpt" / f"full_{it:06d}.npz", trees,
                        {"update": 0, "wall_s": 0.0, "env_steps": 0, "n_ema": 0, "distill_updates": it})

    def run_eval(it, wall_s):
        te = time.time()
        rec = ev.evaluate(student_ema)
        dt = time.time() - te
        rec.update(update=it, wall_s=wall_s, actor="ema", seconds=round(dt, 1))
        eval_res["results"][str(it)] = rec
        eval_file.write_text(json.dumps(eval_res))
        print(
            f"[EVAL u={it:5d} wall={wall_s/60:4.1f}m] G={rec.get('goals_per_episode',0):.2f} "
            f"B={rec.get('goals_ball',0):.2f} X={rec.get('goals_bigbox',0):.2f} T={rec.get('goals_tool',0):.2f} "
            f"lB/lX/lT={rec.get('lifted_ball',0):.2f}/{rec.get('lifted_bigbox',0):.2f}/{rec.get('lifted_tool',0):.2f} "
            f"HO={rec.get('handovers_per_tool_episode',0):.3f} ({dt:.1f}s)",
            flush=True,
        )
        return dt

    logf = open(out / "log.jsonl", "a")
    t_start = time.time()
    budget_s = 60.0 * a.minutes if a.minutes > 0 else None
    n_ema = 0
    it = 0
    for it in range(0, a.updates + 1):
        wall_s = time.time() - t_start
        last = (it == a.updates) or (budget_s is not None and wall_s >= budget_s)
        if (it > 0 and it % a.eval_every == 0) or last:
            save_actor(it, wall_s)
            t_start += run_eval(it, wall_s)
        if last:
            break
        t1 = time.time()
        if it < a.bc_updates:
            beta = 1.0
        elif a.beta_decay > 0 and it < a.bc_updates + a.beta_decay:
            beta = 1.0 - (it - a.bc_updates) / float(a.beta_decay)
        else:
            beta = 0.0
        key, k1, k2, k3 = jax.random.split(key, 4)
        if (it + 1) % 16 == 0:
            rpool = reset_pool(k3, tables)
        state, hs, gs, ats, ks_, term_r = collect_rollout(student, state, rpool, k1, tables, jnp.float32(beta))
        cnorm = update_obs_norm(cnorm, hs, gs)
        student = {**student, "obs_norm": (cnorm[0], cnorm[1])}
        student, opt_st, buf, loss, kmse = push_and_regress(student, opt_st, buf, hs, gs, ats, ks_, k2)
        student_ema = j_ema(student_ema, student, jnp.float32(ema_mod.decay_at(cfg.learner.ema, n_ema)))
        student_ema = {**student_ema, "obs_norm": (cnorm[0], cnorm[1])}
        n_ema += 1
        jax.block_until_ready(loss)
        if it % 20 == 0:
            km = [float(x) for x in jax.device_get(kmse)]
            rec = {
                "update": it, "wall_s": round(time.time() - t_start, 2), "update_s": round(time.time() - t1, 4),
                "beta": round(beta, 3), "loss": round(float(loss), 6),
                "mse_ball": round(km[0], 6), "mse_bigbox": round(km[1], 6), "mse_tool": round(km[2], 6),
                "term_rate": round(float(term_r), 5),
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if it % 100 == 0:
                print(json.dumps(rec), flush=True)

    save_full_for_resume(it, time.time() - t_start)
    (out / "DONE").write_text(str(it))
    print(f"DISTILL DONE at u={it} in {(time.time() - t_start)/60:.1f} min -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
