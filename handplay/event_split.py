"""Adaptive contact-pattern refinement and differentiable event-split substeps for HandTask."""
import jax
import jax.numpy as jnp
import numpy as np

from .so3 import F32, mtv, mv, quat_exp, quat_mul


class EventSplitMixin:
    """Mixin implementing adaptive substep refinement and event-split contact stepping on HandTask."""

    def _adaptive(self, q, v, w, ctrl, R, com):
        """One substep as one step and as R steps of a R-th of its length; the R steps are kept in the worlds where the
        contact pattern changes at one of their starts (a contact starts or ends inside the substep). Returns the
        state, the last contact table, the table at the substep's start and the refined worlds (B,)."""
        B = q.shape[0]
        one = jnp.ones((B,), F32)
        qc, vc, wc, cc = self._one(q, v, w, ctrl, one, com)
        p0 = self._pattern(cc)
        qr, vr, wr, changed = q, v, w, jnp.zeros((B,), bool)
        for r in range(R):
            qr, vr, wr, cr = self._one(qr, vr, wr, ctrl, one / R, com)
            if r:
                changed = changed | jnp.any(self._pattern(cr) != p0, -1)

        def sel(x, y):
            return jnp.where(changed.reshape((B,) + (1,) * (x.ndim - 1)), x, y)
        return sel(qr, qc), sel(vr, vc), sel(wr, wc), {k: sel(cr[k], cc[k]) for k in cc}, cc, changed

    def _jconsts(self):
        if getattr(self, "_jc", None) is None:
            import mujoco
            from nablaengine.envs.dmc import _pair_bodies
            m0, c = self.original, self.spec.consts(self)
            ob = int(c["L"]["obj_body"])
            b1, b2 = _pair_bodies(self)
            Ri = np.zeros(9)
            mujoco.mju_quat2Mat(Ri, np.asarray(m0.body_iquat[ob], np.float64))
            Ri = Ri.reshape(3, 3)
            inertia = Ri @ np.diag(np.asarray(m0.body_inertia[ob], np.float64)) @ Ri.T
            self._jc = dict(ob=ob, b1=np.maximum(b1, 0), b2=np.maximum(b2, 0), Iinv=np.linalg.inv(inertia).astype(np.float32),
                            ipos=np.asarray(m0.body_ipos[ob], np.float32), mass=float(m0.body_mass[ob]),
                            ov=int(c["L"]["obj_v"]), npair=int(self.model.npair))
            # jump_exact: k/b of each pair's soft constraint (MuJoCo: b = 2/(dmax tc), k = d(r)/(dmax^2 tc^2 zeta^2),
            # so k/b = d / (2 dmax tc zeta^2); d(r) taken at the end of the solimp width, i.e. dmax), and the slot past
            # the last pair for unused table rows
            pm = self.model                            # the engine's model, whose contacts are explicit pairs
            tc, zeta = np.asarray(pm.pair_solref[:, 0], np.float64), np.asarray(pm.pair_solref[:, 1], np.float64)
            assert (tc > 0).all() and (zeta > 0).all(), "jump_exact: the standard solref form only"
            kb = 1.0 / (2.0 * tc * zeta ** 2)
            self._jc["kb"] = np.append(kb, 0.0).astype(np.float32)
        return self._jc

    def _integrate(self, q, dq):
        """q (B, nq) moved by the tangent dq (B, nv): slide and hinge joints add, free joints add the world linear part
        and turn the quaternion by the body-frame rotation vector (as mj_integratePos)."""
        if getattr(self, "_jmap", None) is None:
            m0 = self.original
            sq, sd, free = [], [], []
            for j in range(m0.njnt):
                ty, qa, da = int(m0.jnt_type[j]), int(m0.jnt_qposadr[j]), int(m0.jnt_dofadr[j])
                assert ty in (0, 2, 3), "jump_local: free, slide and hinge joints only"
                if ty == 0:
                    free.append((qa, da))
                else:
                    sq.append(qa)
                    sd.append(da)
            self._jmap = (np.asarray(sq, np.int32), np.asarray(sd, np.int32), free)
        sq, sd, free = self._jmap
        q = q.at[:, sq].add(dq[:, sd])
        for qa, da in free:
            q = q.at[:, qa:qa + 3].add(dq[:, da:da + 3])
            q = q.at[:, qa + 3:qa + 7].set(quat_mul(q[:, qa + 3:qa + 7], quat_exp(dq[:, da + 3:da + 6])))
        return q

    def _jump(self, X, Rm, now, prev, h, K, mot=None, fine=None):
        """The switch-time term at the start of a substep: zero in value, its gradient that of moving each contact
        switch of the object in time. X, Rm: body positions (B, nb, 3) and rotations (B, nb, 3, 3) at the substep's
        start and the K before it (differentiable); now, prev: the contact tables there and one substep earlier. A
        contact of now without a match in prev started between the two starts, one of prev without a match in now
        ended there. Its gap over the K+1 starts (the contact point carried with both bodies) gives a polynomial of
        degree K whose root t* in [-h, 0] dates the switch; t* is differentiated implicitly (dt* = -dg / g'(t*), |g'|
        at least jump_vmin). Started contacts act for -t* longer, ended ones for h + t* shorter than the discrete step
        has them: the term is (that time - its value) times the contact force's rate of change of the object's
        velocity (linear, and angular in the object's frame). Returns (dv, dw), each (B, 3)."""
        jc, cfg = self._jconsts(), self.spec.cfg
        sg = jax.lax.stop_gradient
        npair, ob = jc["npair"], jc["ob"]
        b1a, b2a = jnp.asarray(jc["b1"]), jnp.asarray(jc["b2"])
        tau = [-k * h for k in range(max(K, 1) + 1)]

        def lag(t, g):                                 # the polynomial through (tau_k, g_k) at t
            out = 0.0
            for k in range(K + 1):
                L = 1.0
                for i in range(K + 1):
                    if i != k:
                        L = L * (t - tau[i]) / (tau[k] - tau[i])
                out = out + g[k] * L
            return out

        def matched(a, b):
            same = (a["pair"][:, :, None] == b["pair"][:, None, :]) & (b["pair"][:, None, :] >= 0)
            d = jnp.sqrt(jnp.sum((a["pos"][:, :, None, :] - b["pos"][:, None, :, :]) ** 2, -1))
            return jnp.any(same & (d < cfg.jump_match), -1)

        dv = jnp.zeros((X[0].shape[0], 3), F32)
        dw = jnp.zeros_like(dv)
        for con, other, ref, started in ((now, prev, 0, True), (prev, now, 1, False)):
            if (cfg.jump_onset or cfg.jump_exact) and not started:
                continue
            valid = con["pair"] >= 0
            ev = valid & ~matched(con, other)
            pr = jnp.where(valid, con["pair"], npair)
            b1, b2 = b1a[pr], b2a[pr]
            ev = ev & ((b1 == ob) | (b2 == ob)) & (pr < npair)
            # the table's unused slots hold arbitrary numbers: replaced before any arithmetic, since a NaN in the branch
            # jnp.where drops still turns its gradient into NaN
            v3 = valid[..., None]
            x, n = jnp.where(v3, con["pos"], 0.0), jnp.where(v3, con["normal"], 0.0)
            d, f = jnp.where(valid, con["dist"], 1.0), jnp.where(v3, con["force"], 0.0)
            ok = jnp.isfinite(d) & jnp.all(jnp.isfinite(x) & jnp.isfinite(n) & jnp.isfinite(f), -1)
            x, n = jnp.where(ok[..., None], x, 0.0), jnp.where(ok[..., None], n, 0.0)
            d, f = jnp.where(ok, d, 1.0), jnp.where(ok[..., None], f, 0.0)
            ev = ev & ok
            f_det, f_fine = f, jnp.zeros_like(f)

            def at(k, b):
                Xb = jnp.take_along_axis(X[k], b[..., None], 1)
                Rb = jnp.take_along_axis(Rm[k], b[..., None, None], 1)
                return Xb, Rb
            if mot is None:
                X1r, R1r = at(ref, b1)
                X2r, R2r = at(ref, b2)
                m1 = mtv(sg(R1r), sg(x - X1r))      # the contact point on each body
                m2 = mtv(sg(R2r), sg(x - X2r))
                P1r = sg(X1r + mv(R1r, m1))
                P2r = sg(X2r + mv(R2r, m2))
                g = []
                for k in range(K + 1):
                    X1, R1 = at(k, b1)
                    X2, R2 = at(k, b2)
                    P1, P2 = X1 + mv(R1, m1), X2 + mv(R2, m2)
                    g.append(d + jnp.sum(n * ((P2 - P2r) - (P1 - P1r)), -1))
                gv = [sg(x_) for x_ in g]

                def fn(t, c):
                    return lag(t, c)
                cg, cs = g, gv
            else:
                # the local model: the same carried-point gap, as a function of time along the motion from this
                # table's start (q there, the substep's velocity v0 and acceleration a), and its exact value, first
                # and second time derivative there (forward-mode through forward kinematics); all three keep their
                # gradient to the state
                q0, qm1, v0, acc = mot
                qa, va, tr = (q0, v0, 0.0) if started else (qm1, v0 - acc * h, -h)

                def frames(s):
                    F = self.kin.fk(self.o, self._integrate(qa, va * s + 0.5 * acc * (s * s)))
                    return F.xpos, F.xmat

                def take(Xs, Rs, b):
                    return (jnp.take_along_axis(Xs, b[..., None], 1),
                            jnp.take_along_axis(Rs, b[..., None, None], 1))
                Xa, Ra = frames(jnp.zeros((), F32))
                (X1r, R1r), (X2r, R2r) = take(sg(Xa), sg(Ra), b1), take(sg(Xa), sg(Ra), b2)
                m1 = mtv(R1r, sg(x) - X1r)
                m2 = mtv(R2r, sg(x) - X2r)
                P1r, P2r = X1r + mv(R1r, m1), X2r + mv(R2r, m2)

                def G(s):
                    Xs, Rs = frames(s)
                    (X1, R1), (X2, R2) = take(Xs, Rs, b1), take(Xs, Rs, b2)
                    P1, P2 = X1 + mv(R1, m1), X2 + mv(R2, m2)
                    return d + jnp.sum(n * ((P2 - P2r) - (P1 - P1r)), -1)

                def dG(s):
                    return jax.jvp(G, (s,), (jnp.ones_like(s),))[1]
                s0 = jnp.zeros((), F32)
                c0 = G(s0)
                c1, c2 = jax.jvp(dG, (s0,), (jnp.ones_like(s0),))
                cg, cs = (c0, c1, c2), (sg(c0), sg(c1), sg(c2))

                def fn(t, c):
                    u = t - tr
                    return c[0] + c[1] * u + 0.5 * c[2] * u * u
            lo, hi = jnp.full_like(d, tau[1]), jnp.zeros_like(d)
            flo, fhi = fn(lo, cs), fn(hi, cs)
            bracket = jnp.sign(flo) != jnp.sign(fhi)
            def bis(_, c):
                lo, hi, flo = c
                mid = 0.5 * (lo + hi)
                fm = fn(mid, cs)
                left = jnp.sign(fm) == jnp.sign(flo)
                return jnp.where(left, mid, lo), jnp.where(left, hi, mid), jnp.where(left, fm, flo)
            lo, hi, flo = jax.lax.fori_loop(0, 30, bis, (lo, hi, flo))
            f0, f1 = fn(jnp.zeros_like(d), cs), fn(jnp.full_like(d, tau[1]), cs)
            lin = -f0 * h / jnp.where(jnp.abs(f0 - f1) > 1e-12, f0 - f1, 1e-12)
            t0 = jnp.where(bracket, 0.5 * (lo + hi), jnp.clip(lin, tau[1], 0.0))
            if fine is not None:
                # the switch's time from the fine re-simulation of the substep: fine[j] is the contact table at
                # -h + j h / R (j = 0..R); a started contact switches before the first fine start that has it, an
                # ended one before the first that lacks it; no such start: the fine run has no switch here
                Rf = len(fine) - 1
                P = jnp.stack([matched(con, fine[j]) for j in range(1, Rf + 1)])          # (R, B, M)
                hit = P if started else ~P
                first = jnp.argmax(hit, 0)
                bracket = jnp.any(hit, 0)
                t0 = jnp.where(bracket, -h + (first + 0.5) * (h / Rf), t0)
                if started and getattr(self, "_probe", None) is not None:
                    # the force of this contact at the first fine start that has it: within h / Rf of the touch
                    def mforce(tb):
                        same = (con["pair"][:, :, None] == tb["pair"][:, None, :]) & (tb["pair"][:, None, :] >= 0)
                        dd = jnp.sqrt(jnp.sum((con["pos"][:, :, None, :] - tb["pos"][:, None, :, :]) ** 2, -1))
                        same = same & (dd < cfg.jump_match)
                        oh = jax.nn.one_hot(jnp.argmax(same, -1), same.shape[-1]) * jnp.any(same, -1, keepdims=True)
                        ff = jnp.where(jnp.isfinite(tb["force"]), tb["force"], 0.0)
                        return jnp.einsum("bmk,bkc->bmc", oh, ff)
                    Ff = jnp.stack([mforce(fine[j]) for j in range(1, Rf + 1)])              # (R, B, M, 3)
                    f_fine = jnp.take_along_axis(Ff, first[None, ..., None], 0)[0]
            if mot is None:
                eps = 1e-3 * h
                slope = (fn(t0 + eps, cs) - fn(t0 - eps, cs)) / (2 * eps)
            else:
                slope = cs[1] + cs[2] * (t0 - tr)                            # exact
            slope_raw = slope
            vmin = 1e-4 if cfg.jump_exact else cfg.jump_vmin
            if cfg.jump_exact:                                               # the force jump at gap zero
                kb = jnp.asarray(jc["kb"])[pr]
                rate = sg(jnp.abs(slope))
                f = f * (rate / (rate + kb * sg(jnp.maximum(-d, 0.0)) + 1e-12))[..., None]
            slope = jnp.where(slope >= 0, jnp.maximum(slope, vmin), jnp.minimum(slope, -vmin))
            if started and getattr(self, "_probe", None) is not None:
                # tools/onsetprobe.py: the onset events of the object as numbers (no effect on the step)
                jax.debug.callback(self._probe, dict(
                    ev=ev & bracket, slope=sg(slope_raw), c2=sg(cs[2]) if mot is not None else jnp.zeros_like(d),
                    d=sg(d), f_det=sg(f_det), f_fine=sg(f_fine), f_used=sg(f), n=sg(n), b1=b1, b2=b2))
            pg = fn(t0, cg)
            tst = t0 - (pg - sg(pg)) / slope                                 # value t0, implicit derivative
            dur = -tst if started else tst + h                               # how long the contact acts in [-h, 0]
            # only a gap that changes sign between the two starts is a switch (the collision routine also adds and
            # drops points of a touching pair without a crossing; those get no term)
            if cfg.jump_value:                                               # the missed (started) or extra
                e = jnp.where(ev & bracket, dur if started else dur - h, 0.0)  # (ended) contact time
            else:
                e = jnp.where(ev & bracket, dur - sg(dur), 0.0)              # zero, with dur's gradient
            fo = jnp.where((b2 == ob)[..., None], f, jnp.where((b1 == ob)[..., None], -f, 0.0))
            dv = dv + jnp.sum(e[..., None] * fo, 1) / jc["mass"]
            Xo, Ro = sg(X[ref][:, ob]), sg(Rm[ref][:, ob])
            com_ = Xo + mv(Ro, jnp.asarray(jc["ipos"]))
            tq = jnp.cross(x - com_[:, None, :], fo)
            tl = mtv(Ro[:, None], tq)                          # torque in the object's frame
            dw_c = jnp.sum(e[..., None] * mv(jnp.asarray(jc["Iinv"]), tl), 1)
            dw = dw + dw_c
            dv = dv - mv(Ro, jnp.cross(dw_c, jnp.asarray(jc["ipos"])))
        return cfg.jump_scale * dv, cfg.jump_scale * dw

    def _one_hs(self, q, v, w, ctrl, hs, com):
        """_one with a derivative with respect to the step scale hs (B,): the engine's backward gives none, so the
        step's own rates stand in: dv'/dhs = (v' - v) / hs and dq'/dhs = (q' - q) / hs plus h (v' - v) moved into
        position coordinates (semi-implicit Euler, the dependence of the acceleration on hs left out)."""
        h = float(self.model.opt.timestep)
        sgr = jax.lax.stop_gradient

        @jax.custom_vjp
        def f(q, v, w, ctrl, hs, com):                                   # com an argument: no closed-over tracer
            q2, v2, w2, _ = self._one(q, v, w, ctrl, hs, com)
            return q2, v2, w2

        def fwd(q, v, w, ctrl, hs, com):
            (q2, v2, w2), vjp = jax.vjp(lambda a, b, c, d: self._one(a, b, c, d, sgr(hs), sgr(com))[:3], q, v, w, ctrl)
            return (q2, v2, w2), (vjp, q, v, q2, v2, hs, com)

        def bwd(res, cot):
            vjp, q, v, q2, v2, hs, com = res
            dq, dv, dw, dc = vjp(cot)
            hc = jnp.maximum(hs, 1e-3)[:, None]
            dvh = (v2 - v) / hc
            dqh = (q2 - q) / hc + (self._integrate(q2, h * (v2 - v)) - q2)
            dhs = jnp.sum(cot[0] * dqh, -1) + jnp.sum(cot[1] * dvh, -1)
            return dq, dv, dw, dc, dhs, jnp.zeros_like(com)
        f.defvjp(fwd, bwd)
        return f(q, v, w, ctrl, hs, com)

    def _split_sub(self, q, v, w, ctrl, com, iters):
        """One substep, redone as two steps meeting at the earliest switch of an object contact inside it (see
        task.split). Returns q, v, w and the contact table at the substep's start."""
        jc, cfg = self._jconsts(), self.spec.cfg
        sgr = jax.lax.stop_gradient
        npair, ob = jc["npair"], jc["ob"]
        b1a, b2a = jnp.asarray(jc["b1"]), jnp.asarray(jc["b2"])
        B = q.shape[0]
        one = jnp.ones((B,), F32)
        qa, va, wa, Ta = self._one(q, v, w, ctrl, one, com)                 # the plain substep, table at q
        _, _, _, Tb = self._one(sgr(qa), sgr(va), sgr(wa), sgr(ctrl), one, com)   # the table at its end

        def matched(A, Bt):
            same = (A["pair"][:, :, None] == Bt["pair"][:, None, :]) & (Bt["pair"][:, None, :] >= 0)
            d = jnp.sqrt(jnp.sum((A["pos"][:, :, None, :] - Bt["pos"][:, None, :, :]) ** 2, -1))
            return jnp.any(same & (d < cfg.jump_match), -1)

        def take(Xs, Rs, b):
            return jnp.take_along_axis(Xs, b[..., None], 1), jnp.take_along_axis(Rs, b[..., None, None], 1)
        F0, Fa = self.kin.fk(self.o, q), self.kin.fk(self.o, qa)
        theta = jnp.ones((B,), F32)
        for con, other, Fr in ((Tb, Ta, Fa), (Ta, Tb, F0)):                  # started (ref: end), ended (ref: start)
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
            (X1r, R1r), (X2r, R2r) = take(sgr(Fr.xpos), sgr(Fr.xmat), b1), take(sgr(Fr.xpos), sgr(Fr.xmat), b2)
            m1 = mtv(R1r, x - X1r)
            m2 = mtv(R2r, x - X2r)
            P1r, P2r = X1r + mv(R1r, m1), X2r + mv(R2r, m2)

            def gap(F):
                (X1, R1), (X2, R2) = take(F.xpos, F.xmat, b1), take(F.xpos, F.xmat, b2)
                P1, P2 = X1 + mv(R1, m1), X2 + mv(R2, m2)
                return d + jnp.sum(nn * ((P2 - P2r) - (P1 - P1r)), -1)
            # the split aims 1 um past the switch (pressed in for a start, apart for an end), so that the second
            # step's collision pass already has the new pattern
            g0, g1 = gap(F0), gap(Fa)
            br = ev & (jnp.sign(g0) != jnp.sign(g1))
            tau = -1e-6 * jnp.sign(g0)
            g0, g1 = g0 - tau, g1 - tau
            den = jnp.where(jnp.abs(g0 - g1) > 1e-12, g0 - g1, 1e-12)
            th = jnp.clip(g0 / den, 0.0, 1.0)
            th_p = jnp.min(jnp.where(br, th, 1.0), -1)          # this pass's earliest switch, refined on its own
            if iters > 1:
                # regula falsi on the full simulator: step to theta, the gaps there, the bracket that keeps the sign
                # change (for the earliest switch only, the world's split time)
                k = jnp.argmin(jnp.where(br, th, 2.0), -1)
                pick = lambda z: jnp.take_along_axis(z, k[:, None], 1)[:, 0]
                gl, gr_, tl, tr_ = pick(g0), pick(g1), jnp.zeros((B,), F32), jnp.ones((B,), F32)
                has = jnp.any(br, -1)
                for _ in range(iters - 1):
                    tm = jnp.clip(th_p, 1e-3, 1.0 - 1e-3)
                    qm, _, _ = self._one_hs(q, v, w, ctrl, tm, com)
                    gm = pick(gap(self.kin.fk(self.o, qm))) - pick(tau)
                    left = jnp.sign(gm) != jnp.sign(gl)                     # root in [tl, tm]
                    tr_, gr_ = jnp.where(left, tm, tr_), jnp.where(left, gm, gr_)
                    tl, gl = jnp.where(left, tl, tm), jnp.where(left, gl, gm)
                    dd = jnp.where(jnp.abs(gl - gr_) > 1e-12, gl - gr_, 1e-12)
                    th_p = jnp.where(has, jnp.clip(tl + (tr_ - tl) * gl / dd, 0.0, 1.0), th_p)
            theta = jnp.minimum(theta, th_p)                    # the earliest of the started and ended switches
        split = theta < 1.0 - 1e-3
        t1 = jnp.clip(theta, 1e-3, 1.0 - 1e-3)
        q1, v1, w1 = self._one_hs(q, v, w, ctrl, t1, com)
        q2, v2, w2, T2 = self._one(q1, v1, w1, ctrl, 1.0 - t1, com)

        def sel(x, y):
            return jnp.where(split.reshape((B,) + (1,) * (x.ndim - 1)), x, y)
        return sel(q2, qa), sel(v2, va), sel(w2, wa), jax.tree.map(sel, T2, Ta)

    def _step_x(self, state, tgt):
        """The control step one substep per engine call: with adapt the adaptive substeps, with jump the switch-time
        term added to the object's velocity after every substep (zero in value). The first substep is traced on its
        own (for the contact table's structure), the others in a lax.scan (a ten times smaller graph to compile).
        Returns q, v, warm, the last contact table and the aux entries to update (jump's history)."""
        cfg = self.spec.cfg
        q, v, w, a = state.qpos, state.qvel, state.warm, state.aux
        B = q.shape[0]
        n = self.n_sub * self.refine
        h = float(self.model.opt.timestep)
        com = jnp.zeros((B, self._com_words), F32)
        one = jnp.ones((B,), F32)
        R, K = int(cfg.adapt), int(cfg.jump)
        assert K <= 3, f"task.jump={K}: history buffer holds at most 3 substeps"
        keys = ("pair", "pos", "normal", "dist", "force")
        if K:
            ov = self._jconsts()["ov"]
            qh = a["jq"]                                                     # (B, 3, nq): the last three starts
            prev = dict(pair=a["jc_pair"].astype(jnp.int32), pos=a["jc_pos"], normal=a["jc_nrm"], dist=a["jc_dist"],
                        force=a["jc_f"])
            if cfg.jump_local or cfg.jump_fine:
                prev["vel"] = a["jv"]
            if cfg.jump_fine:
                prev["ctl"] = a["jctl"]
        else:
            qh, prev = jnp.zeros((B, 0), F32), {}

        # body frames at the last K substep starts, carried (one forward kinematics per substep, not K + 1)
        if K:
            Fs0 = [self.kin.fk(self.o, qh[:, i]) for i in range(K)]
            fh = (jnp.stack([F.xpos for F in Fs0], 1), jnp.stack([F.xmat for F in Fs0], 1))
        else:
            fh = (jnp.zeros((B, 0), F32), jnp.zeros((B, 0), F32))

        def sub(q, v, w, qh, fh, prev):
            if cfg.split:
                q2, v2, w2, con = self._split_sub(q, v, w, tgt, com, int(cfg.split))
                return q2, v2, w2, qh, fh, prev, con
            if R > 1:
                q2, v2, w2, con, start, _ = self._adaptive(q, v, w, tgt, R, com)
            else:
                q2, v2, w2, con = self._one(q, v, w, tgt, one, com)
                start = con
            if K:
                F0 = self.kin.fk(self.o, q)
                X = [F0.xpos] + [fh[0][:, i] for i in range(K)]
                Rm = [F0.xmat] + [fh[1][:, i] for i in range(K)]
                mot = (q, qh[:, 0], v, (v - prev["vel"]) / h) if cfg.jump_local else None
                fine = None
                if cfg.jump_fine:
                    # the substep before this start again, in Rf steps of h / Rf from its start (no gradient); one
                    # more call for the table at its end
                    Rf, sgr = int(cfg.jump_fine), jax.lax.stop_gradient
                    qf, vf, wf, fine = sgr(qh[:, 0]), sgr(prev["vel"]), sgr(w), []
                    for j in range(Rf + 1):
                        qn, vn, wn, cj = self._one(qf, vf, wf, sgr(prev["ctl"]), one / Rf, com)
                        fine.append(cj)
                        qf, vf, wf = qn, vn, wn
                dv, dw = self._jump(X, Rm, start, prev, h, K, mot, fine)
                v2 = v2.at[:, ov:ov + 3].add(dv).at[:, ov + 3:ov + 6].add(dw)
                qh = jnp.concatenate([q[:, None], qh[:, :2]], 1)
                fh = (jnp.concatenate([F0.xpos[:, None], fh[0][:, :K - 1]], 1),
                      jnp.concatenate([F0.xmat[:, None], fh[1][:, :K - 1]], 1))
                prev = {**{k: start[k] for k in keys}, **({"vel": v} if cfg.jump_local or cfg.jump_fine else {}),
                        **({"ctl": tgt} if cfg.jump_fine else {})}
            return q2, v2, w2, qh, fh, prev, con

        q, v, w, qh, fh, prev, con = sub(q, v, w, qh, fh, prev)
        if n > 1:
            def body(c, _):
                return sub(*c[:6]), None
            (q, v, w, qh, fh, prev, con), _ = jax.lax.scan(body, (q, v, w, qh, fh, prev, con), None, length=n - 1)
        extra = {}
        if K:
            extra = dict(jq=qh, jc_pair=prev["pair"].astype(F32), jc_pos=prev["pos"], jc_nrm=prev["normal"],
                         jc_dist=prev["dist"], jc_f=prev["force"])
            if cfg.jump_local or cfg.jump_fine:
                extra["jv"] = prev["vel"]
            if cfg.jump_fine:
                extra["jctl"] = prev["ctl"]
        return q, v, w, con, extra
