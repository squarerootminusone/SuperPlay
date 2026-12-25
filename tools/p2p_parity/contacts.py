"""Contact-pair naming and per-pair contact comparison against MuJoCo C."""


def pair_names(me):
    """Engine pair index -> (geom_name_1, geom_name_2) in the engine's pair_order."""
    from nablaengine.engine.forward.step import pair_order
    out = []
    for pp in range(me.npair):
        g1, g2 = pair_order(me, int(me.pair_geom1[pp]), int(me.pair_geom2[pp]))
        out.append((me.geom(g1).name, me.geom(g2).name))
    return out


def compare_contacts(cstat, pnames, cdump_limit, i, t, mi, d, cp, cd, cx):
    """Per geom pair: the engine's contacts (count, sorted depths) against MuJoCo's at the same state."""
    import mujoco
    eng_c, mj_c = {}, {}
    for k in range(len(cp)):
        if cp[k] >= 0:
            key = tuple(sorted(pnames[int(cp[k])]))
            eng_c.setdefault(key, []).append((cd[k], cx[k].tolist()))
    for j in range(d.ncon):
        cc = d.contact[j]
        key = tuple(sorted((mi.geom(cc.geom[0]).name, mi.geom(cc.geom[1]).name)))
        mj_c.setdefault(key, []).append((float(cc.dist), cc.pos.tolist()))
    for key in set(eng_c) | set(mj_c):
        e, mj = sorted(x[0] for x in eng_c.get(key, [])), sorted(x[0] for x in mj_c.get(key, []))
        cstat["pairs_compared"] += 1
        bad = len(e) != len(mj) or (len(e) and max(abs(x - y) for x, y in zip(e, mj)) > 1e-9)
        if bad:
            kind = "/".join(sorted(str(mujoco.mjtGeom(int(mi.geom_type[mi.geom(nm).id]))).split(".")[-1].replace(
                "mjGEOM_", "") for nm in key))
            cstat["mismatch"][kind] = cstat["mismatch"].get(kind, 0) + 1
            if len(cstat["detail"]) < cdump_limit and any(nm.startswith("obj") for nm in key):
                cstat["detail"].append({"world": i, "step": t, "pair": key, "engine": eng_c.get(key, []),
                                        "mujoco": mj_c.get(key, [])})
