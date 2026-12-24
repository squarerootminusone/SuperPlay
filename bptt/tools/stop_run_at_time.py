"""End running trainings at the full checkpoint nearest a training time, for runs whose budget was set too long.

    /usr/bin/python3 tools/stop_run_at_time.py RUN_ROOT SECONDS JOB:NAME [JOB:NAME ...] [--dry]

The trainer has no way to shorten run.hours once started and writes its light checkpoint (what tools/record.py
reads) only at the end. One call checks every arm once and is safe to repeat: for an arm whose newest full checkpoint
is the one nearest SECONDS of training time (the next one would be further away), it writes that checkpoint's actor
as ckpt/actor_<update>.npz, writes DONE, then ends the arm's trainer inside its Slurm job (srun --overlap), and marks
the arm with STOPPED. DONE is written before the trainer ends so that a job script that records arms holding DONE
finds it when its last trainer exits. Runs on the login node's Python 3.6 with numpy 1.17. Prints ALL_STOPPED when
every arm is marked."""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

FORMAT = "nablapo.ckpt/1"


def meta_of(path):
    with np.load(path) as z:
        return json.loads(z["__meta__"].tobytes().decode())


def interval(run, k):
    """Training seconds between update k - 1000 and k, from log.jsonl (rows carry update and wall_s)."""
    w = {}
    with open(os.path.join(run, "log.jsonl")) as f:
        for line in f:
            if '"update_s"' not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("update") in (k - 1000, k):
                w[r["update"]] = r["wall_s"]
    if k in w and k - 1000 in w:
        return w[k] - w[k - 1000]
    return None


def light(full, out):
    with np.load(full) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(arrays.pop("__meta__").tobytes().decode())
    assert meta.get("format") == FORMAT, full
    which = "ema" if any(k.startswith("actor_ema/") for k in arrays) else "live"
    src = "actor_ema/" if which == "ema" else "actor/"
    keep = {"actor/" + k[len(src):]: v for k, v in arrays.items() if k.startswith(src)}
    assert keep, full
    m = {"format": FORMAT, "update": meta["update"], "wall_s": meta["wall_s"], "env_steps": meta["env_steps"],
         "actor": which}
    keep["__meta__"] = np.frombuffer(json.dumps(m).encode(), np.uint8)
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **keep)
    os.replace(tmp, out)
    return m, len(keep) - 1


def main():
    args = [a for a in sys.argv[1:] if a != "--dry"]
    dry = "--dry" in sys.argv
    root, target, arms = args[0], float(args[1]), [a.split(":") for a in args[2:]]
    left = 0
    for job, name in arms:
        run = os.path.join(root, name)
        mark = os.path.join(run, "STOPPED")
        if os.path.exists(mark):
            print(name, "stopped", open(mark).read().strip())
            continue
        left += 1
        ck = os.path.join(run, "ckpt")
        if glob.glob(os.path.join(ck, "full_*.tmp")):
            print(name, "checkpoint being written")
            continue
        full = sorted(glob.glob(os.path.join(ck, "full_*.npz")))
        if len(full) != 1:
            print(name, "full checkpoints:", len(full))
            continue
        try:
            m = meta_of(full[0])
        except Exception as e:  # replaced while reading
            print(name, "unreadable:", type(e).__name__)
            continue
        k, w = int(m["update"]), float(m["wall_s"])
        d = interval(run, k)
        if d is None:
            print(name, "update", k, "no interval yet")
            continue
        due = target - w <= d / 2
        print(name, "update", k, "at %.0f s, interval %.0f s, next at %.0f s:" % (w, d, w + d), "STOP" if due else "wait")
        if not due or dry:
            continue
        lm, n = light(full[0], os.path.join(ck, "actor_%06d.npz" % k))
        with open(os.path.join(run, "DONE"), "w") as f:
            f.write(str(k))
        ev = os.path.join(run, "eval_handplay_engine.json")  # a copy, in case the trainer ends while rewriting it
        if os.path.exists(ev):
            try:
                json.load(open(ev))
                with open(ev) as f, open(ev[:-5] + ".at_stop.json", "w") as g:
                    g.write(f.read())
            except ValueError:
                pass
        pat = "[n]ablapo-train .*%s " % os.path.join(os.path.basename(root), name)
        cmd = "pkill -TERM -f '%s'; sleep 8; echo left=$(pgrep -fc '%s')" % (pat, pat)
        try:
            out = subprocess.run(["srun", "--jobid", job, "--overlap", "--nodes=1", "--ntasks=1", "bash", "-c", cmd],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90).stdout.decode()
        except subprocess.TimeoutExpired:
            out = "srun timed out"
        res = [l for l in out.splitlines() if "left=" in l or "timed out" in l]
        print(name, "light checkpoint with", n, "arrays (%s actor);" % lm["actor"], "trainer:", res)
        if res and res[-1].strip() == "left=0":
            with open(mark, "w") as f:
                f.write(json.dumps({"update": k, "wall_s": w, "target_s": target, "at": time.strftime("%T"),
                                    "actor": lm["actor"]}))
            left -= 1
    print("ALL_STOPPED" if left == 0 else "left %d" % left, time.strftime("%T"))


if __name__ == "__main__":
    main()
