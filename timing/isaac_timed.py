"""Launch isaacsimenvs/train.py with per-stage timers, NVTX ranges and optional speed-ups.

    /isaac-sim/python.sh -u isaac_timed.py <the arguments of isaacsimenvs/train.py>

Run from the upstream checkout (cwd = upstream, as the EDF / apptainer wrapper sets it). Environment:
    P2P_TIMERS=1          time every stage (CUDA-synchronised at its edges), print one line "P2PTIMING {json}" per epoch
    P2P_PROF_START=K      open an NVTX range "PROFILE" at epoch K ...
    P2P_PROF_N=N          ... and close it after N epochs (for nsys --capture-range=nvtx --nvtx-capture=PROFILE)
    P2P_OPT=a+b+...       speed-ups: tf32 (TF32 matmul/cuDNN), fused (fused Adam), compile (torch.compile of the actor and
                          critic networks' forward), compile_ro (the same with mode=reduce-overhead, i.e. CUDA graphs), compile_def (mode=default, no autotuning),
                          infbf16 (rollout inference under bf16 autocast), onehot (SAPG lookups as one-hot matmuls)

Times are exclusive: a stage's own time minus the stages nested in it (e.g. critic inference inside the SAPG relabelling).
"""
import functools
import importlib.abc
import importlib.util
import json
import os
import re
import runpy
import sys
import time
from collections import defaultdict

TIMERS = os.environ.get("P2P_TIMERS", "1") == "1"
PROF_START = int(os.environ.get("P2P_PROF_START", "-1"))
PROF_N = int(os.environ.get("P2P_PROF_N", "0"))
OPTS = {o for o in re.split(r"[,+]", os.environ.get("P2P_OPT", "")) if o}  # "+" survives apptainer --env

_acc = defaultdict(float)
_cnt = defaultdict(int)
_stack = []
_epoch = [0]
_torch = None


def _sync():
    _torch.cuda.synchronize()


def timed(name, fn):
    @functools.wraps(fn)
    def w(*a, **k):
        if not TIMERS:
            return fn(*a, **k)
        _sync()
        _torch.cuda.nvtx.range_push(name)
        t = time.perf_counter()
        _stack.append([name, 0.0])
        try:
            return fn(*a, **k)
        finally:
            _sync()
            dt = time.perf_counter() - t
            _torch.cuda.nvtx.range_pop()
            _, child = _stack.pop()
            _acc[name] += dt - child
            _cnt[name] += 1
            if _stack:
                _stack[-1][1] += dt
    w._p2p_timed = True
    return w


def wrap(cls, names, prefix=""):
    for n in names:
        if n in cls.__dict__ and not getattr(cls.__dict__[n], "_p2p_timed", False):
            setattr(cls, n, timed(prefix + n, cls.__dict__[n]))


def find_env(root):
    """The Isaac Lab DirectRLEnv under the rl_games vec-env wrappers."""
    seen, todo = set(), [root]
    while todo:
        o = todo.pop(0)
        if o is None or id(o) in seen:
            continue
        seen.add(id(o))
        if hasattr(o, "_get_observations") and hasattr(o, "sim"):
            return o
        for a in ("env", "unwrapped", "_env", "vec_env", "envs"):
            try:
                todo.append(getattr(o, a))
            except Exception:  # noqa: BLE001
                pass
    return None


_env_done = [False]


def instrument_env(agent):
    _env_done[0] = True
    env = find_env(agent.vec_env)
    if env is None:
        print("P2PTIMING_WARN no DirectRLEnv found under vec_env", flush=True)
        return
    for c in type(env).__mro__:
        wrap(c, ["_pre_physics_step", "_apply_action", "_get_dones", "_get_rewards", "_reset_idx", "_get_observations"],
             "env.")
    env.sim.step = timed("env.physics", env.sim.step)
    env.scene.update = timed("env.scene_update", env.scene.update)
    env.scene.write_data_to_sim = timed("env.write_sim", env.scene.write_data_to_sim)
    print(f"P2PTIMING_ENV {type(env).__name__} num_envs={env.num_envs} decimation={env.cfg.decimation}", flush=True)


def patch_rl_games():
    global _torch
    import torch
    _torch = torch
    from rl_games.algos_torch import a2c_continuous, central_value
    from rl_games.common import a2c_common

    if "tf32" in OPTS:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if "fused" in OPTS:
        class FusedAdam(torch.optim.Adam):
            def __init__(self, params, *a, **k):
                k.setdefault("fused", True)
                super().__init__(params, *a, **k)
        a2c_continuous.optim.Adam = FusedAdam  # a2c_continuous: `from torch import optim`
        central_value.torch.optim.Adam = FusedAdam

    A2C, Cont, Base = a2c_continuous.A2CAgent, a2c_common.ContinuousA2CBase, a2c_common.A2CBase
    CV = central_value.CentralValueTrain

    comp = [m for m in ("compile", "compile_ro", "compile_def") if m in OPTS]
    if comp:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = 64
        mode = {"compile_ro": "reduce-overhead", "compile_def": "default"}.get(comp[0], "max-autotune-no-cudagraphs")
        init0 = A2C.__init__

        def init(self, *a, **k):
            init0(self, *a, **k)
            nets = [("actor", self.model.a2c_network)]
            if getattr(self, "has_central_value", False):
                nets.append(("critic", self.central_value_net.model.a2c_network))
            for nm, net in nets:  # compile forward only: module structure and state_dict keys stay the same
                net.forward = torch.compile(net.forward, mode=mode, dynamic=False)
                print(f"P2PTIMING_OPT compiled {nm} forward mode={mode}", flush=True)
        A2C.__init__ = init

    if "infbf16" in OPTS:
        gav0 = Base.get_action_values

        def gav(self, *a, **k):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return gav0(self, *a, **k)
        Base.get_action_values = gav

    for c in (A2C, Cont, Base):
        wrap(c, ["env_step"], "")
        wrap(c, ["get_action_values"], "infer.")
        wrap(c, ["get_values", "get_central_value"], "infer.")
        wrap(c, ["discount_values", "augment_batch_for_mixed_expl", "prepare_dataset"], "batch.")
        wrap(c, ["train_central_value"], "update.")
        wrap(c, ["train_actor_critic"], "update.")
        wrap(c, ["play_steps"], "rollout.")
    wrap(CV, ["update_dataset"], "batch.cv_")

    te0 = Cont.__dict__["train_epoch"]

    @functools.wraps(te0)
    def train_epoch(self, *a, **k):
        if not _env_done[0]:
            instrument_env(self)
        e = _epoch[0]
        if e == PROF_START:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("PROFILE")
            print(f"P2PTIMING_PROFILE start epoch {e}", flush=True)
        t = time.perf_counter()
        out = timed("epoch_other", te0)(self, *a, **k) if TIMERS else te0(self, *a, **k)
        if TIMERS:
            torch.cuda.synchronize()
        total = time.perf_counter() - t
        if e == PROF_START + PROF_N - 1 and PROF_START >= 0:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            print(f"P2PTIMING_PROFILE stop epoch {e}", flush=True)
        if TIMERS:
            rec = {"epoch": e, "total_s": round(total, 5), "wall": round(time.time(), 4),
                   "excl_s": {k_: round(v, 5) for k_, v in sorted(_acc.items())},
                   "calls": dict(_cnt), "batch": int(self.batch_size_envs * self.horizon_length)
                   if hasattr(self, "batch_size_envs") else int(self.num_actors * self.horizon_length),
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            print("P2PTIMING " + json.dumps(rec), flush=True)
            _acc.clear()
            _cnt.clear()
        _epoch[0] += 1
        return out
    Cont.train_epoch = train_epoch
    print(f"P2PTIMING_PATCHED opts={sorted(OPTS)} timers={TIMERS} prof={PROF_START}+{PROF_N}", flush=True)


class _Hook(importlib.abc.MetaPathFinder):
    """Patch rl_games once train.py imports it (after Isaac Sim's AppLauncher, as train.py requires)."""
    def find_spec(self, name, path=None, target=None):
        if name != "rl_games.torch_runner":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        loader = spec.loader
        exec0 = loader.exec_module

        def exec_module(module):
            exec0(module)
            patch_rl_games()
        loader.exec_module = exec_module
        return spec


class _OneHot(importlib.abc.MetaPathFinder):
    """P2P_OPT onehot: in rl_games' network builder, the SAPG per-block lookups `self.extra_params[idxs]` and
    `self.sigma[idxs]` (6 rows, ~10^5 indices) become one-hot @ table. Same values; the backward is a GEMM instead of
    an index_put with 6 heavily repeated indices (indexing_backward_kernel_small_stride in the trace)."""
    def find_spec(self, name, path=None, target=None):
        if name != "rl_games.algos_torch.network_builder":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        src = open(spec.origin).read()
        new, n = re.subn(r"self\.(extra_params|sigma)\[idxs\]", r"_p2p_take(self.\1, idxs)", src)
        new = ("import torch as _p2p_torch\n"
               "def _p2p_take(p, i):\n"
               "    return _p2p_torch.nn.functional.one_hot(i, p.shape[0]).to(p.dtype) @ p\n") + new
        print(f"P2PTIMING_OPT onehot: {n} lookups replaced in {spec.origin}", flush=True)

        class L(importlib.abc.Loader):
            def create_module(self, spec_):
                return None

            def exec_module(self, module):
                exec(compile(new, spec.origin, "exec"), module.__dict__)
        spec.loader = L()
        return spec


if "onehot" in OPTS:
    sys.meta_path.insert(0, _OneHot())
sys.meta_path.insert(0, _Hook())
train =os.path.join(os.getcwd(), "isaacsimenvs", "train.py")
sys.argv = [train] + sys.argv[1:]
runpy.run_path(train, run_name="__main__")
