"""Checks forest_engine.hscale's edits on the handplay engine text without compiling (login node, no GPU):
python tools/hscale_text.py [key=value ...]  (task options, e.g. arm=iiwa14)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["DK_HSCALE"] = "1"


class Stop(Exception):
    pass


def main():
    from nablaengine import jax_ffi, cuda
    from nablaengine.forest_engine import hscale
    seen = {}
    real = hscale.apply

    def wrap(units):
        out = real(units)
        seen["in"], seen["out"] = units, out
        return out
    hscale.apply = wrap

    def stop():
        raise Stop()
    cuda.nvcc = stop
    import dataclasses
    from handplay.task import HandplayConfig
    from handplay.env import HandPlay, HandTask
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    cfg = HandplayConfig()
    for k, v in kw.items():
        cur = getattr(cfg, k)
        cfg = dataclasses.replace(cfg, **{k: type(cur)(v)})
    try:
        HandTask(HandPlay(cfg))
    except Stop:
        pass
    assert seen, "the build did not reach the units"
    for n in seen["out"]:
        a, b = seen["in"][n], seen["out"][n]
        print(n, len(a), "->", len(b), "h lines:", b.count("(hscale)"), "foot reads left:", b.count("s.fric : PMU"))
    print("HSCALE_TEXT_OK")


if __name__ == "__main__":
    main()
