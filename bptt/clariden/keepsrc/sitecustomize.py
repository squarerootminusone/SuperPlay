# Keep the engine's generated CUDA units: shutil.rmtree of a build_<key>_* work folder copies it to $KEEP_SRC first
import os, shutil
_rm = shutil.rmtree
def _keep(path, *a, **k):
    p = str(path)
    if os.environ.get("KEEP_SRC") and os.path.basename(p).startswith("build_"):
        dst = os.path.join(os.environ["KEEP_SRC"], os.path.basename(p))
        if not os.path.exists(dst):
            shutil.copytree(p, dst, ignore=shutil.ignore_patterns("*.o", "*.so"))
    return _rm(path, *a, **k)
shutil.rmtree = _keep
