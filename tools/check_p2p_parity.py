"""The engine against MuJoCo C on Play2Perfect's objects (task.objects=p2p), one control step at a time.

  DK_FP64=1 python tools/check_p2p_parity.py OUT.json [--per 4] [--steps 60] [--cyl 0|1] [--cube] [--grad 8]
  DK_FP64=1 python -m tools.p2p_parity OUT.json [--per 4] [--steps 60] [--cyl 0|1] [--cube] [--grad 8]

Implementation lives in tools/p2p_parity/{cli,forward,backward,contacts}.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.p2p_parity.cli import main

if __name__ == "__main__":
    sys.exit(main(cli_script=Path(__file__).resolve()))
