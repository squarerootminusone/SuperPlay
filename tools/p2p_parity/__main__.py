"""CLI entrypoint for `python -m tools.p2p_parity`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.p2p_parity.cli import main

if __name__ == "__main__":
    sys.exit(main())
