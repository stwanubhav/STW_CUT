#!/usr/bin/env python3
"""PeakCut Entrypoint. Delegates to server.py."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "server.py"
    runpy.run_path(str(target), run_name="__main__")
