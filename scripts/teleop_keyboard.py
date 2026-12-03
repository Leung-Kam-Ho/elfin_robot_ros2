#!/usr/bin/env python3
"""Start the 15 Hz Elfin5 keyboard teleoperator."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elfin5_vla_bridge.teleop.keyboard import main


if __name__ == "__main__":
    raise SystemExit(main())
