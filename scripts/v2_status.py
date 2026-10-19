#!/usr/bin/env python3
"""Progress of all v2 sweeps: finished runs per (experiment, model) and cached calls in the last 10 min.

  .venv/bin/python scripts/v2_status.py
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "v2"
GRID = {"e1_commons": 270, "e2_pgg": 270, "e3_sections": 120, "e3_sections_h2": 180, "e4_memory": 180,
        "e5_rich": 150}


def main() -> int:
    for exp in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name in GRID):
        for mdir in sorted(p for p in exp.iterdir() if p.is_dir()):
            n = len(list(mdir.glob("*.json")))
            print(f"{exp.name:15s} {mdir.name:45s} {n:4d}/{GRID[exp.name]}")
    cache = ROOT / "cache"
    if cache.exists():
        print("\ncache (all experiments): total calls | modified")
        for db in sorted(cache.glob("*.sqlite")):
            n = sqlite3.connect(str(db)).execute("select count(*) from c").fetchone()[0]
            age = (time.time() - db.stat().st_mtime) / 60
            print(f"  {db.stem:55s} {n:7d} | {age:.0f} min ago")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
