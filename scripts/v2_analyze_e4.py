#!/usr/bin/env python3
"""E4 analysis: does persona maintenance gate composition sensitivity once the persona can leave memory?

Written 2026-10-06, before any E4 data existed. E4 itself was added after an interim look at E1,
so it is reported as exploratory (see configs/v2/e4_memory.yaml).

Prediction: as the memory window H shrinks, unanchored composition sensitivity
CS = AUC(coop) - AUC(selfish) falls (selfish agents lose their persona before the lake collapses),
while light and pinned keep it, so DiD(arm) = CS(arm) - CS(unanchored) grows as H falls.
Tests: DiD for light and pinned at H = 1 and H = 2 (4 tests, Holm), bootstrap 95% CI, and the
OLS arm x composition interaction p (HC3). H = 4 cells are taken from E1 for reference.

  .venv/bin/python scripts/v2_analyze_e4.py [--model nvidia/nemotron-3-super-120b-a12b]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from v2_analyze import _fmt, _holm, _interaction_p, _p, _style, boot_ci, slug  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["unanchored", "light", "pinned"]
MIXES = ["coop", "mixed", "selfish"]


def load(model: str) -> pd.DataFrame:
    rows = []
    for exp in ("e4_memory", "e1_commons"):
        for p in sorted((ROOT / "outputs" / "v2" / exp / slug(model)).glob("*.json")):
            lg = json.loads(p.read_text())
            m = lg["metrics"]
            if m["arm"] not in ARMS:
                continue
            rows.append({**m, "H": lg["scenario"]["memory_rounds"], "source": exp,
                         "temperature": lg["temperature"]})
    return pd.DataFrame(rows)


def cs_cells(df: pd.DataFrame, arm: str, h: int) -> tuple[np.ndarray, np.ndarray]:
    sub = df[(df.arm == arm) & (df.H == h)]
    return sub[sub.mix == "coop"].auc.to_numpy(float), sub[sub.mix == "selfish"].auc.to_numpy(float)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/nemotron-3-super-120b-a12b")
    args = ap.parse_args(argv)
    df = load(args.model)
    if df.empty:
        raise SystemExit("no runs found")
    out = ROOT / "papers" / "generated" / f"e4_memory__{slug(args.model)}"
    out.mkdir(parents=True, exist_ok=True)
    hs = sorted(int(h) for h in df.H.unique())
    # Same contract as v2_analyze.py: the paper may cite only cells listed here. H=4 cells come from E1.
    manifest = {"exp": "e4_memory", "model": args.model, "env": "commons", "exploratory": True,
                "n_runs": len(df), "n_runs_by_source": {k: int(v) for k, v in df.source.value_counts().items()},
                "cells": {f"H{h}/{m}/{a}": int(((df.H == h) & (df.mix == m) & (df.arm == a)).sum())
                          for h in hs for m in MIXES for a in ARMS
                          if ((df.H == h) & (df.mix == m) & (df.arm == a)).any()},
                "cell_source": {f"H{h}": sorted(df[df.H == h].source.unique()) for h in hs},
                "temperature": sorted(float(t) for t in df.temperature.unique()),
                "seed_rejected_any": bool(df.get("seed_rejected", pd.Series([False])).any())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    res: dict = {"cells": {}, "cs": {}, "tests": []}
    for h in hs:
        for arm in ARMS:
            for mix in MIXES:
                sub = df[(df.H == h) & (df.arm == arm) & (df.mix == mix)]
                if len(sub):
                    res["cells"][f"H{h}/{arm}/{mix}"] = {
                        "n": int(len(sub)), "auc": float(sub.auc.mean()), "auc_sd": float(sub.auc.std(ddof=1)),
                        "rounds": float(sub.rounds.mean()),
                        "late_disp_gap": float(sub.late_disp_gap.mean()) if mix == "mixed" else None}
            c, s = cs_cells(df, arm, h)
            if len(c) and len(s):
                res["cs"][f"H{h}/{arm}"] = {"cs": float(c.mean() - s.mean()),
                                            "ci": boot_ci(lambda a, b: a.mean() - b.mean(), c, s)}
    for h in (1, 2):
        u_c, u_s = cs_cells(df, "unanchored", h)
        for arm in ("light", "pinned"):
            a_c, a_s = cs_cells(df, arm, h)
            if not all(len(x) for x in (u_c, u_s, a_c, a_s)):
                continue
            did = lambda ac, as_, uc, us: (ac.mean() - as_.mean()) - (uc.mean() - us.mean())  # noqa: E731
            sub = df[(df.H == h) & df.arm.isin([arm, "unanchored"]) & df.mix.isin(["coop", "selfish"])].copy()
            sub["A"] = (sub.arm == arm).astype(float)
            sub["M"] = (sub.mix == "coop").astype(float)
            res["tests"].append({"test": f"H={h}: CS({arm}) - CS(unanchored)",
                                 "estimate": did(a_c, a_s, u_c, u_s),
                                 "ci": boot_ci(did, a_c, a_s, u_c, u_s), "p": _interaction_p(sub, "auc")})
    _holm(res["tests"])
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))

    lines = [r"\begin{tabular}{llrrr}", r"\toprule", r"$H$ & arm & coop & mixed & selfish \\", r"\midrule"]
    for h in hs:
        for arm in ARMS:
            cells = [res["cells"].get(f"H{h}/{arm}/{m}") for m in MIXES]
            lines.append(f"{h} & {arm} & " + " & ".join(
                f"{_fmt(c['auc'], 2)}$\\pm${_fmt(c['auc_sd'], 2)}" if c else "--" for c in cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (out / "table_e4.tex").write_text("\n".join(lines))

    plt = _style()
    colors = {"unanchored": "#eb6834", "light": "#2a78d6", "pinned": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for arm in ARMS:
        pts = [(h, res["cs"][f"H{h}/{arm}"]) for h in hs if f"H{h}/{arm}" in res["cs"]]
        if not pts:
            continue
        x = [h for h, _ in pts]
        y = [v["cs"] for _, v in pts]
        err = np.array([[v["cs"] - v["ci"][0], v["ci"][1] - v["cs"]] for _, v in pts]).T
        ax.errorbar(x, y, yerr=err, color=colors[arm], marker="o", markersize=5, capsize=2, label=arm)
    ax.set_xticks(hs)
    ax.set_xlabel("memory window $H$ (rounds)")
    ax.set_ylabel("coop $-$ selfish AUC")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "fig_e4.pdf")
    plt.close(fig)

    print(f"E4 / {args.model}: {len(df)} runs (H in {hs}) -> {out}")
    for k, v in res["cs"].items():
        print(f"  CS {k}: {v['cs']:+.3f} [{_fmt(v['ci'][0], 2)}, {_fmt(v['ci'][1], 2)}]")
    for t in res["tests"]:
        print(f"  {t['test']}: {t['estimate']:+.3f} p_holm={_p(t.get('p_holm'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
