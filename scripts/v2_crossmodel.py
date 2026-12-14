#!/usr/bin/env python3
"""Cross-model summary of E1 for the papers (one row per model), read from v2_analyze.py outputs.

  .venv/bin/python scripts/v2_analyze.py --exp e1_commons --all-models   # first
  .venv/bin/python scripts/v2_crossmodel.py   -> papers/generated/e1_crossmodel.{tex,json}

Every number comes from papers/generated/e1_commons__<model>/{runs.csv,results.json,manifest.json}.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "papers" / "generated"
OUTPUTS = ROOT / "outputs" / "v2" / "e1_commons"

sys.path.insert(0, str(ROOT))
from persona_sim.v2.metrics import action_series  # noqa: E402
# Paper order: Nemotron ladder by active parameters, then the cross-family models
# (gpt-oss on NVIDIA's API; OLMo-3 7B Instruct, open weights, on local Ollama = E6).
MODELS = [("Lightning", "nvidia__nemotron-3.5-lightning-30b-a3b"),
          ("Super", "nvidia__nemotron-3-super-120b-a12b"),
          ("Ultra", "nvidia__nemotron-3-ultra-550b-a55b"),
          ("gpt-oss", "openai__gpt-oss-20b"),
          ("OLMo-3 7B", "olmo-3-ctx8k_7b-instruct")]


def _test(res: dict, fam: str, prefix: str) -> dict:
    return next(t for t in res["families"][fam] if t["test"].startswith(prefix))


def _p(x: float) -> str:
    return "$<$.001" if x < 0.001 else f"{x:.3f}".lstrip("0")


def mixed_rates(slug: str, arm: str) -> dict:
    """Mixed communities, over rounds still running: late (round >= H) catch rate per disposition and
    the early (round < H, card still in memory) disposition gap."""
    rates: dict[str, list[float]] = {"selfish": [], "coop": []}
    early: list[float] = []
    for p in sorted((OUTPUTS / slug).glob("*.json")):
        lg = json.loads(p.read_text())
        sc = lg["scenario"]
        if sc["mix"] != "mixed" or sc["arm"] != arm:
            continue
        H = sc["memory_rounds"]
        s, c = action_series(lg, "selfish"), action_series(lg, "coop")
        rates["selfish"] += [x for x in s[H:] if x is not None]
        rates["coop"] += [x for x in c[H:] if x is not None]
        early += [a - b for a, b in zip(s[:H], c[:H]) if a is not None and b is not None]
    out = {f"late_{d}": float(sum(v) / len(v)) for d, v in rates.items() if v}
    if early:
        out["early_gap"] = float(sum(early) / len(early))
    return out


def row(name: str, slug: str) -> dict:
    d = GEN / f"e1_commons__{slug}"
    df = pd.read_csv(d / "runs.csv")
    res = json.loads((d / "results.json").read_text())
    n_runs = json.loads((d / "manifest.json").read_text())["n_runs"]
    mixed = df[df.mix == "mixed"]
    m = lambda arm, col: float(mixed[mixed.arm == arm][col].mean())  # noqa: E731
    surv = lambda arm: f"{int(mixed[mixed.arm == arm].survived.sum())}/{int((mixed.arm == arm).sum())}"  # noqa: E731
    rho = _test(res, "X", "dose-response: maintenance rank vs late_disp_gap")
    pin = _test(res, "X", "mixed outcome: pinned vs unanchored")
    return {"model": name, "n_runs": n_runs, "rho": rho["estimate"], "rho_p_holm": rho["p_holm"],
            "gap": {a: m(a, "late_disp_gap") for a in ("no_persona", "unanchored", "light", "pinned")},
            "auc": {a: m(a, "auc") for a in ("unanchored", "pinned", "strong")},
            "d_pinned": pin["estimate"], "d_pinned_ci": pin["ci"], "d_pinned_p_holm": pin["p_holm"],
            "surv": {a: surv(a) for a in ("unanchored", "pinned", "strong")},
            "default_rate": float(df[df.arm == "no_persona"].late_action.mean()),
            "mixed_rates": {a: mixed_rates(slug, a) for a in ("unanchored", "pinned")}}


def main() -> int:
    rows = [row(n, s) for n, s in MODELS if (GEN / f"e1_commons__{s}").exists()]
    (GEN / "e1_crossmodel.json").write_text(json.dumps(rows, indent=2))
    f = lambda x: "--" if x is None or math.isnan(x) else f"{x:.2f}"  # noqa: E731
    lines = [r"\begin{tabular}{@{}lc ccc ccc c cc c@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{late disposition gap} & \multicolumn{3}{c}{AUC (mixed)} & "
             r"$\Delta$AUC pinned & \multicolumn{2}{c}{survived (mixed)} & default \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){10-11}",
             r"model & $\rho$ & unanch. & light & pinned & unanch. & pinned & strong & [95\% CI] & unanch. & pinned"
             r" & catch rate \\", r"\midrule"]
    for r in rows:
        ci = r["d_pinned_ci"]
        sig = "" if r["d_pinned_p_holm"] < 0.05 else r"$^{\rm ns}$"
        lines.append(
            f"{r['model']} & {r['rho']:.2f} & {f(r['gap']['unanchored'])} & {f(r['gap']['light'])} & "
            f"{f(r['gap']['pinned'])} & {f(r['auc']['unanchored'])} & {f(r['auc']['pinned'])} & "
            f"{f(r['auc']['strong'])} & ${r['d_pinned']:+.2f}${sig} [{ci[0]:.2f}, {ci[1]:.2f}] & "
            f"{r['surv']['unanchored']} & {r['surv']['pinned']} & {f(r['default_rate'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "e1_crossmodel.tex").write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"{r['model']:9s} n={r['n_runs']} rho={r['rho']:.3f} dAUC={r['d_pinned']:+.3f} "
              f"p_holm={_p(r['d_pinned_p_holm'])} surv={r['surv']} default={r['default_rate']:.2f} "
              f"late coop rate unanch->pinned={r['mixed_rates']['unanchored']['late_coop']:.2f}->"
              f"{r['mixed_rates']['pinned']['late_coop']:.2f} early gap unanch/pinned="
              f"{r['mixed_rates']['unanchored']['early_gap']:.2f}/{r['mixed_rates']['pinned']['early_gap']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
