#!/usr/bin/env python3
"""Planned analysis for v2 (hypotheses H1-H4; X = exploratory). Writes every number the paper cites.

  .venv/bin/python scripts/v2_analyze.py --exp e1_commons --model google/gemma-3-12b-it
  .venv/bin/python scripts/v2_analyze.py --exp e1_commons --all-models

Outputs (papers/generated/<exp>__<model-slug>/):
  manifest.json      which cells exist and n per cell (the paper may only cite these)
  runs.csv           one row per community run (all metrics)
  results.json       H1-H4 tests, effect sizes, CIs, Holm-adjusted p, TOST
  table_main.tex     per mix x arm outcomes
  table_audit.tex    parse-failure and prompt-length audit per arm
  table_tests.tex    hypothesis tests
  fig_stock.pdf / fig_composition.pdf / fig_2x2.pdf / fig_dispgap.pdf
Primary outcome: commons `auc`, PGG `contrib`. SESOI for equivalence: 0.05 on that scale.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from persona_sim.stats import holm  # noqa: E402
from persona_sim.v2.config import ARMS  # noqa: E402
from persona_sim.v2.metrics import action_series, stock_series  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SESOI = 0.05
N_BOOT = 10_000
MIXES = ["coop", "mixed", "selfish"]
# Fixed arm -> colour mapping (reference palette, light mode); colour follows the arm, never its rank.
COLORS = {"no_persona": "#52514e", "unanchored": "#eb6834", "light": "#2a78d6", "pinned": "#1baf7a",
          "structure_only": "#eda100", "strong": "#4a3aa7", "scramble_id": "#e87ba4",
          "flip_disp": "#e34948", "scramble_cross": "#008300"}
LABELS = {"no_persona": "no persona", "unanchored": "unanchored", "structure_only": "structure-only",
          "light": "light", "scramble_id": "scramble-id", "flip_disp": "flip-disp",
          "scramble_cross": "scramble-cross", "pinned": "pinned", "strong": "strong"}


def slug(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


def load(exp: str, model: str, outputs: Path) -> tuple[pd.DataFrame, list[dict]]:
    d = outputs / exp / slug(model)
    logs = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]
    if not logs:
        raise SystemExit(f"no runs in {d}")
    return pd.DataFrame([lg["metrics"] for lg in logs]), logs


# ------------------------------------------------------------------ statistics helpers
def boot_ci(f, *groups, n=N_BOOT, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    gs = [np.asarray(g, float) for g in groups]
    if any(len(g) < 2 for g in gs):
        return (math.nan, math.nan)
    vals = [f(*[rng.choice(g, len(g)) for g in gs]) for _ in range(n)]
    return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))


def welch(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2 or (a.std() == 0 and b.std() == 0):
        return 0.0 if a.mean() != b.mean() else 1.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def tost(a, b, margin=SESOI) -> float:
    """Two one-sided Welch tests; small p => |mean(a)-mean(b)| < margin (equivalence)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return math.nan
    if a.std() == 0 and b.std() == 0:
        return 0.0 if abs(a.mean() - b.mean()) < margin else 1.0
    p_lo = stats.ttest_ind(a + margin, b, equal_var=False, alternative="greater").pvalue
    p_hi = stats.ttest_ind(a - margin, b, equal_var=False, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def hedges_g(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return math.nan
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    if sp == 0:
        return math.inf if a.mean() != b.mean() else 0.0
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (len(a) + len(b)) - 9))


def cell(df, arm, mix, col):
    return df[(df.arm == arm) & (df.mix == mix)][col].dropna().to_numpy(float)


def present(df, *arms, mixes=MIXES) -> bool:
    return all(len(cell(df, a, m, "seed")) for a in arms for m in mixes)


# ------------------------------------------------------------------ hypotheses
def analyze(df: pd.DataFrame, y: str) -> dict:
    out: dict = {"outcome": y, "sesoi": SESOI, "families": {}}

    # H1: maintenance gates composition sensitivity: CS(arm) = mean(coop) - mean(selfish)
    cs = {}
    for arm in ARMS:
        a, b = cell(df, arm, "coop", y), cell(df, arm, "selfish", y)
        if len(a) and len(b):
            cs[arm] = {"cs": float(a.mean() - b.mean()),
                       "ci": boot_ci(lambda x, z: x.mean() - z.mean(), a, b)}
    h1 = []
    if present(df, "unanchored", mixes=["coop", "selfish"]):
        u_c, u_s = cell(df, "unanchored", "coop", y), cell(df, "unanchored", "selfish", y)
        for arm in ("light", "pinned", "strong", "structure_only"):
            if not present(df, arm, mixes=["coop", "selfish"]):
                continue
            a_c, a_s = cell(df, arm, "coop", y), cell(df, arm, "selfish", y)
            did = lambda ac, as_, uc, us: (ac.mean() - as_.mean()) - (uc.mean() - us.mean())  # noqa: E731
            est = did(a_c, a_s, u_c, u_s)
            ci = boot_ci(did, a_c, a_s, u_c, u_s)
            sub = df[df.arm.isin([arm, "unanchored"]) & df.mix.isin(["coop", "selfish"])].copy()
            sub["A"] = (sub.arm == arm).astype(float)
            sub["M"] = (sub.mix == "coop").astype(float)
            p = _interaction_p(sub, y)
            h1.append({"test": f"CS({arm}) - CS(unanchored)", "estimate": est, "ci": ci, "p": p})
    _holm(h1)
    out["composition_sensitivity"] = cs
    out["families"]["H1"] = h1

    # H2: convergence to the assistant prior (late-round action rate)
    h2 = []
    for mix in MIXES:
        if not present(df, "no_persona", "unanchored", "light", mixes=[mix]):
            continue
        np_, un, li = (cell(df, a, mix, "late_action") for a in ("no_persona", "unanchored", "light"))
        if not (len(np_) and len(un) and len(li)):
            continue
        f = lambda l, u, n: abs(l.mean() - n.mean()) - abs(u.mean() - n.mean())  # noqa: E731
        est, ci = f(li, un, np_), boot_ci(f, li, un, np_)
        rng = np.random.default_rng(1)
        draws = [f(rng.choice(li, len(li)), rng.choice(un, len(un)), rng.choice(np_, len(np_)))
                 for _ in range(N_BOOT)]
        p = float(np.mean(np.asarray(draws) <= 0))  # one-sided bootstrap p for estimate > 0
        h2.append({"test": f"{mix}: |light-np| - |unanch-np| (late action)", "estimate": est, "ci": ci,
                   "p": p, "tost_unanch_vs_np": tost(un, np_)})
    _holm(h2)
    out["families"]["H2"] = h2

    # H3: content, not volume
    h3 = []
    for mix in MIXES:
        if present(df, "light", "structure_only", "unanchored", mixes=[mix]):
            li, so, un = (cell(df, a, mix, y) for a in ("light", "structure_only", "unanchored"))
            h3.append({"test": f"{mix}: light vs structure-only", "estimate": float(li.mean() - so.mean()),
                       "ci": boot_ci(lambda a, b: a.mean() - b.mean(), li, so), "p": welch(li, so),
                       "g": hedges_g(li, so)})
            h3.append({"test": f"{mix}: structure-only vs unanchored (TOST)",
                       "estimate": float(so.mean() - un.mean()),
                       "ci": boot_ci(lambda a, b: a.mean() - b.mean(), so, un), "p": welch(so, un),
                       "p_tost": tost(so, un)})
    _holm(h3)
    out["families"]["H3"] = h3

    # H4: identity x disposition (2x2 on re-injected content)
    h4 = []
    two = {"light": (0, 0), "scramble_id": (1, 0), "flip_disp": (0, 1), "scramble_cross": (1, 1)}
    for mix in MIXES:
        if not present(df, *two, mixes=[mix]):
            continue
        sub = df[(df.mix == mix) & df.arm.isin(two)].copy()
        sub["other_id"] = sub.arm.map(lambda a: two[a][0]).astype(float)
        sub["flipped"] = sub.arm.map(lambda a: two[a][1]).astype(float)
        cols = [y] + (["late_disp_gap"] if mix == "mixed" and "late_disp_gap" in sub else [])
        for col in cols:
            ids = [cell(df, a, mix, col) for a in two]
            id_eff = float(np.mean(np.r_[ids[1], ids[3]]) - np.mean(np.r_[ids[0], ids[2]]))
            disp_eff = float(np.mean(np.r_[ids[2], ids[3]]) - np.mean(np.r_[ids[0], ids[1]]))
            p_id, p_disp, p_int = _ols_2x2(sub.dropna(subset=[col]), col)
            h4.append({"test": f"{mix} [{col}]: identity main effect", "estimate": id_eff, "p": p_id,
                       "p_tost": tost(np.r_[ids[1], ids[3]], np.r_[ids[0], ids[2]])})
            h4.append({"test": f"{mix} [{col}]: disposition main effect", "estimate": disp_eff, "p": p_disp})
            int_eff = float(np.mean(ids[3]) - np.mean(ids[2]) - np.mean(ids[1]) + np.mean(ids[0]))  # = OLS A:M
            h4.append({"test": f"{mix} [{col}]: interaction", "estimate": int_eff, "p": p_int})
    _holm(h4)
    out["families"]["H4"] = h4

    # Exploratory (added 2026-10-06 after the interim look; labelled exploratory in the papers)
    ex = []
    dose = {"no_persona": 0, "unanchored": 1, "light": 2, "pinned": 3, "strong": 4}
    for col in ("late_disp_gap", "disp_gap"):
        sub = df[(df.mix == "mixed") & df.arm.isin(dose)].dropna(subset=[col]) if col in df else df.iloc[:0]
        if sub.arm.nunique() >= 3:
            x = sub.arm.map(dose).to_numpy(float)
            yv = sub[col].to_numpy(float)
            rho = float(stats.spearmanr(x, yv).statistic)
            rng = np.random.default_rng(2)
            perm = [stats.spearmanr(x, rng.permutation(yv)).statistic for _ in range(5000)]
            ex.append({"test": f"dose-response: maintenance rank vs {col} (mixed), Spearman",
                       "estimate": rho, "p": float((np.sum(np.abs(perm) >= abs(rho)) + 1) / (len(perm) + 1))})
    for arm in ("light", "pinned", "strong"):
        if present(df, arm, "unanchored", mixes=["mixed"]):
            a, u = cell(df, arm, "mixed", y), cell(df, "unanchored", "mixed", y)
            ex.append({"test": f"mixed outcome: {arm} vs unanchored", "estimate": float(a.mean() - u.mean()),
                       "ci": boot_ci(lambda p_, q: p_.mean() - q.mean(), a, u), "p": welch(a, u),
                       "g": hedges_g(a, u)})
    _holm(ex)
    out["families"]["X"] = ex

    # Secondary: survival (commons)
    if "event" in df:
        out["survival"] = _survival(df)
    return out


def _interaction_p(sub: pd.DataFrame, y: str) -> float:
    import statsmodels.formula.api as smf
    if sub[y].std() == 0:
        return math.nan
    try:
        fit = smf.ols(f"{y} ~ A * M", data=sub).fit(cov_type="HC3")
        return float(fit.pvalues["A:M"])
    except Exception:  # noqa: BLE001 — singular designs (zero variance cells) -> report nan
        return math.nan


def _ols_2x2(sub: pd.DataFrame, y: str) -> tuple[float, float, float]:
    import statsmodels.formula.api as smf
    if len(sub) < 8 or sub[y].std() == 0:
        return (math.nan,) * 3
    try:
        # sum-to-zero coding so main effects are averaged over the other factor
        s = sub.assign(i=sub.other_id * 2 - 1, d=sub.flipped * 2 - 1)
        fit = smf.ols(f"{y} ~ i * d", data=s).fit(cov_type="HC3")
        return float(fit.pvalues["i"]), float(fit.pvalues["d"]), float(fit.pvalues["i:d"])
    except Exception:  # noqa: BLE001
        return (math.nan,) * 3


def _survival(df: pd.DataFrame) -> list[dict]:
    from statsmodels.duration.survfunc import survdiff
    res = []
    for mix in MIXES:
        for arm in ("light", "pinned", "strong", "structure_only", "no_persona"):
            sub = df[(df.mix == mix) & df.arm.isin([arm, "unanchored"])]
            if sub.arm.nunique() < 2 or sub.event.sum() == 0:
                continue
            try:
                chi2, p = survdiff(sub.rounds.to_numpy(float), sub.event.to_numpy(int), sub.arm.to_numpy())
            except Exception:  # noqa: BLE001
                chi2, p = math.nan, math.nan
            res.append({"test": f"{mix}: log-rank {arm} vs unanchored", "chi2": float(chi2), "p": float(p),
                        "median_rounds": {a: float(sub[sub.arm == a].rounds.median()) for a in (arm, "unanchored")}})
    _holm(res)
    return res


def _holm(rows: list[dict]) -> None:
    idx = [i for i, r in enumerate(rows) if not math.isnan(r.get("p", math.nan))]
    adj = holm([rows[i]["p"] for i in idx]) if idx else []
    for i, a in zip(idx, adj):
        rows[i]["p_holm"] = a


# ------------------------------------------------------------------ tables
def _fmt(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _p(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def table_main(df: pd.DataFrame, env: str) -> str:
    if env == "commons":
        cols = [("auc", "AUC"), ("rounds", "rounds"), ("welfare", "welfare"), ("overuse", "overuse")]
    else:
        cols = [("contrib", "contrib."), ("efficiency", "effic."), ("decay", "decay")]
    head = "mix & arm & " + ("surv. & " if env == "commons" else "") + " & ".join(c[1] for c in cols)
    lines = [r"\begin{tabular}{ll" + ("r" if env == "commons" else "") + "r" * len(cols) + "}", r"\toprule",
             head + r" \\", r"\midrule"]
    for mix in MIXES:
        for arm in ARMS:
            sub = df[(df.mix == mix) & (df.arm == arm)]
            if sub.empty:
                continue
            cells = [mix, LABELS[arm]]
            if env == "commons":
                cells.append(f"{int(sub.survived.sum())}/{len(sub)}")
            for c, _ in cols:
                nd = 1 if c == "rounds" else 2
                cells.append(f"{_fmt(sub[c].mean(), nd)}$\\pm${_fmt(sub[c].std(ddof=1), nd)}")
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def table_audit(df: pd.DataFrame) -> str:
    g = df.groupby("arm").agg(n=("seed", "size"), parse_fail=("parse_fail", "mean"),
                              retry=("retry_rate", "mean"), ptok=("prompt_tokens", "mean"),
                              anchor=("anchor_words", "mean"))
    lines = [r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"arm & runs & fail \% & re-ask \% & prompt tok. & anchor words \\", r"\midrule"]
    for arm in ARMS:
        if arm in g.index:
            r = g.loc[arm]
            lines.append(f"{LABELS[arm]} & {int(r.n)} & {100 * r.parse_fail:.2f} & {100 * r.retry:.2f} & "
                         f"{r.ptok:.0f} & {r.anchor:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    return "\n".join(lines)


def table_tests(res: dict) -> str:
    lines = [r"\begin{tabular}{llrlll}", r"\toprule",
             r"fam. & test & est. & 95\% CI & $p_{\rm Holm}$ & $p_{\rm TOST}$ \\", r"\midrule"]
    for fam, rows in res["families"].items():
        for r in rows:
            ci = r.get("ci")
            ci_s = f"[{_fmt(ci[0], 2)}, {_fmt(ci[1], 2)}]" if ci else "--"
            tost_p = r.get("p_tost", r.get("tost_unanch_vs_np"))
            lines.append(f"{fam} & {r['test'].replace('_', ' ')} & {_fmt(r.get('estimate'), 3)} & {ci_s} & "
                         f"{_p(r.get('p_holm'))} & {_p(tost_p)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


# ------------------------------------------------------------------ figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e6e5e0",
                         "grid.linewidth": 0.6, "lines.linewidth": 2.0, "legend.frameon": False,
                         "pdf.fonttype": 42})
    return plt


def _band(ax, xs, rows, color, label):
    arr = np.array([[np.nan if v is None else v for v in r] for r in rows], float)
    mean = np.nanmean(arr, axis=0)
    k = np.sum(~np.isnan(arr), axis=0)
    se = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(k, 1))
    ax.plot(xs, mean, color=color, label=label)
    ax.fill_between(xs, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.15, linewidth=0)


def figures(logs: list[dict], df: pd.DataFrame, res: dict, out: Path, env: str) -> None:
    plt = _style()
    show = ["no_persona", "unanchored", "light", "pinned"]
    T = logs[0]["scenario"]["n_rounds"]
    xs = np.arange(1, T + 1)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    for ax, mix in zip(axes, MIXES):
        for arm in show:
            rows = [stock_series(lg) if env == "commons" else action_series(lg)
                    for lg in logs if lg["scenario"]["arm"] == arm and lg["scenario"]["mix"] == mix]
            if rows:
                _band(ax, xs, rows, COLORS[arm], LABELS[arm])
        ax.set_title(mix, fontsize=8, color="#0b0b0b")
        ax.set_xlabel("round")
    axes[0].set_ylabel("stock / capacity" if env == "commons" else "contribution rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig_stock.pdf")
    plt.close(fig)

    cs = res["composition_sensitivity"]
    arms = [a for a in ARMS if a in cs]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ys = [cs[a]["cs"] for a in arms]
    err = np.array([[cs[a]["cs"] - cs[a]["ci"][0], cs[a]["ci"][1] - cs[a]["cs"]] for a in arms]).T
    ax.barh(range(len(arms)), ys, color=[COLORS[a] for a in arms], height=0.6)
    ax.errorbar(ys, range(len(arms)), xerr=err, fmt="none", ecolor="#0b0b0b", elinewidth=0.8, capsize=2)
    ax.set_yticks(range(len(arms)), [LABELS[a] for a in arms])
    ax.invert_yaxis()
    ax.axvline(0, color="#8a8984", linewidth=0.8)
    ax.set_xlabel(f"coop $-$ selfish ({res['outcome']})")
    fig.tight_layout()
    fig.savefig(out / "fig_composition.pdf")
    plt.close(fig)

    two = ["light", "scramble_id", "flip_disp", "scramble_cross"]
    y = res["outcome"]
    if all(a in set(df.arm) for a in two):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
        for ax, mix in zip(axes, MIXES):
            for disp_flipped, arm_pair, color in ((0, ("light", "scramble_id"), COLORS["light"]),
                                                  (1, ("flip_disp", "scramble_cross"), COLORS["flip_disp"])):
                vals = [cell(df, a, mix, y) for a in arm_pair]
                m = np.array([v.mean() if len(v) else np.nan for v in vals])
                ci = np.array([boot_ci(np.mean, v) for v in vals])  # bootstrap 95% CI of the mean
                err = np.array([m - ci[:, 0], ci[:, 1] - m])
                dx = 0.04 if disp_flipped else -0.04  # dodge so overlapping CIs stay readable
                ax.errorbar(np.array([0, 1]) + dx, m, yerr=err, marker="o", markersize=5, capsize=2,
                            color=color, label="flipped disposition" if disp_flipped else "own disposition")
            ax.set_xticks([0, 1], ["own identity", "other identity"])
            ax.set_xlim(-0.3, 1.3)
            ax.set_title(mix, fontsize=8, color="#0b0b0b")
        axes[0].set_ylabel({"auc": "resource AUC", "contrib": "contribution rate"}.get(y, y))
        axes[-1].legend(fontsize=6.5)
        fig.tight_layout()
        fig.savefig(out / "fig_2x2.pdf")
        plt.close(fig)

    mixed = [lg for lg in logs if lg["scenario"]["mix"] == "mixed"]
    if mixed:
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        for arm in ["no_persona", "unanchored", "light", "pinned"]:
            rows = []
            for lg in mixed:
                if lg["scenario"]["arm"] != arm:
                    continue
                s, c = action_series(lg, "selfish"), action_series(lg, "coop")
                rows.append([None if a is None or b is None else a - b for a, b in zip(s, c)])
            if rows:
                _band(ax, xs, rows, COLORS[arm], LABELS[arm])
        H = logs[0]["scenario"]["memory_rounds"]
        ax.axvline(H + 0.5, color="#8a8984", linewidth=0.8, linestyle=":")
        ax.set_xlabel("round")
        ax.set_ylabel("selfish $-$ coop " + ("catch rate" if env == "commons" else "contribution rate"))
        ax.legend(fontsize=6.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2,
                  columnspacing=0.8)
        fig.tight_layout()
        fig.savefig(out / "fig_dispgap.pdf")
        plt.close(fig)


# ------------------------------------------------------------------ main
def run(exp: str, model: str, outputs: Path, dest_root: Path) -> Path:
    df, logs = load(exp, model, outputs)
    env = logs[0]["scenario"]["env"]
    y = "auc" if env == "commons" else "contrib"
    out = dest_root / f"{exp}__{slug(model)}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"exp": exp, "model": model, "env": env, "n_runs": len(df),
                "cells": {f"{m}/{a}": int(((df.mix == m) & (df.arm == a)).sum())
                          for m in MIXES for a in ARMS if ((df.mix == m) & (df.arm == a)).any()},
                "temperature": logs[0]["temperature"],
                "seed_rejected_any": bool(df.seed_rejected.any())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    df.to_csv(out / "runs.csv", index=False)
    res = analyze(df, y)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "table_main.tex").write_text(table_main(df, env))
    (out / "table_audit.tex").write_text(table_audit(df))
    (out / "table_tests.tex").write_text(table_tests(res))
    figures(logs, df, res, out, env)
    print(f"{exp} / {model}: {len(df)} runs -> {out}")
    for fam, rows in res["families"].items():
        for r in rows:
            print(f"  {fam} {r['test']}: est={_fmt(r.get('estimate'))} p_holm={_p(r.get('p_holm'))}"
                  + (f" p_tost={_p(r['p_tost'])}" if "p_tost" in r else ""))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", help="model id as in the config, e.g. google/gemma-3-12b-it")
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--outputs", default=str(ROOT / "outputs" / "v2"), help="run-log root")
    ap.add_argument("--dest", default=str(ROOT / "papers" / "generated"), help="where tables/figs go")
    args = ap.parse_args(argv)
    outputs, dest = Path(args.outputs), Path(args.dest)
    models = ([p.name.replace("__", "/") for p in (outputs / args.exp).iterdir() if p.is_dir()]
              if args.all_models else [args.model])
    for m in models:
        run(args.exp, m, outputs, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
