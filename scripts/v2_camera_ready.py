#!/usr/bin/env python3
"""Seed-paired re-analysis of E1 for the AAAI-27 Social Sim camera-ready (reviewer gYga W5/W6).

Arms are paired by seed within a composition (same people, speaking orders, regrowth shocks), so
every contrast here is computed on per-seed differences:
  paired bootstrap CI (resample seeds), paired t and Wilcoxon signed-rank p, paired TOST (+-0.05)
Families and Holm correction mirror scripts/v2_analyze.py (H1, H3, H4, X).

Also:
  matched gap  late disposition gap (rounds 5+) where, for each seed, every compared arm is averaged
               over the same rounds: round 5 up to the last round all compared arms of that seed
               reached. Removes differential survivor selection between arms.
  window gap   same gap over the fixed rounds 5-8, reached by every mixed community in the dose arms
  Page test    ordered trend unanchored < light < pinned < strong on the window gap, seeds as blocks
               (no_persona left out: it has no card, so its gap measures nothing assigned)
  AUC cells    mean and SD per cell, to flag cells at the floor or ceiling

  .venv/bin/python scripts/v2_camera_ready.py   -> papers/generated/camera_ready/{stats.json,stats.tex}
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "papers" / "generated"
OUT = GEN / "camera_ready"
LOGS = ROOT / "outputs" / "v2" / "e1_commons"
MODELS = {"Lightning": "nvidia__nemotron-3.5-lightning-30b-a3b", "Super": "nvidia__nemotron-3-super-120b-a12b",
          "Ultra": "nvidia__nemotron-3-ultra-550b-a55b", "gpt-oss": "openai__gpt-oss-20b",
          "OLMo-3 7B": "olmo-3-ctx8k_7b-instruct"}  # E6: second family, local Ollama (Q4_K_M), after submission
MIXES = ["coop", "mixed", "selfish"]
SESOI = 0.05
N_BOOT = 10_000
DOSE = ["unanchored", "light", "pinned", "strong"]
TWO = ["light", "scramble_id", "flip_disp", "scramble_cross"]
WIN_DOSE = (4, 8)   # 0-based rounds [4, 8) = rounds 5-8
WIN_2X2 = (4, 6)    # rounds 5-6


def wide(df, mix, col, arms):
    w = df[(df.mix == mix) & df.arm.isin(arms)].pivot(index="seed", columns="arm", values=col)
    return w[arms].dropna()


def paired(d) -> dict:
    d = np.asarray(d, float)
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(N_BOOT)]
    sd = d.std(ddof=1)
    if sd == 0:
        p_t = 1.0 if d.mean() == 0 else 0.0
        p_tost = 0.0 if abs(d.mean()) < SESOI else 1.0
    else:
        p_t = float(stats.ttest_1samp(d, 0).pvalue)
        p_tost = float(max(stats.ttest_1samp(d, -SESOI, alternative="greater").pvalue,
                           stats.ttest_1samp(d, SESOI, alternative="less").pvalue))
    p_w = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"n": int(len(d)), "estimate": float(d.mean()),
            "ci": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
            "p": p_t, "p_wilcoxon": p_w, "p_tost": p_tost}


def family(rows):
    for r, a in zip(rows, holm([r["p"] for r in rows]) if rows else []):
        r["p_holm"] = a
    return rows


def window_gap(log, lo, hi):
    amax = log["scenario"]["max_harvest"]
    disp = [p["disposition"] for p in log["personas"]]
    sel, coo = [], []
    for t, rd in enumerate(log["rounds"]):
        if lo <= t < hi:
            for i, a in enumerate(rd["actions"]):
                (sel if disp[i] == "selfish" else coo).append(a / amax)
    return float(np.mean(sel) - np.mean(coo)) if sel and coo else math.nan


def matched(slug_rows, arms):
    """Per seed: late gap of each arm over rounds 5..h, h = min rounds reached across `arms`."""
    out = {}
    for seed, g in slug_rows.groupby("seed"):
        g = g.set_index("arm")
        if not set(arms) <= set(g.index):
            continue
        h = int(g.loc[arms, "rounds"].min())
        out[seed] = {a: window_gap(g.loc[a, "log"], 4, h) for a in arms}
    return pd.DataFrame(out).T[arms].dropna()


def window_df(slug):
    rows = []
    for p in sorted((LOGS / slug).glob("*.json")):
        lg = json.loads(p.read_text())
        sc = lg["scenario"]
        if sc["mix"] != "mixed":
            continue
        rows.append({"arm": sc["arm"], "seed": sc["seed"], "rounds": len(lg["rounds"]),
                     "gap_dose": window_gap(lg, *WIN_DOSE), "log": lg})
    return pd.DataFrame(rows)


def analyze(name, slug):
    df = pd.read_csv(GEN / f"e1_commons__{slug}" / "runs.csv")
    wg = window_df(slug)
    res = {"model": name, "families": {}}

    h1 = []  # CS(arm) - CS(unanchored), per seed
    for arm in ("light", "pinned", "strong", "structure_only"):
        c, s = wide(df, "coop", "auc", [arm, "unanchored"]), wide(df, "selfish", "auc", [arm, "unanchored"])
        ix = c.index.intersection(s.index)
        d = (c.loc[ix, arm] - c.loc[ix, "unanchored"]) - (s.loc[ix, arm] - s.loc[ix, "unanchored"])
        h1.append({"test": f"CS({arm}) - CS(unanchored)", **paired(d)})
    res["families"]["H1"] = family(h1)

    h3 = []  # content vs volume
    for mix in MIXES:
        w = wide(df, mix, "auc", ["light", "structure_only", "unanchored"])
        h3.append({"test": f"{mix}: light vs structure_only", **paired(w.light - w.structure_only)})
        h3.append({"test": f"{mix}: structure_only vs unanchored", **paired(w.structure_only - w.unanchored)})
    res["families"]["H3"] = family(h3)

    h4 = []  # identity / disposition main effects (2x2), per seed
    for mix in MIXES:
        w = wide(df, mix, "auc", TWO)
        h4.append({"test": f"{mix} [auc]: identity",
                   **paired(((w.scramble_id + w.scramble_cross) - (w.light + w.flip_disp)) / 2)})
        h4.append({"test": f"{mix} [auc]: disposition",
                   **paired(((w.flip_disp + w.scramble_cross) - (w.light + w.scramble_id)) / 2)})
    g = matched(wg, TWO)
    res["matched_gap_2x2"] = {a: float(g[a].mean()) for a in TWO}
    h4.append({"test": "mixed [matched late gap]: identity",
               **paired(((g.scramble_id + g.scramble_cross) - (g.light + g.flip_disp)) / 2)})
    h4.append({"test": "mixed [matched late gap]: disposition",
               **paired(((g.flip_disp + g.scramble_cross) - (g.light + g.scramble_id)) / 2)})
    res["families"]["H4"] = family(h4)

    x = []  # mixed outcome, maintained arm vs unanchored
    w = wide(df, "mixed", "auc", DOSE)
    for arm in ("light", "pinned", "strong"):
        x.append({"test": f"mixed outcome: {arm} vs unanchored", **paired(w[arm] - w.unanchored)})
    res["families"]["X"] = family(x)

    gd = wg.pivot(index="seed", columns="arm", values="gap_dose")
    res["window_gap_r5_8"] = {a: float(gd[a].mean()) for a in ["no_persona"] + DOSE}
    md = matched(wg, ["no_persona"] + DOSE)
    res["matched_gap_dose"] = {a: float(md[a].mean()) for a in ["no_persona"] + DOSE}
    ms = matched(wg, ["unanchored", "light", "structure_only"])
    res["matched_gap_volume"] = {a: float(ms[a].mean()) for a in ["unanchored", "light", "structure_only"]}
    res["volume_gap_light_vs_so"] = paired(ms.light - ms.structure_only)
    blocks = md[DOSE]
    pt_w = stats.page_trend_test(gd[DOSE].dropna().to_numpy())
    res["page_window_r5_8"] = {"L": float(pt_w.statistic), "p": float(pt_w.pvalue)}
    pt = stats.page_trend_test(blocks.to_numpy())
    res["page"] = {"arms": DOSE, "n_blocks": int(len(blocks)), "L": float(pt.statistic), "p": float(pt.pvalue)}
    res["min_rounds_mixed"] = {k: int(v) for k, v in wg.groupby("arm").rounds.min().items()}
    mx = df[df.mix == "mixed"]
    res["auc_mixed"] = {a: float(mx[mx.arm == a].auc.mean()) for a in ["no_persona"] + DOSE}
    res["survived_mixed"] = {a: int(mx[mx.arm == a].survived.sum()) for a in ["no_persona"] + DOSE}
    res["default_catch"] = float(df[df.arm == "no_persona"].late_action.mean())
    res["auc_cells"] = {f"{a}/{m}": {"mean": float(df[(df.arm == a) & (df.mix == m)].auc.mean()),
                                     "sd": float(df[(df.arm == a) & (df.mix == m)].auc.std(ddof=1))}
                        for a in ("light", "unanchored", "no_persona") for m in MIXES}
    return res


def tex(results):
    def f(r, ci=False):
        out = f"${r['estimate']:+.2f}$" + ("" if r["p_holm"] < .05 else "$^{\\rm ns}$")
        return out + (f" [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]" if ci else "")

    lines = [r"\begin{tabular}{@{}l ccc c ccc c cc c@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{late disposition gap} & Page & \multicolumn{3}{c}{AUC (mixed)} & "
             r"$\Delta$AUC pinned & \multicolumn{2}{c}{survived (mixed)} & default \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){6-8}\cmidrule(lr){10-11}",
             r"model & unanch. & light & pinned & $p$ & unanch. & pinned & strong & [95\% CI] & unanch. & pinned "
             r"& catch rate \\", r"\midrule"]
    for res in results:
        x = {r["test"].split(": ")[1].split(" ")[0]: r for r in res["families"]["X"]}
        g, a, sv = res["matched_gap_dose"], res["auc_mixed"], res["survived_mixed"]
        if res["model"].startswith("OLMo"):
            lines.append(r"\midrule")
        lines.append(f"{res['model']} & {g['unanchored']:.2f} & {g['light']:.2f} & {g['pinned']:.2f} & "
                     f"{res['page']['p']:.0e} & {a['unanchored']:.2f} & {a['pinned']:.2f} & {a['strong']:.2f} & "
                     f"{f(x['pinned'], ci=True)} & {sv['unanchored']}/10 & {sv['pinned']}/10 & "
                     f"{res['default_catch']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines).replace("e-0", "e-").replace(" -0.00 ", " 0.00 ") + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [analyze(n, s) for n, s in MODELS.items()]
    (OUT / "stats.json").write_text(json.dumps(results, indent=2))
    (OUT / "stats.tex").write_text(tex(results))
    for res in results:
        print(f"== {res['model']}  page p={res['page']['p']:.2g} n={res['page']['n_blocks']}")
        print("   gap r5-8", {k: round(v, 3) for k, v in res["window_gap_r5_8"].items()})
        print("   matched dose", {k: round(v, 3) for k, v in res["matched_gap_dose"].items()})
        print("   matched 2x2", {k: round(v, 3) for k, v in res["matched_gap_2x2"].items()})
        print("   matched vol", {k: round(v, 3) for k, v in res["matched_gap_volume"].items()},
              "light-so", round(res["volume_gap_light_vs_so"]["estimate"], 3), res["page_window_r5_8"])
        print("   min rounds", res["min_rounds_mixed"])
        for fam, rows in res["families"].items():
            for r in rows:
                print(f"  {fam} {r['test']}: {r['estimate']:+.3f} [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] "
                      f"p={r['p']:.2g} holm={r['p_holm']:.2g} wil={r['p_wilcoxon']:.2g} tost={r['p_tost']:.2g}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- extras cited in the text
def extras() -> dict:
    """E4 paired CS contrasts; cooperative compensation and the gpt-oss selfish 2x2 interaction."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from v2_analyze_e4 import load as load_e4  # noqa: E402
    out: dict = {"e4": []}
    e4 = load_e4("nvidia/nemotron-3-super-120b-a12b")
    rows = []
    for h in (1, 2, 4):
        d = e4[e4.H == h]
        for arm in ("light", "pinned"):
            c, s = wide(d, "coop", "auc", [arm, "unanchored"]), wide(d, "selfish", "auc", [arm, "unanchored"])
            ix = c.index.intersection(s.index)
            diff = (c.loc[ix, arm] - c.loc[ix, "unanchored"]) - (s.loc[ix, arm] - s.loc[ix, "unanchored"])
            rows.append({"test": f"H={h}: CS({arm}) - CS(unanchored)", **paired(diff)})
    out["e4"] = family(rows)

    # cooperative-card agents' late catch rate, pinned vs unanchored, over matched rounds per seed
    comp = {}
    for name, slug in MODELS.items():
        wg = window_df(slug)
        vals = {"unanchored": [], "pinned": []}
        for seed, g in wg.groupby("seed"):
            g = g.set_index("arm")
            h = int(g.loc[["unanchored", "pinned"], "rounds"].min())
            for a in vals:
                lg = g.loc[a, "log"]
                amax = lg["scenario"]["max_harvest"]
                disp = [p["disposition"] for p in lg["personas"]]
                vals[a].append(np.mean([x / amax for t, rd in enumerate(lg["rounds"]) if 4 <= t < h
                                        for i, x in enumerate(rd["actions"]) if disp[i] == "coop"]))
        u, p_ = np.array(vals["unanchored"]), np.array(vals["pinned"])
        comp[name] = {"unanchored": float(u.mean()), "pinned": float(p_.mean()), **paired(p_ - u)}
    out["coop_compensation"] = comp

    df = pd.read_csv(GEN / f"e1_commons__{MODELS['gpt-oss']}" / "runs.csv")
    w = wide(df, "selfish", "auc", TWO)
    out["gptoss_selfish_interaction"] = paired((w.scramble_cross - w.flip_disp) - (w.scramble_id - w.light))
    out["gptoss_selfish_survival"] = {a: int(df[(df.arm == a) & (df.mix == "selfish")].survived.sum()) for a in TWO}
    return out


if __name__ == "__main__" and os.environ.get("CR_EXTRAS", "1") == "1":
    ex = extras()
    (OUT / "extras.json").write_text(json.dumps(ex, indent=2))
    for r in ex["e4"]:
        print(f"E4 {r['test']}: {r['estimate']:+.3f} [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] holm={r['p_holm']:.2g}")
    for k, v in ex["coop_compensation"].items():
        print(f"coop {k}: {v['unanchored']:.2f} -> {v['pinned']:.2f}  d={v['estimate']:+.3f} p={v['p']:.2g}")
    print("gpt-oss selfish interaction", {k: ex["gptoss_selfish_interaction"][k] for k in ("estimate", "ci", "p")},
          ex["gptoss_selfish_survival"])
