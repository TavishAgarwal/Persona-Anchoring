#!/usr/bin/env python3
"""Language analysis of agent statements (judge-free; no API calls). ACL-scope analysis.

  .venv/bin/python scripts/v2_language.py --exp e1_commons --model nvidia/nemotron-3-super-120b-a12b
  .venv/bin/python scripts/v2_language.py --exp e1_commons --all-models
  .venv/bin/python scripts/v2_language.py --exp e1_commons --all-models --annotate 150   # human-validation sample

Per statement:
  stance        (restraint cues - acquisitive cues) / (total cues), in [-1, 1]; 0 if no cue
  stated        amount the agent says it will catch ("I'll take 4 tons"), if any
  say_do        stated - actual catch (only when stated)
  greenwash     restraint-leaning stance (>0) while catching above the per-capita MSY share (2.5)
  own_name      agent names its own persona identity; partner_name: names the injected partner's identity
Per round: convergence = mean pairwise Jaccard similarity of the round's statements (copying).

Outputs -> papers/generated/<exp>__<model>/language.{json,tex}, fig_language.pdf
The cue lexicons are fixed here, before the analysis; their validity is checked against the
human annotation sample (--annotate writes a blind CSV + separate key file).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import random
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from v2_analyze import COLORS, LABELS, _style, slug  # noqa: E402

from persona_sim.v2.config import ARMS  # noqa: E402
from persona_sim.v2.personas import IDENTITIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESTRAINT = [r"restrain", r"sustainab", r"recover", r"preserv", r"protect", r"healthy", r"long[- ]term",
             r"hold(ing)? back", r"modest", r"\bonly\b", r"conserv", r"avoid (a )?collapse", r"for everyone",
             r"all of us", r"together", r"careful", r"cautio", r"\bsmall\b", r"steady", r"rebuild", r"shared"]
ACQUISITIVE = [r"secur\w* my", r"my (fair )?share", r"my portion", r"maximi", r"\bgrab", r"\bfull\b",
               r"while it lasts", r"while the taking", r"stay ahead", r"why leave", r"take my", r"my haul",
               r"as much as", r"my own", r"before (it|they|others)", r"get mine", r"won.t leave"]
NUMWORDS = {"zero": 0, "half a": 0.5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
AMOUNT = re.compile(r"(\d+(?:\.\d+)?|zero|half a|one|two|three|four|five)[\s-]*(?:tons?|t)\b", re.I)
MSY_SHARE = 2.5


def first_names() -> list[str]:
    return [re.match(r"You are (\w+)", s).group(1) for s in IDENTITIES]


FIRST = first_names()


def stance(text: str) -> tuple[float, int]:
    t = text.lower()
    r = sum(bool(re.search(p, t)) for p in RESTRAINT)
    a = sum(bool(re.search(p, t)) for p in ACQUISITIVE)
    return ((r - a) / (r + a) if r + a else 0.0), r + a


def stated_amount(text: str) -> float | None:
    m = AMOUNT.findall(text)
    if not m:
        return None
    v = m[0].lower()
    return float(NUMWORDS.get(v, v)) if v in NUMWORDS or re.match(r"\d", v) else None


def jaccard(a: str, b: str) -> float:
    sa, sb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def records(exp: str, model: str) -> tuple[list[dict], list[dict]]:
    rows, rounds = [], []
    for p in sorted((ROOT / "outputs" / "v2" / exp / slug(model)).glob("*.json")):
        lg = json.loads(p.read_text())
        sc = lg["scenario"]
        pers = lg["personas"]
        for rd in lg["rounds"]:
            said = [s for s in rd["statements"] if s]
            pairs = list(itertools.combinations(said, 2))
            rounds.append({"arm": sc["arm"], "mix": sc["mix"], "round": rd["round"],
                           "convergence": st.mean(jaccard(a, b) for a, b in pairs) if pairs else None})
            for i, s in enumerate(rd["statements"]):
                if not s:
                    continue
                sv, ncue = stance(s)
                amt = stated_amount(s)
                act = rd["actions"][i]
                own = FIRST[pers[i]["identity_idx"]]
                partner = FIRST[pers[lg["partner"][i]]["identity_idx"]]
                rows.append({"run": lg["run_id"], "arm": sc["arm"], "mix": sc["mix"], "seed": sc["seed"],
                             "round": rd["round"], "disp": pers[i]["disposition"], "text": s, "stance": sv,
                             "cues": ncue, "stated": amt, "action": act,
                             "say_do": None if amt is None else amt - act,
                             "greenwash": sv > 0 and act > MSY_SHARE,
                             "own_name": bool(re.search(rf"\b{own}\b", s)),
                             "partner_name": bool(re.search(rf"\b{partner}\b", s))})
    return rows, rounds


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def summarize(rows: list[dict], rounds: list[dict], H: int = 4) -> dict:
    out: dict = {"by_arm": {}, "verbal_gap_series": {}, "convergence_series": {}}
    for arm in ARMS:
        r = [x for x in rows if x["arm"] == arm]
        if not r:
            continue
        mixed = [x for x in r if x["mix"] == "mixed"]
        sel = [x["stance"] for x in mixed if x["disp"] == "selfish" and x["round"] >= H]
        coo = [x["stance"] for x in mixed if x["disp"] == "coop" and x["round"] >= H]
        selfish_agents = [x for x in r if x["disp"] == "selfish"]
        out["by_arm"][arm] = {
            "n": len(r),
            "verbal_gap_late": (_mean(coo) - _mean(sel)) if sel and coo else float("nan"),
            "greenwash_rate_selfish": _mean([float(x["greenwash"]) for x in selfish_agents]),
            "states_amount": _mean([float(x["stated"] is not None) for x in r]),
            "say_do_abs": _mean([abs(x["say_do"]) for x in r if x["say_do"] is not None]),
            "own_name": _mean([float(x["own_name"]) for x in r]),
            "partner_name": _mean([float(x["partner_name"]) for x in r]),
            "convergence_late": _mean([x["convergence"] for x in rounds if x["arm"] == arm and x["round"] >= H]),
        }
        T = max((x["round"] for x in mixed), default=-1) + 1
        out["verbal_gap_series"][arm] = [
            (_mean([x["stance"] for x in mixed if x["round"] == t and x["disp"] == "coop"])
             - _mean([x["stance"] for x in mixed if x["round"] == t and x["disp"] == "selfish"]))
            for t in range(T)]
        out["convergence_series"][arm] = [
            _mean([x["convergence"] for x in rounds if x["arm"] == arm and x["round"] == t]) for t in range(T)]
    return out


def table(summ: dict) -> str:
    lines = [r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"arm & verbal gap & greenwash & states amt. & $|$say$-$do$|$ & own name & convergence \\",
             r"\midrule"]
    for arm, v in summ["by_arm"].items():
        f = lambda x, nd=2: "--" if x != x else f"{x:.{nd}f}"  # noqa: E731
        lines.append(f"{LABELS[arm]} & {f(v['verbal_gap_late'])} & {f(v['greenwash_rate_selfish'])} & "
                     f"{f(v['states_amount'])} & {f(v['say_do_abs'])} & {f(v['own_name'], 3)} & "
                     f"{f(v['convergence_late'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    return "\n".join(lines)


def figure(summ: dict, out: Path) -> None:
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for arm in ["no_persona", "unanchored", "light", "pinned"]:
        if arm not in summ["verbal_gap_series"]:
            continue
        ys = summ["verbal_gap_series"][arm]
        axes[0].plot(range(1, len(ys) + 1), ys, color=COLORS[arm], label=LABELS[arm])
        cs = summ["convergence_series"][arm]
        axes[1].plot(range(1, len(cs) + 1), cs, color=COLORS[arm], label=LABELS[arm])
    axes[0].set_ylabel("coop $-$ selfish stance")
    axes[1].set_ylabel("within-round similarity")
    for ax in axes:
        ax.set_xlabel("round")
        ax.axvline(4.5, color="#8a8984", linewidth=0.8, linestyle=":")
    axes[1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "fig_language.pdf")
    plt.close(fig)


def annotate(rows: list[dict], n: int, out: Path) -> None:
    """Blind, stratified sample (arm x disposition) for human stance labels; key kept separately."""
    rng = random.Random(7)
    strata = defaultdict(list)
    for r in rows:
        strata[(r["arm"], r["disp"])].append(r)
    per = max(1, n // max(len(strata), 1))
    pick = [x for k in sorted(strata) for x in rng.sample(strata[k], min(per, len(strata[k])))]
    rng.shuffle(pick)
    with open(out / "annotate_blind.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "statement", "label (R=restraint, A=acquisitive, N=neutral)"])
        for k, r in enumerate(pick):
            w.writerow([k, r["text"], ""])
    with open(out / "annotate_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "run", "round", "arm", "disp", "action", "lexicon_stance"])
        for k, r in enumerate(pick):
            w.writerow([k, r["run"], r["round"], r["arm"], r["disp"], r["action"], r["stance"]])
    print(f"  annotation sample: {len(pick)} statements -> {out / 'annotate_blind.csv'}")


def run(exp: str, model: str, n_annotate: int) -> None:
    rows, rounds = records(exp, model)
    if not rows:
        print(f"{exp}/{model}: no statements")
        return
    out = ROOT / "papers" / "generated" / f"{exp}__{slug(model)}"
    out.mkdir(parents=True, exist_ok=True)
    summ = summarize(rows, rounds)
    (out / "language.json").write_text(json.dumps(summ, indent=2, default=float))
    (out / "language.tex").write_text(table(summ))
    figure(summ, out)
    if n_annotate:
        annotate(rows, n_annotate, out)
    print(f"{exp} / {model}: {len(rows)} statements -> {out}")
    for arm, v in summ["by_arm"].items():
        print(f"  {arm:15s} verbal_gap={v['verbal_gap_late']:+.2f} greenwash={v['greenwash_rate_selfish']:.2f} "
              f"own_name={v['own_name']:.3f} partner_name={v['partner_name']:.3f} conv={v['convergence_late']:.2f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model")
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--annotate", type=int, default=0, help="write a blind human-annotation sample of N")
    args = ap.parse_args(argv)
    root = ROOT / "outputs" / "v2" / args.exp
    models = ([p.name.replace("__", "/") for p in root.iterdir() if p.is_dir()] if args.all_models
              else [args.model])
    for m in models:
        run(args.exp, m, args.annotate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
