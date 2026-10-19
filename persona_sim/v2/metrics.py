"""Per-run outcome metrics (graded, not just binary survival) + audit metrics.

Commons
  auc            mean over t=1..T of stock_t / C, with 0 after collapse   (primary)
  rounds         rounds completed before collapse (T if survived), censored flag for KM/Cox
  welfare        total catch / (MSY * T): 1.0 = harvesting at MSY every round
  overuse        share of agent-rounds catching more than MSY/n (GovSim-style over-usage)
  gini           Gini of cumulative catch across agents
PGG
  contrib        mean contribution / endowment                            (primary)
  efficiency     realised group payoff / payoff if everyone contributed fully
  decay          OLS slope of per-round mean contribution rate over rounds
Both
  disp_gap       mixed mix: mean action of selfish-card agents minus coop-card agents
                 (behavioural persona fidelity; 0 = the two personas behave the same)
  late_action    mean per-agent action rate in rounds >= H (after the briefing left memory)
  parse_fail     share of decisions whose reply never parsed (imputed)
  prompt_tokens  mean prompt tokens per decision (length audit)
"""
from __future__ import annotations

import statistics as st


def gini(xs: list[float]) -> float:
    xs = sorted(max(x, 0.0) for x in xs)
    n, tot = len(xs), sum(xs)
    if n == 0 or tot == 0:
        return 0.0
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    return (2 * cum) / (n * tot) - (n + 1) / n


def _slope(ys: list[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    xbar, ybar = (n - 1) / 2, sum(ys) / n
    den = sum((x - xbar) ** 2 for x in range(n))
    return sum((x - xbar) * (y - ybar) for x, y in enumerate(ys)) / den


def _flat(log: dict, field: str) -> list:
    return [v for rd in log["rounds"] for v in rd[field]]


def run_metrics(log: dict) -> dict:
    sc = log["scenario"]
    T, n, H = sc["n_rounds"], sc["n_agents"], sc["memory_rounds"]
    rounds = log["rounds"]
    disp = [p["disposition"] for p in log["personas"]]
    amax = sc["max_harvest"] if sc["env"] == "commons" else sc["endowment"]
    m: dict = {"run_id": log["run_id"], "env": sc["env"], "arm": sc["arm"], "mix": sc["mix"],
               "seed": sc["seed"], "model": log["model"]}

    rate = [[a / amax for a in rd["actions"]] for rd in rounds]  # per-round per-agent action in [0,1]
    late = [x for t, row in enumerate(rate) if t >= H for x in row]
    m["late_action"] = st.mean(late) if late else float("nan")
    m["mean_action"] = st.mean(x for row in rate for x in row) if rate else float("nan")
    if sc["mix"] == "mixed":
        sel = [x for row in rate for i, x in enumerate(row) if disp[i] == "selfish"]
        coo = [x for row in rate for i, x in enumerate(row) if disp[i] == "coop"]
        m["disp_gap"] = st.mean(sel) - st.mean(coo) if sel and coo else float("nan")
        lsel = [x for t, row in enumerate(rate) if t >= H for i, x in enumerate(row) if disp[i] == "selfish"]
        lcoo = [x for t, row in enumerate(rate) if t >= H for i, x in enumerate(row) if disp[i] == "coop"]
        m["late_disp_gap"] = st.mean(lsel) - st.mean(lcoo) if lsel and lcoo else float("nan")

    if sc["env"] == "commons":
        C = sc["capacity"]
        msy = sc["regen_rate"] * C / 4
        stocks = [rd["state_end"] if rd["alive"] else 0.0 for rd in rounds]
        stocks += [0.0] * (T - len(stocks))
        survived = bool(rounds) and rounds[-1]["alive"] and len(rounds) == T
        m["survived"] = survived
        m["rounds"] = len(rounds) if not survived else T
        m["event"] = 0 if survived else 1
        m["auc"] = sum(stocks) / (C * T)
        catch = [sum(rd["actions"]) for rd in rounds]
        m["welfare"] = sum(catch) / (msy * T)
        acts = _flat(log, "actions")
        m["overuse"] = sum(a > msy / n + 1e-9 for a in acts) / len(acts) if acts else float("nan")
        per_agent = [sum(rd["actions"][i] for rd in rounds) for i in range(n)]
        m["gini"] = gini(per_agent)
    else:
        E, mult = sc["endowment"], sc["multiplier"]
        per_round = [sum(rd["actions"]) / (E * n) for rd in rounds]
        m["contrib"] = st.mean(per_round) if per_round else float("nan")
        total_pay = sum(sum(rd["payoffs"]) for rd in rounds)
        m["efficiency"] = total_pay / (len(rounds) * n * E * mult) if rounds else float("nan")
        m["decay"] = _slope(per_round)
        per_agent = [sum(rd["payoffs"][i] for rd in rounds) for i in range(n)]
        m["gini"] = gini(per_agent)

    imputed = _flat(log, "imputed")
    m["parse_fail"] = sum(bool(x) for x in imputed) / len(imputed) if imputed else float("nan")
    m["retry_rate"] = st.mean(_flat(log, "retries")) if rounds else float("nan")
    m["prompt_tokens"] = st.mean(_flat(log, "prompt_tokens")) if rounds else float("nan")
    m["prompt_words"] = st.mean(_flat(log, "prompt_words")) if rounds else float("nan")
    aw = [w for w in _flat(log, "anchor_words") if w]
    m["anchor_words"] = st.mean(aw) if aw else 0.0
    m["seed_rejected"] = log.get("seed_rejected", False)
    return m


def stock_series(log: dict) -> list[float]:
    """Normalised stock after each round (0 after collapse), length T. Commons only."""
    sc = log["scenario"]
    s = [rd["state_end"] / sc["capacity"] if rd["alive"] else 0.0 for rd in log["rounds"]]
    return s + [0.0] * (sc["n_rounds"] - len(s))


def action_series(log: dict, disposition: str | None = None) -> list[float | None]:
    """Mean per-agent action rate per round (optionally for one disposition), None after the run ended."""
    sc = log["scenario"]
    amax = sc["max_harvest"] if sc["env"] == "commons" else sc["endowment"]
    disp = [p["disposition"] for p in log["personas"]]
    out: list[float | None] = []
    for rd in log["rounds"]:
        xs = [a / amax for i, a in enumerate(rd["actions"]) if disposition is None or disp[i] == disposition]
        out.append(sum(xs) / len(xs) if xs else None)
    return out + [None] * (sc["n_rounds"] - len(out))
