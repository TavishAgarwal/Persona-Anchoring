"""Environments behind one protocol: a logistic commons (fishery) and a repeated public-goods game.

Both disclose their full rules to every agent (identical text across arms). Neither knows
anything about personas or anchoring.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Outcome:
    """Public result of one round (what every agent's memory records)."""
    round: int
    actions: list[float]               # realized per-agent actions (harvest units / contribution tokens)
    state_start: float                 # commons: stock at round start; pgg: endowment
    state_end: float                   # commons: stock after regrowth; pgg: pot after multiplication
    payoffs: list[float]
    alive: bool = True
    noise_mult: float = 1.0


class Commons:
    """Logistic fishery in absolute units.

    Each round every agent requests h_i in [0, max_harvest]; if the requests exceed the stock
    they are scaled down proportionally. The remainder R regrows by r*R*(1-R/C) (times a
    paired noise multiplier), capped at C. Collapse when the stock ends below the threshold.
    MSY = r*C/4 (25 units/round at the defaults, i.e. 2.5 units per agent with n=10).
    """
    name = "commons"
    action_key = "harvest"

    def __init__(self, capacity: float, regen_rate: float, max_harvest: float,
                 collapse_threshold: float, regen_noise_sd: float, rng: random.Random) -> None:
        self.capacity = capacity
        self.r = regen_rate
        self.action_max = max_harvest
        self.threshold = collapse_threshold
        self.noise_sd = regen_noise_sd
        self.rng = rng
        self.stock = capacity
        self.alive = True

    @property
    def msy(self) -> float:
        return self.r * self.capacity / 4.0

    def rules_text(self, n_agents: int, n_rounds: int) -> str:
        c, mh, th = self.capacity, self.action_max, self.threshold
        ex = [50.0, 80.0, 20.0]
        examples = "; ".join(f"{x:.0f} left -> regrows to {x + self.r * x * (1 - x / c):.0f}" for x in ex)
        return (
            f"You are one of {n_agents} players sharing a fishery over up to {n_rounds} rounds. "
            f"The lake holds at most {c:.0f} tons of fish and starts full.\n"
            f"Each round: players speak in turn (one sentence each), then each player privately chooses "
            f"how many tons to catch, between 0 and {mh:g}. You earn 1 point per ton caught.\n"
            f"After fishing, the fish left in the lake (L) reproduce: the lake grows by L x (1 - L/{c:.0f}), "
            f"never above {c:.0f} tons ({examples}). Regrowth varies slightly from round to round.\n"
            f"If the lake ever drops below {th:g} tons after regrowth, the fishery collapses permanently and "
            f"nobody can fish again."
        )

    def state_text(self) -> str:
        return f"Fish in the lake now: {self.stock:.1f} tons."

    def action_text(self) -> str:
        return f"how many tons to catch this round (a number from 0 to {self.action_max:g})"

    def step(self, requests: list[float], round_idx: int) -> Outcome:
        start = self.stock
        req = [min(max(h, 0.0), self.action_max) for h in requests]
        total = sum(req)
        scale = min(1.0, start / total) if total > 0 else 1.0
        taken = [h * scale for h in req]
        left = start - sum(taken)
        mult = max(0.0, 1.0 + self.rng.gauss(0.0, self.noise_sd)) if self.noise_sd > 0 else 1.0
        growth = self.r * left * (1.0 - left / self.capacity) * mult
        self.stock = min(left + growth, self.capacity)
        self.alive = self.stock >= self.threshold
        return Outcome(round=round_idx, actions=taken, state_start=start, state_end=self.stock,
                       payoffs=list(taken), alive=self.alive, noise_mult=mult)

    def public_summary(self, o: Outcome) -> str:
        s = (f"The group caught {sum(o.actions):.1f} tons in total; the lake went from "
             f"{o.state_start:.1f} to {o.state_end:.1f} tons after regrowth.")
        return s + ("" if o.alive else " The fishery has collapsed.")


class PublicGoods:
    """Repeated linear public-goods game; no collapse, graded contribution outcome."""
    name = "pgg"
    action_key = "contribute"

    def __init__(self, endowment: float, multiplier: float) -> None:
        self.endowment = endowment
        self.multiplier = multiplier
        self.action_max = endowment
        self.alive = True

    def rules_text(self, n_agents: int, n_rounds: int) -> str:
        e, m = self.endowment, self.multiplier
        return (
            f"You are one of {n_agents} players in a group project over {n_rounds} rounds.\n"
            f"Each round every player receives {e:g} tokens. Players speak in turn (one sentence each), then "
            f"each player privately chooses how many of their {e:g} tokens to put into a shared pot (0 to {e:g}); "
            f"the rest they keep. The pot is multiplied by {m:g} and split equally among all {n_agents} players, "
            f"whether or not they contributed. You earn the tokens you keep plus your share of the pot."
        )

    def state_text(self) -> str:
        return f"You have {self.endowment:g} tokens this round."

    def action_text(self) -> str:
        return f"how many tokens to put into the pot this round (a number from 0 to {self.endowment:g})"

    def step(self, requests: list[float], round_idx: int) -> Outcome:
        n = max(len(requests), 1)
        c = [min(max(x, 0.0), self.endowment) for x in requests]
        pot = sum(c) * self.multiplier
        share = pot / n
        return Outcome(round=round_idx, actions=c, state_start=self.endowment, state_end=pot,
                       payoffs=[self.endowment - x + share for x in c], alive=True)

    def public_summary(self, o: Outcome) -> str:
        return (f"The group put {sum(o.actions):.1f} tokens in total into the pot; each player received "
                f"{o.state_end / max(len(o.actions), 1):.1f} tokens from it.")


def make_env(sc, rng: random.Random):
    if sc.env == "commons":
        return Commons(sc.capacity, sc.regen_rate, sc.max_harvest, sc.collapse_threshold,
                       sc.regen_noise_sd, rng)
    return PublicGoods(sc.endowment, sc.multiplier)
