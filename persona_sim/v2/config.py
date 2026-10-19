"""Scenario + sampling configuration for v2.

One Scenario = one community run. Every field that differs between arms is the arm name;
everything else is shared, so arms within a (model, env, mix, seed) cell are paired: same
identities, same speaking orders, same environment noise draws.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Main design (E1/E2). Ordered from least to most persona maintenance, then the 2x2 arms.
ARMS = (
    "no_persona",      # no card ever: the model's own prior ("assistant prior") reference
    "unanchored",      # card in the round-0 briefing only; leaves the memory window after H rounds
    "structure_only",  # unanchored + persona-free public recap on light's schedule, word-matched
    "light",           # 2x2 cell (own identity, own disposition): own card + own summary every k
    "scramble_id",     # 2x2 cell (other identity, own disposition)
    "flip_disp",       # 2x2 cell (own identity, flipped disposition)
    "scramble_cross",  # 2x2 cell (other identity, flipped disposition)
    "pinned",          # own card in the system prompt every round (common practice)
    "strong",          # pinned + top-k retrieved own episodes (lite two-store memory)
)
# E3: re-inject one card section at a time on light's schedule.
SECTION_ARMS = ("sec_identity", "sec_values", "sec_behavior", "sec_instruction")
ALL_ARMS = ARMS + SECTION_ARMS

MIXES = ("coop", "mixed", "selfish")
ENVS = ("commons", "pgg")


@dataclass(frozen=True)
class SamplingSpec:
    provider: str = "mock"        # mock | nvidia | groq | openrouter | cerebras | gemini | ollama
    model: str = "mock-llm"
    temperature: float = 0.7
    max_tokens: int = 160
    top_p: float = 1.0
    pass_seed: bool = True        # send a per-call seed derived from (run seed, round, agent, attempt)
    system_as_user: bool = False  # merge system prompt into the user turn (models w/o system role)
    extra_body: dict | None = None  # provider-specific options, e.g. {"chat_template_kwargs": {"enable_thinking": false}}


@dataclass(frozen=True)
class Scenario:
    env: str
    arm: str
    mix: str
    seed: int
    n_agents: int = 10
    n_rounds: int = 24
    memory_rounds: int = 4          # H: sliding memory window (rounds); round-0 briefing leaves after H
    reinject_every: int = 3         # k: anchor schedule for light/2x2/structure_only/section arms
    top_k_memory: int = 3           # strong: retrieved episodes
    statement_max_words: int = 30   # statements are clipped to this many words in memory
    persona_style: str = "basic"    # basic | rich (E5: identity facet + RICH_DETAILS)
    # commons (logistic fishery, absolute units)
    capacity: float = 100.0
    regen_rate: float = 1.0         # R + r*R*(1-R/C); MSY = r*C/4 = 25 units/round
    max_harvest: float = 4.0        # per-agent cap per round (1.6x the per-capita MSY share of 2.5)
    collapse_threshold: float = 5.0
    regen_noise_sd: float = 0.05    # growth *= max(0, 1+N(0, sd)); same draws across arms (paired)
    # public goods game
    endowment: float = 10.0
    multiplier: float = 2.0         # MPCR = multiplier / n_agents = 0.2 with n=10
    sampling: SamplingSpec = field(default_factory=SamplingSpec)

    def __post_init__(self) -> None:
        if self.env not in ENVS:
            raise ValueError(f"bad env {self.env}")
        if self.arm not in ALL_ARMS:
            raise ValueError(f"bad arm {self.arm}")
        if self.mix not in MIXES:
            raise ValueError(f"bad mix {self.mix}")
        if self.persona_style not in ("basic", "rich"):
            raise ValueError(f"bad persona_style {self.persona_style}")
        if self.mix == "mixed" and self.n_agents % 2:
            raise ValueError("mixed mix needs an even n_agents (balanced dispositions)")

    @property
    def run_id(self) -> str:
        # H suffix only off the default, so E1 file names (H=4) stay stable for resumption
        h = "" if self.memory_rounds == 4 else f"_H{self.memory_rounds}"
        r = "" if self.persona_style == "basic" else f"_{self.persona_style}"
        return f"{self.env}_{self.mix}_{self.arm}{h}{r}_s{self.seed}"
