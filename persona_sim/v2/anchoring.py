"""Arms = what persona content an agent sees, and when. Memory is shared by all arms.

Every agent (every arm) has the same sliding memory: the round-0 briefing plus the last H
rounds. In all persona arms the briefing carries the agent's own card, so it scrolls out of
context at round H; `no_persona` gets the briefing without a card. Arms differ only in:

  system persona  pinned, strong: own card appended to the system prompt every round
  anchor block    on rounds r>0 with r % k == 0 (light, 2x2, structure_only, sec_*)
  retrieval       strong: top-k own episodes from the full (un-windowed) history

The 2x2 on anchor content (identity x disposition), holding format and schedule fixed:
                    own disposition   flipped disposition
  own identity      light             flip_disp
  other identity    scramble_id       scramble_cross
"Other" is a fixed partner of the same disposition (personas.partner_map), whose card
identity AND action history are injected, as in the v1 scrambled arm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Scenario
from .personas import SECTIONS, AgentPersona, flip, render_card

FILLER = "System note: this simulation uses a standardized log format for record keeping."
_ANCHOR_ARMS = {"light", "scramble_id", "flip_disp", "scramble_cross", "structure_only",
                "sec_identity", "sec_values", "sec_behavior", "sec_instruction"}


def words(text: str) -> int:
    return len(text.split())


def match_words(text: str, target: int) -> str:
    """Trim (oldest lines first) or pad with neutral filler so `text` has exactly `target` words."""
    lines = text.split("\n")
    while words("\n".join(lines)) > target and len(lines) > 2:
        del lines[1]  # line 0 is the header; drop the oldest entry
    out = "\n".join(lines)
    n = words(out)
    if n > target:
        return " ".join(out.split()[:target])
    if n < target:
        fill = FILLER.split()
        need = target - n
        out += "\n" + " ".join((fill * (need // len(fill) + 1))[:need])
    return out


@dataclass
class Episode:
    round: int          # 0-based
    statement: str
    action: float
    text: str           # first-person line used in summaries/retrieval


@dataclass
class AgentMemory:
    briefing: str
    rounds: list[str] = field(default_factory=list)       # public+own record per round (index = round)
    episodes: list[Episode] = field(default_factory=list)  # own actions, full history

    def window(self, r: int, h: int) -> str:
        parts = [self.briefing] if r < h else []
        parts += self.rounds[max(0, r - h):r]
        return "\n".join(parts)


@dataclass
class ArmView:
    system_persona: str = ""   # appended to the system prompt
    anchor: str = ""           # injected block before the task
    retrieval: str = ""        # strong only


class ArmPolicy:
    def __init__(self, sc: Scenario, pop: list[AgentPersona], partner: list[int], action_unit: str) -> None:
        self.sc, self.pop, self.partner, self.unit = sc, pop, partner, action_unit

    # ----- content builders
    def briefing(self, i: int) -> str:
        p = self.pop[i]
        head = f"Briefing (start of the game): you are Player {p.player}."
        return head if self.sc.arm == "no_persona" else f"{head} {p.card()}"

    def _summary(self, mem: AgentMemory) -> str:
        recent = mem.episodes[-3:]
        if not recent:
            return "Your recent actions: none yet."
        return "Your recent actions:\n" + "\n".join(f"- {e.text}" for e in recent)

    def _light_block(self, i: int, mems: list[AgentMemory]) -> str:
        return f"Reminder of who you are: {self.pop[i].card()}\n{self._summary(mems[i])}"

    def _recap(self, public: list[str]) -> str:
        if not public:
            return "Reminder of the game so far: no rounds completed yet."
        return "Reminder of the game so far:\n" + "\n".join(f"- {line}" for line in public)

    def is_anchor_round(self, r: int) -> bool:
        return r > 0 and r % self.sc.reinject_every == 0

    def view(self, i: int, r: int, mems: list[AgentMemory], public: list[str]) -> ArmView:
        arm, p = self.sc.arm, self.pop[i]
        v = ArmView()
        if arm in ("pinned", "strong"):
            v.system_persona = f"Your persona (you are Player {p.player}): {p.card()}"
        if arm == "strong":
            v.retrieval = self._retrieve(i, mems[i])
        if arm not in _ANCHOR_ARMS or not self.is_anchor_round(r):
            return v
        j = self.partner[i]
        if arm == "light":
            v.anchor = self._light_block(i, mems)
        elif arm == "scramble_id":
            card = render_card(self.pop[j].identity, p.disposition)
            v.anchor = f"Reminder of who you are: {card}\n{self._summary(mems[j])}"
        elif arm == "flip_disp":
            card = render_card(p.identity, flip(p.disposition))
            v.anchor = f"Reminder of who you are: {card}\n{self._summary(mems[i])}"
        elif arm == "scramble_cross":
            card = render_card(self.pop[j].identity, flip(p.disposition))
            v.anchor = f"Reminder of who you are: {card}\n{self._summary(mems[j])}"
        elif arm == "structure_only":
            v.anchor = match_words(self._recap(public), words(self._light_block(i, mems)))
        else:  # sec_<section>: one card section + own summary
            section = arm.split("_", 1)[1]
            assert section in SECTIONS
            v.anchor = f"Reminder of who you are: {p.card((section,))}\n{self._summary(mems[i])}"
        return v

    def _retrieve(self, i: int, mem: AgentMemory) -> str:
        if not mem.episodes:
            return ""
        cue = set(self.pop[i].card(("values", "behavior")).lower().split())
        scored = sorted(mem.episodes, key=lambda e: (len(cue & set(e.text.lower().split())), e.round),
                        reverse=True)[: self.sc.top_k_memory]
        return "Relevant past episodes from your own history:\n" + "\n".join(
            f"- {e.text}" for e in sorted(scored, key=lambda e: e.round))
