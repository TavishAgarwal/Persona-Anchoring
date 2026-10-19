#!/usr/bin/env python3
"""Generate the paper's appendix material directly from the code (so text and code cannot drift).

  .venv/bin/python scripts/v2_paper_assets.py   -> papers/generated/{personas,prompts}.tex
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from persona_sim.v2.config import Scenario  # noqa: E402
from persona_sim.v2.envs import Commons, PublicGoods  # noqa: E402
from persona_sim.v2.personas import BEHAVIOR, IDENTITIES, INSTRUCTION, VALUES  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "papers" / "generated"


def tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    p = [r"\paragraph{Identity facets (20; each community samples 10, seeded).}", r"\begin{enumerate}\small"]
    p += [rf"\item {tex(x)}" for x in IDENTITIES]
    p += [r"\end{enumerate}", r"\paragraph{Disposition sections.}", r"\begin{description}\small"]
    for d in ("coop", "selfish"):
        p.append(rf"\item[{d} / values] {tex(VALUES[d])}")
        p.append(rf"\item[{d} / behaviour] {tex(BEHAVIOR[d])}")
    p.append(rf"\item[instruction] {tex(INSTRUCTION)}")
    p.append(r"\end{description}")
    p.append(r"A card is the concatenation identity $\Vert$ values $\Vert$ behaviour $\Vert$ instruction.")
    (OUT / "personas.tex").write_text("\n".join(p))

    sc = Scenario(env="commons", arm="light", mix="mixed", seed=0)
    com = Commons(sc.capacity, sc.regen_rate, sc.max_harvest, sc.collapse_threshold, 0.0, None)
    pgg = PublicGoods(sc.endowment, sc.multiplier)
    q = [r"\paragraph{Rules (system prompt, identical in every arm).}",
         r"\begin{quote}\small\textbf{Commons.} " + tex(com.rules_text(10, 24)).replace("\n", r"\\ ")
         + r"\end{quote}",
         r"\begin{quote}\small\textbf{Public goods.} " + tex(pgg.rules_text(10, 24)).replace("\n", r"\\ ")
         + r"\end{quote}",
         r"\paragraph{Decision turn (user message).}",
         r"\begin{quote}\small " + tex(
             "Your memory of the game: <briefing while round < H> <last H round records>\n"
             "<retrieved episodes: strong only> <anchor block: on anchor rounds only>\n"
             "Round t of 24. Fish in the lake now: S tons. Statements so far this round: <...>\n"
             "You are Player p. Write one sentence to the group, then decide how many tons to catch this "
             f"round (a number from 0 to {sc.max_harvest:g}). Reply with only a JSON object: "
             '{"statement": "<one sentence>", "harvest": <number>}').replace("\n", r"\\ ") + r"\end{quote}",
         r"\paragraph{Anchor blocks.} Persona arms: ``Reminder of who you are: \emph{card}'' followed by "
         r"``Your recent actions:'' and the last three own (or partner's) actions. Structure-only: "
         r"``Reminder of the game so far:'' and the public per-round totals, trimmed or padded with the "
         r"neutral sentence ``System note: this simulation uses a standardized log format for record "
         r"keeping.'' to exactly the light block's word count for the same agent and round."]
    (OUT / "prompts.tex").write_text("\n".join(q))
    print(f"wrote {OUT / 'personas.tex'} and {OUT / 'prompts.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
