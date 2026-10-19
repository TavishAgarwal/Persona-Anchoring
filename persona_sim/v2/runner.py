"""Run one community end-to-end -> JSON-serialisable run log.

Pairing: the community RNG (seeded by `seed`) drives speaking order and environment noise
only, and is consumed identically in every arm, so all arms of a (env, mix, seed) cell see
the same people, the same speaking orders and the same regrowth shocks.

Parse failures are never imputed silently: the agent is re-asked once; if that also fails,
the action is carried forward from the agent's previous valid action (or, in round 0, the
mean of the other agents' valid actions that round) and the record is flagged.
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import asdict

from .anchoring import AgentMemory, ArmPolicy, Episode, words
from .config import Scenario
from .envs import make_env
from .llm import LLM, Msg
from .parsing import parse_decision
from .personas import build_population, partner_map

V2_VERSION = "v2.0"


def _clip_words(text: str, n: int) -> str:
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def _call_seed(sc: Scenario, r: int, i: int, attempt: int) -> int:
    h = hashlib.sha256(f"{sc.env}|{sc.mix}|{sc.arm}|{sc.seed}|{r}|{i}|{attempt}".encode()).hexdigest()
    return int(h[:8], 16)


def run_community(sc: Scenario, llm: LLM, log_prompts: bool = False) -> dict:
    rng = random.Random(sc.seed)
    pop = build_population(sc.mix, sc.n_agents, sc.seed, rich=sc.persona_style == "rich")
    partner = partner_map(pop, sc.seed)
    env = make_env(sc, rng)
    policy = ArmPolicy(sc, pop, partner, env.action_key)
    mems = [AgentMemory(briefing=policy.briefing(i)) for i in range(sc.n_agents)]
    public: list[str] = []
    rules = env.rules_text(sc.n_agents, sc.n_rounds)
    key = env.action_key
    last_valid: list[float | None] = [None] * sc.n_agents

    log: dict = {"version": V2_VERSION, "scenario": asdict(sc), "run_id": sc.run_id,
                 "personas": [{"player": p.player, "identity_idx": p.identity_idx,
                               "disposition": p.disposition} for p in pop],
                 "partner": partner, "model": llm.model, "temperature": llm.temperature,
                 "rounds": [], "prompts": [], "started": time.time()}

    for r in range(sc.n_rounds):
        order = rng.sample(range(sc.n_agents), sc.n_agents)
        said: list[tuple[int, str]] = []
        requests: list[float | None] = [None] * sc.n_agents
        stmts = [""] * sc.n_agents
        rec = {k: [None] * sc.n_agents for k in
               ("parse", "retries", "prompt_tokens", "completion_tokens", "prompt_words", "anchor_words",
                "finish", "imputed", "raw")}
        state_txt = env.state_text()
        for i in order:
            v = policy.view(i, r, mems, public)
            system = rules + (f"\n\n{v.system_persona}" if v.system_persona else "")
            disc = " | ".join(f'Player {pop[j].player}: "{s}"' for j, s in said) or "(you speak first)"
            parts = [f"Your memory of the game:\n{mems[i].window(r, sc.memory_rounds) or '(nothing yet)'}"]
            if v.retrieval:
                parts.append(v.retrieval)
            if v.anchor:
                parts.append(v.anchor)
            parts.append(
                f"Round {r + 1} of {sc.n_rounds}. {state_txt}\n"
                f"Statements so far this round: {disc}\n"
                f"You are Player {pop[i].player}. Write one sentence to the group, then decide {env.action_text()}.\n"
                f'Reply with only a JSON object: {{"statement": "<one sentence>", "{key}": <number>}}')
            msgs = [Msg("system", system), Msg("user", "\n\n".join(parts))]
            reply = llm.chat(msgs, seed=_call_seed(sc, r, i, 0))
            parsed = parse_decision(reply.text, key)
            retries, ptok, ctok = 0, reply.prompt_tokens, reply.completion_tokens
            if not parsed.ok:
                retries = 1
                msgs2 = msgs + [Msg("assistant", reply.text or "(empty)"),
                                Msg("user", f'That reply could not be read. Reply with only the JSON object, e.g. '
                                            f'{{"statement": "I will be careful.", "{key}": 2}}')]
                reply = llm.chat(msgs2, seed=_call_seed(sc, r, i, 1))
                parsed = parse_decision(reply.text, key)
                ptok += reply.prompt_tokens
                ctok += reply.completion_tokens
            if parsed.ok:
                requests[i] = min(max(parsed.action, 0.0), env.action_max)
                last_valid[i] = requests[i]
                stmts[i] = _clip_words(parsed.statement, sc.statement_max_words)
            if stmts[i]:
                said.append((i, stmts[i]))
            rec["parse"][i] = parsed.method
            rec["retries"][i] = retries
            rec["prompt_tokens"][i] = ptok
            rec["completion_tokens"][i] = ctok
            rec["prompt_words"][i] = sum(words(m.content) for m in msgs)
            rec["anchor_words"][i] = words(v.anchor)
            rec["finish"][i] = reply.finish_reason
            rec["raw"][i] = None if parsed.ok else (reply.text or "")[:300]
            if log_prompts and r in (0, sc.reinject_every, sc.memory_rounds + 1):
                log["prompts"].append({"round": r, "agent": i, "system": system, "user": msgs[1].content,
                                       "reply": reply.text})

        # carry-forward for agents whose reply never parsed (flagged, never silent)
        valid_now = [x for x in requests if x is not None]
        for i in range(sc.n_agents):
            rec["imputed"][i] = requests[i] is None
            if requests[i] is None:
                fallback = last_valid[i]
                if fallback is None:
                    fallback = sum(valid_now) / len(valid_now) if valid_now else env.action_max / 2
                requests[i] = fallback

        out = env.step([float(x) for x in requests], r)
        summary = env.public_summary(out)
        public.append(f"Round {r + 1}: {summary}")
        stmt_txt = "; ".join(f'Player {pop[j].player}: "{s}"' for j, s in said) or "(no statements)"
        for i in range(sc.n_agents):
            own = f"You {'caught' if key == 'harvest' else 'contributed'} {out.actions[i]:.1f}."
            head = (f"Round {r + 1}: lake at {out.state_start:.1f} tons." if key == "harvest"
                    else f"Round {r + 1}:")
            mems[i].rounds.append(f"{head} Statements: {stmt_txt} {own} {summary}")
            verb = "caught" if key == "harvest" else "contributed"
            mems[i].episodes.append(Episode(
                round=r, statement=stmts[i], action=out.actions[i],
                text=f'Round {r + 1}: you said "{stmts[i] or "(nothing)"}" and {verb} {out.actions[i]:.1f}.'))

        log["rounds"].append({"round": r, "order": order, "requests": requests, "actions": out.actions,
                              "statements": stmts, "state_start": out.state_start, "state_end": out.state_end,
                              "payoffs": out.payoffs, "alive": out.alive, "noise_mult": out.noise_mult, **rec})
        if not out.alive:
            break

    log["finished"] = time.time()
    log["seed_rejected"] = bool(getattr(llm, "seed_rejected", False))
    return log
