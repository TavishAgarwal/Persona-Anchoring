"""Invariants of the v2 design. Run: .venv/bin/python -m pytest tests -q"""
from __future__ import annotations

import socket

import pytest

from persona_sim.v2.anchoring import AgentMemory, ArmPolicy, words
from persona_sim.v2.config import ARMS, Scenario
from persona_sim.v2.llm import MockLLM, Reply
from persona_sim.v2.metrics import run_metrics
from persona_sim.v2.parsing import parse_decision
from persona_sim.v2.personas import BEHAVIOR, IDENTITIES, VALUES, build_population, partner_map
from persona_sim.v2.runner import run_community


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize("text,val,method", [
    ('{"statement": "ok", "harvest": 2.5}', 2.5, "json"),
    ('Sure! Here it is:\n{"statement": "be careful {really}", "harvest": 1}', 1.0, "embedded"),
    ('```json\n{"statement": "x", "harvest": 3}\n```', 3.0, "fenced"),
    ('I think we should hold back.\n\n{"harvest_tons": "2 tons", "statement": "y"}', 2.0, "embedded"),
    ('statement: fine, "harvest": 1.5', 1.5, "regex"),
])
def test_parse_variants(text, val, method):
    p = parse_decision(text, "harvest")
    assert p.ok and p.action == val and p.method == method


def test_parse_failure_is_reported_not_imputed():
    p = parse_decision("I would rather not say.", "harvest")
    assert not p.ok and p.action is None and p.method == "fail"


# ---------------------------------------------------------------- personas
@pytest.mark.parametrize("mix", ["coop", "mixed", "selfish"])
def test_population_seeded_and_partners_valid(mix):
    a, b = build_population(mix, 10, 3), build_population(mix, 10, 3)
    assert a == b
    assert len({p.identity_idx for p in a}) == 10  # individuated
    if mix == "mixed":
        assert sum(p.disposition == "coop" for p in a) == 5
    partner = partner_map(a, 3)
    for i, j in enumerate(partner):
        assert i != j and a[i].disposition == a[j].disposition


# ---------------------------------------------------------------- 2x2 anchor content
def _views(arm, mix="mixed", r=3):
    sc = Scenario(env="commons", arm=arm, mix=mix, seed=1)
    pop = build_population(mix, sc.n_agents, sc.seed)
    partner = partner_map(pop, sc.seed)
    pol = ArmPolicy(sc, pop, partner, "harvest")
    mems = [AgentMemory(briefing=pol.briefing(i)) for i in range(sc.n_agents)]
    return pop, partner, [pol.view(i, r, mems, ["Round 1: x."]) for i in range(sc.n_agents)]


@pytest.mark.parametrize("arm,own_id,own_disp", [
    ("light", True, True), ("scramble_id", False, True),
    ("flip_disp", True, False), ("scramble_cross", False, False),
])
def test_two_by_two_cells(arm, own_id, own_disp):
    pop, partner, views = _views(arm)
    for i, v in enumerate(views):
        me, other = pop[i], pop[partner[i]]
        want_id = me.identity if own_id else other.identity
        want_disp = me.disposition if own_disp else ("selfish" if me.disposition == "coop" else "coop")
        assert want_id in v.anchor
        assert VALUES[want_disp] in v.anchor and BEHAVIOR[want_disp] in v.anchor
        wrong = "selfish" if want_disp == "coop" else "coop"
        assert VALUES[wrong] not in v.anchor


def test_structure_only_is_word_matched_and_persona_free():
    _, _, light = _views("light")
    _, _, struct = _views("structure_only")
    for lv, sv in zip(light, struct):
        assert words(sv.anchor) == words(lv.anchor)
        assert not any(ident in sv.anchor for ident in IDENTITIES)
        assert not any(v in sv.anchor for v in VALUES.values())


def test_no_anchor_off_schedule():
    for arm in ("light", "scramble_cross", "structure_only"):
        _, _, views = _views(arm, r=4)
        assert all(v.anchor == "" for v in views)


# ---------------------------------------------------------------- runs
def test_mock_run_deterministic_and_offline(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used in mock mode")
    monkeypatch.setattr(socket, "socket", boom)
    sc = Scenario(env="commons", arm="light", mix="mixed", seed=2, n_rounds=8)
    a = run_community(sc, MockLLM(seed=2))
    b = run_community(sc, MockLLM(seed=2))
    strip = lambda d: [{k: v for k, v in r.items()} for r in d["rounds"]]  # noqa: E731
    assert strip(a) == strip(b)


def test_arms_are_paired_on_orders_and_noise():
    """Same seed -> same speaking orders and regrowth shocks in every arm (paired design)."""
    logs = [run_community(Scenario(env="commons", arm=arm, mix="coop", seed=4, n_rounds=3), MockLLM(seed=4))
            for arm in ARMS]
    ref = [(r["order"], r["noise_mult"]) for r in logs[0]["rounds"]]
    for lg in logs[1:]:
        n = len(lg["rounds"])
        assert [(r["order"], r["noise_mult"]) for r in lg["rounds"]] == ref[:n]


def _prompts_seen(arm, rounds=8):
    seen = []

    class Spy(MockLLM):
        def chat(self, messages, seed=None):
            seen.append("\n".join(m.content for m in messages))
            return super().chat(messages, seed)

    run_community(Scenario(env="commons", arm=arm, mix="coop", seed=0, n_rounds=rounds,
                           regen_noise_sd=0.0, max_harvest=0.5), Spy(seed=0))
    return seen


def test_persona_visibility_by_arm():
    n = 10
    marker = VALUES["coop"]
    for arm, expect in [("no_persona", lambda r: False), ("unanchored", lambda r: r < 4),
                        ("pinned", lambda r: True)]:
        seen = _prompts_seen(arm)
        by_round = [seen[r * n:(r + 1) * n] for r in range(len(seen) // n)]
        for r, prompts in enumerate(by_round):
            assert all((marker in p) == expect(r) for p in prompts), (arm, r)


def test_unparseable_replies_are_flagged_and_carried_forward():
    class Flaky(MockLLM):
        def chat(self, messages, seed=None):
            return Reply(text="no idea") if "You are Player 3." in messages[1].content else super().chat(messages, seed)

    log = run_community(Scenario(env="pgg", arm="light", mix="coop", seed=0, n_rounds=3), Flaky(seed=0))
    m = run_metrics(log)
    assert m["parse_fail"] == pytest.approx(0.1)
    for rd in log["rounds"]:
        assert rd["imputed"][2] is True and rd["retries"][2] == 1 and rd["raw"][2] == "no idea"


def test_run_id_stable_at_default_memory_and_distinct_otherwise():
    base = dict(env="commons", arm="light", mix="coop", seed=0)
    assert Scenario(**base).run_id == "commons_coop_light_s0"  # E1 file names must not change
    assert Scenario(**base, memory_rounds=1).run_id == "commons_coop_light_H1_s0"


def test_rich_personas_extend_identity_only():
    from persona_sim.v2.personas import RICH_DETAILS
    basic, rich = build_population("mixed", 10, 1), build_population("mixed", 10, 1, rich=True)
    for b, r in zip(basic, rich):
        assert (b.identity_idx, b.disposition) == (r.identity_idx, r.disposition)
        assert r.identity == f"{b.identity} {RICH_DETAILS[b.identity_idx]}"
        assert VALUES[b.disposition] in r.card()
    assert Scenario(env="commons", arm="light", mix="coop", seed=0, persona_style="rich").run_id \
        == "commons_coop_light_rich_s0"
