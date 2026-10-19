#!/usr/bin/env python3
"""Pre-flight check of candidate models before committing a sweep.

For each model in a config's `models` list: runs one short community (light arm, mixed mix,
4 rounds = 40 calls, uncached) and reports parse-success rate, retries, mean latency,
system-role support, and whether a repeated call with the same seed returns the same text.

  .venv/bin/python scripts/v2_smoke.py configs/v2/e1_commons.yaml            # all models
  .venv/bin/python scripts/v2_smoke.py configs/v2/e1_commons.yaml --only 0 2
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from persona_sim.v2.config import SamplingSpec, Scenario  # noqa: E402
from persona_sim.v2.llm import ChatClient, Msg  # noqa: E402
from persona_sim.v2.metrics import run_metrics  # noqa: E402
from persona_sim.v2.runner import run_community  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def check(spec: SamplingSpec, rounds: int) -> dict:
    res: dict = {"model": spec.model, "provider": spec.provider}
    client = ChatClient(spec.provider, spec.model, temperature=spec.temperature, max_tokens=spec.max_tokens,
                        system_as_user=spec.system_as_user, max_retries=3, extra_body=spec.extra_body)
    probe = [Msg("system", "You answer with JSON only."),
             Msg("user", 'Pick a number from 0 to 4. Reply with only {"statement": "<one sentence>", "harvest": <number>}')]
    try:
        a, b = client.chat(probe, seed=123), client.chat(probe, seed=123)
        res["system_role_ok"] = True
        res["same_seed_same_text"] = a.text == b.text
        res["seed_rejected"] = client.seed_rejected
    except RuntimeError as e:
        res["system_role_ok"] = False
        res["error"] = str(e)[:300]
        return res
    t0 = time.time()
    sc = Scenario(env="commons", arm="light", mix="mixed", seed=0, n_rounds=rounds, sampling=spec)
    log = run_community(sc, client)
    m = run_metrics(log)
    parses = [p for rd in log["rounds"] for p in rd["parse"]]
    res.update({
        "calls": len(parses), "wall_s": round(time.time() - t0, 1),
        "parse_ok": round(1 - m["parse_fail"], 3), "retry_rate": round(m["retry_rate"], 3),
        "parse_methods": {k: parses.count(k) for k in sorted(set(parses))},
        "prompt_tokens_mean": round(m["prompt_tokens"]), "mean_action_rate": round(m["mean_action"], 3),
        "disp_gap": round(m.get("disp_gap", float("nan")), 3),
        "finish_reasons": sorted({f for rd in log["rounds"] for f in rd["finish"]}),
        "sample_statements": [s for s in log["rounds"][0]["statements"] if s][:3],
        "failed_raw": [x for rd in log["rounds"] for x in rd["raw"] if x][:3],
    })
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--only", type=int, nargs="*", help="model indices to test")
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out = []
    for i, m in enumerate(cfg["models"]):
        if args.only is not None and i not in args.only:
            continue
        spec = SamplingSpec(**m)
        print(f"--- [{i}] {spec.provider}/{spec.model}", flush=True)
        try:
            r = check(spec, args.rounds)
        except Exception as e:  # noqa: BLE001 — report and continue with the next model
            r = {"model": spec.model, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        print(json.dumps(r, indent=2), flush=True)
        out.append(r)
    dest = ROOT / "outputs" / "v2" / f"smoke_{int(time.time())}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(f"saved -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
