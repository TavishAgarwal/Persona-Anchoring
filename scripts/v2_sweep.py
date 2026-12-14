#!/usr/bin/env python3
"""v2 sweep driver: YAML-configured, resumable, parallel, rate-limited.

  .venv/bin/python scripts/v2_sweep.py configs/v2/e1_commons.yaml --model-index 0 --workers 6
  .venv/bin/python scripts/v2_sweep.py configs/v2/e1_commons.yaml --mock          # offline check
  .venv/bin/python scripts/v2_sweep.py configs/v2/e1_commons.yaml --dry-run       # call estimate

Runs are written to outputs/v2/<experiment>/<model-slug>/<run_id>.json. Finished runs are
skipped on restart, and every LLM response is cached (outputs/v2/cache/), so a run that was
interrupted mid-way replays its finished calls for free. Execution order is seed-major, so
stopping early leaves balanced cells.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from persona_sim.v2.config import SamplingSpec, Scenario  # noqa: E402
from persona_sim.v2.llm import make_llm  # noqa: E402
from persona_sim.v2.metrics import run_metrics  # noqa: E402
from persona_sim.v2.runner import run_community  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def slug(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


def build_grid(cfg: dict, sampling: SamplingSpec) -> list[Scenario]:
    """Seed-major grid; optional `vary: {field: [values]}` crosses extra Scenario fields (e.g. memory_rounds)."""
    base = cfg.get("scenario", {})
    vary = cfg.get("vary", {})
    combos = [dict(zip(vary, vals)) for vals in itertools.product(*vary.values())] if vary else [{}]
    grid = []
    for seed in cfg["seeds"]:
        for combo in combos:
            for mix in cfg["mixes"]:
                for arm in cfg["arms"]:
                    grid.append(Scenario(env=cfg["env"], arm=arm, mix=mix, seed=seed, sampling=sampling,
                                         **{**base, **combo}))
    return grid


def lock_or_exit(path: Path):
    """Hold an exclusive lock on `path` while the process lives, or exit if another sweep holds it."""
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"another sweep is already running these runs ({path}); stop it first")
    return f


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model-index", type=int, default=0, help="which entry of `models` to run")
    ap.add_argument("--mock", action="store_true", help="offline MockLLM (pipeline check only)")
    ap.add_argument("--dry-run", action="store_true", help="print the grid size and call estimate, no calls")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rpm", type=float, default=None, help="override provider requests/minute")
    ap.add_argument("--limit", type=int, default=None, help="run at most N communities (smoke)")
    ap.add_argument("--shard", default=None,
                    help="i/n: run only grid positions p with p %% n == i, to split one sweep over processes "
                         "(e.g. one per API key); shards are disjoint and together cover the grid")
    ap.add_argument("--log-prompts-seed", type=int, default=0, help="store full prompts for this seed")
    ap.add_argument("--out-root", default=str(ROOT / "outputs" / "v2"))
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    if args.mock:
        sampling = SamplingSpec()
    else:
        m = cfg["models"][args.model_index]
        sampling = SamplingSpec(**m)
    grid = build_grid(cfg, sampling)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"bad --shard {args.shard}")
        grid = [s for p, s in enumerate(grid) if p % n == i]
    if args.mock:
        grid = [replace(s, sampling=SamplingSpec()) for s in grid]
    out_dir = Path(args.out_root) / cfg["experiment"] / slug(sampling.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in grid if not (out_dir / f"{s.run_id}.json").exists()]
    if args.limit:
        todo = todo[: args.limit]
    max_calls = sum(s.n_agents * s.n_rounds for s in todo)
    shard = f" shard={args.shard}" if args.shard else ""
    print(f"[{cfg['experiment']}]{shard} model={sampling.provider}/{sampling.model} grid={len(grid)} "
          f"done={len(grid) - len(todo)} todo={len(todo)} max_calls={max_calls:,}")
    if args.dry_run:
        rpm = args.rpm or 40
        print(f"  upper-bound wall time at {rpm:g} rpm: {max_calls / rpm / 60:.1f} h "
              f"(collapsed runs end early; expect ~30-40% less)")
        return 0

    if not args.mock:  # two sweeps on the same runs corrupt files and double the load on the server
        n_shards = int(args.shard.split("/")[1]) if args.shard else 1
        name = "all" if n_shards == 1 else args.shard.replace("/", "of")
        _lock = lock_or_exit(out_dir / f".sweep-{name}.lock")  # noqa: F841 (held until exit)

    cache = Path(args.out_root) / "cache" / f"{sampling.provider}__{slug(sampling.model)}.sqlite"
    llm = make_llm(sampling, cache_path=None if args.mock else cache, rpm=args.rpm)
    t0, done, failed = time.time(), 0, 0

    def job(sc: Scenario) -> str:
        client = make_llm(sc.sampling, seed=sc.seed) if args.mock else llm
        log = run_community(sc, client, log_prompts=(sc.seed == args.log_prompts_seed))
        log["metrics"] = run_metrics(log)
        tmp = out_dir / f".{sc.run_id}.{os.getpid()}.json.tmp"
        tmp.write_text(json.dumps(log))
        os.replace(tmp, out_dir / f"{sc.run_id}.json")
        return sc.run_id

    with ThreadPoolExecutor(max_workers=1 if args.mock else args.workers) as ex:
        futs = {ex.submit(job, s): s for s in todo}
        for f in as_completed(futs):
            sc = futs[f]
            try:
                f.result()
                done += 1
            except Exception:  # noqa: BLE001 — keep the sweep alive; the run is retried next launch
                failed += 1
                print(f"  FAILED {sc.run_id}\n{traceback.format_exc(limit=3)}", file=sys.stderr)
            el = time.time() - t0
            rate = done / el if el else 0
            eta = (len(todo) - done - failed) / rate / 3600 if rate else float("nan")
            print(f"  {done + failed}/{len(todo)} {sc.run_id} | {el / 60:.1f} min elapsed | ETA {eta:.1f} h",
                  flush=True)
    print(f"finished: {done} ok, {failed} failed -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
