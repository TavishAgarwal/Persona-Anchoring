# Persona Maintenance Is a Hidden Parameter of LLM Social Simulations

Tavish Agarwal and Nikunj Kaushik, Maharaja Agrasen Institute of Technology, Delhi.
Code and data for the AAAI-27 Social Simulation with LLMs workshop paper (camera-ready, December 2026).

This repository contains the simulation code, the experiment configs, every run log behind the
paper, and the scripts that turn those logs into the paper's tables, figures and statistics.

## Contents

| Path | What it is |
|---|---|
| `persona_sim/v2/` | Simulation: commons environment, personas, the nine maintenance arms (`anchoring.py`), runner, reply parsing, metrics, LLM client |
| `configs/v2/e1_commons.yaml` | Main experiment: 9 arms x 3 compositions x 10 seeds, four models |
| `configs/v2/e4_memory.yaml` | Exploratory memory-window follow-up (H = 1, 2) on Nemotron-3 Super |
| `configs/v2/e6_crossfamily.yaml`, `configs/v2/ollama/` | Fifth model, run after review: OLMo-3 7B Instruct on local Ollama (8k context) |
| `outputs/v2/e1_commons/<model>/` | Raw logs, one JSON per community (270 per model: 1,080 for the four main models, plus 270 for OLMo-3) |
| `outputs/v2/e4_memory/<model>/` | Raw logs for the memory experiment (180 communities) |
| `papers/generated/` | Tables, figures and statistics exactly as cited in the paper, with a `manifest.json` per experiment |
| `scripts/` | Sweep driver and analysis scripts |
| `tests/test_v2.py` | Design invariants (arms differ only in persona content, seed pairing, parse handling) |

Each run log holds the scenario, the agents' personas, and per round the speaking order, statements,
requested and executed catches, stock before and after regrowth, the regrowth noise, and how each
reply was parsed. Full prompts are stored for seed 0.

## Reproduce the paper's numbers (no API calls)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
.venv/bin/python scripts/v2_analyze.py --exp e1_commons --all-models   # H1-H4, exploratory family X, figures
.venv/bin/python scripts/v2_crossmodel.py                              # Table 2
.venv/bin/python scripts/v2_analyze_e4.py                              # memory-window experiment
.venv/bin/python scripts/v2_language.py --exp e1_commons --all-models  # language measures
.venv/bin/python scripts/v2_camera_ready.py                            # seed-paired statistics (camera-ready)
```

The camera-ready paper reports seed-paired tests (paired bootstrap over seeds, paired t and
Wilcoxon tests, paired TOST, Page's trend test) and a late disposition gap compared over matched
rounds. These come from `scripts/v2_camera_ready.py` and are written to
`papers/generated/camera_ready/` (`stats.tex` is the paper's model table). The submitted
version's unpaired statistics are still produced by `v2_analyze.py`.

Outputs are written to `papers/generated/`. The copies already there are the ones the paper cites,
so a rerun should leave them unchanged.

## Run new simulations

Simulations call OpenAI-compatible chat endpoints; the models in the paper were served through
NVIDIA NIM (October 2026); OLMo-3 ran on a local Ollama server. Set `NVIDIA_API_KEY` in your
environment, then:

```bash
.venv/bin/python scripts/v2_sweep.py configs/v2/e1_commons.yaml --mock --limit 3   # offline pipeline check
.venv/bin/python scripts/v2_sweep.py configs/v2/e1_commons.yaml --model-index 0    # one model, all cells
```

Replies are cached in a local SQLite file, so an interrupted sweep resumes where it stopped.
