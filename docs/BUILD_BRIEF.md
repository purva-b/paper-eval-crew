# Build brief for days 2–4 (shared by all workers)

Read `SPEC.md` (v10) first. The sections that matter most: §6.1 (nodes), §6.2 (stage contract), §7.0 (sandbox), §7.5 (proxy), §7.8 (C1, C2), §9 (eval repo), §11.2 (M9), §11.7–11.8 (categories). Also read `REGISTER_CANDIDATES.md`, `spikes/DAY1.md`, `src/pec/contracts.py` and `src/pec/store.py`.

## Shared facts

- Python 3.12. Venv: create your own in your worktree with `uv venv --python 3.12 .venv` and `VIRTUAL_ENV=.venv uv pip install -e . pytest`. A `uv venv` has no pip, so always install with `VIRTUAL_ENV=<venv> uv pip install` and run tools with `.venv/bin/<tool>`.
- Docker Desktop is running. In the agent shell set `export DOCKER_CONFIG=$KIROCREW_SCRATCH/dockercfg` (and `mkdir -p` it) before any `docker` command; `~/.docker` is not readable from the sandbox.
- Ollama: binary at `~/.local/ollama/ollama`. Start it if needed with `OLLAMA_MODELS=~/.local/ollama/models ~/.local/ollama/ollama serve` as a background job. Only `qwen2.5:0.5b` is pulled. You may pull **one** coder model if you need a real Builder, e.g. `qwen2.5-coder:7b` (about 4.7 GB). The laptop has 24 GB RAM.
- Hosted free models: none available to you (no key). Use Ollama, the mock upstream in `spikes/b/mock_upstream.py`, or a scripted fake model.
- All agent model calls must be OpenAI-compatible calls to the proxy base URL (`langchain-openai` `ChatOpenAI(base_url=..., api_key=<run secret>)`). The proxy is `src/pec/proxy/proxy.py`.
- `$0` rule: never call a paid model. Never ask the owner for anything during your run.
- Brew installs fail inside the agent sandbox. Do not try them.
- Put scratch files under `$KIROCREW_SCRATCH`, never `/tmp`.

## Ownership (do not edit files owned by another worker)

| Worker | Owns |
|---|---|
| W1 (day 2) | `src/pec/register.py`, `src/pec/nodes/scout.py`, `src/pec/nodes/prefetch.py`, `src/pec/nodes/classify.py`, `src/pec/cli.py` (commands `check-register`, `scout`, `prefetch`, `classify`), `tests/test_day2_*.py`, `docs/DAY2.md` |
| W2 (day 3) | `src/pec/models.py`, `src/pec/nodes/reader.py`, `src/pec/nodes/scorecheck.py`, `src/pec/nodes/builder.py`, `src/pec/guard/` (stub only: allow-all with logging hook points), `src/pec/templates/A/`, `tests/test_day3_*.py`, `docs/DAY3.md` |
| W3 (day 4) | `src/pec/sandbox.py`, `src/pec/nodes/tester.py`, `src/pec/nodes/reference.py`, `src/pec/nodes/judge.py` (parity math only), `src/pec/checks/validity.py` (C1, C2), `src/pec/parity.py` (dataset and scorer parity, κ), `src/pec/proxy/proxy.py` (add grader substitution only), `sandbox/` (Dockerfiles), `tests/test_day4_*.py`, `docs/DAY4.md` |

`src/pec/contracts.py` and `src/pec/store.py` are shared and frozen. If you need a change, add a new module of your own instead and say so in your DAY doc.

## Done when

Each worker: its tests pass (`.venv/bin/python -m pytest tests -q`), its DAY doc lists what works, what was measured (with real numbers), and what is not done and why. Commit on your worktree branch with clear messages. Do not push. Do not merge.
