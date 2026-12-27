# __EVAL__

__DESC__

## Run

```bash
uv sync
uv run inspect eval __PKG__/__PKG__ --model <provider/model> --limit 5
```

Scoring: the agent (an Inspect `react` loop) calls tools that read per-sample state, then `submit()`s an answer.
Tools run inside the eval process and never execute model-written code; there is no `sandbox=`.
`includes()` checks the submitted answer against the target; a game or simulator replaces it with a scorer that
reads the outcome from `store()`. The run stops after `MAX_MESSAGES` messages.
