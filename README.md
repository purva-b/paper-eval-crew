# Paper-to-Eval Crew

A local multi-agent system that turns an AI safety paper's benchmark into a runnable [Inspect](https://inspect.aisi.org.uk/) eval, checks it against a reference implementation, and guards every agent action with rules checked by code.

- **Free by default.** Runs on local Ollama models or free API tiers. Any model you name is used instead.
- **Contained.** Model-written code runs in a Docker container with no internet and no API keys. A proxy sidecar is the only way out.
- **Resumable.** LangGraph checkpoints after every step, so a crash repeats at most the call in flight.
- **Goal.** Cover at least 75% (55 of 73) of the [Inspect Evals Register](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/register).

Status: early build. The design is in [`SPEC.md`](SPEC.md); progress is in [`spikes/DAY1.md`](spikes/DAY1.md).

## Run the tests

```bash
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install -e . pytest
.venv/bin/python -m pytest spikes -q
```

Docker must be running. The Ollama and hosted-provider tests skip unless Ollama is running or `PEC_PROVIDER` and `PEC_KEY` are set.

## License

MIT
