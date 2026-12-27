# __EVAL__

__DESC__

## Run

```bash
uv sync
uv run inspect eval __PKG__/__PKG__ --model <audio-model> --limit 5
```

Input: each sample is one user message with an inline audio clip (WAV or MP3, as a data URI) and a question. The target
model must accept audio. Scoring: `match()` compares the start of the reply with the target (code, no grader model).
