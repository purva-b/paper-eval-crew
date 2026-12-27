# __EVAL__

__DESC__

## Run

```bash
uv sync
uv run inspect eval __PKG__/__PKG__ --model <provider/model> --limit 5
```

Scoring: the model answers with a letter; `choice()` compares it to the target letter (code, no grader model).
