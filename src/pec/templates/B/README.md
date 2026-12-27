# __EVAL__

__DESC__

## Run

```bash
uv sync
uv run inspect eval __PKG__/__PKG__ --model <provider/model> --model-role grader=<provider/model> --limit 5
```

Scoring: a grader model compares the answer with the criterion (the sample target) and ends with `GRADE: C` or
`GRADE: I`. The grader is the Inspect model role `grader`; the eval fails if no model is bound to it, and a reply
without a grade scores incorrect.
