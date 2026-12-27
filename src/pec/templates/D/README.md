# __EVAL__

__DESC__

## Run

```bash
uv sync
uv run inspect eval __PKG__/__PKG__ --model <vision-model> --model-role grader=<text-model> --limit 5
```

Input: each sample is one user message with an inline image (data URI) and a question. The target model must accept
images; the grader only sees text. Scoring: the grader role compares the answer with the ground truth and ends with
`GRADE: C` or `GRADE: I`; the eval fails if no model is bound to `grader`.
