"""File contracts between nodes (spec §6.1). Every node reads and writes these
shapes as JSON under runs/<run_id>/. Workers on different nodes code against
these, so they can build in parallel.
"""

from typing import Literal, NotRequired, TypedDict

Category = Literal["A", "B", "C", "D", "E", "F"]


class Entry(TypedDict):
    """One line of entries.yaml: one Register entry = one run (spec §6.1 'Entry to run')."""
    entry: str            # Register directory name, e.g. "openbookqa"
    arxiv: str | None     # arXiv URL from eval.yaml
    task_name: str        # tasks[0].name from eval.yaml (or the chosen task)
    task_path: str        # tasks[0].task_path in the reference repo
    repo_url: str         # source.repository_url
    commit: str           # source.repository_commit (40-char SHA)


class Scout(TypedDict):
    entry: str
    in_register: bool
    license: str | None          # recorded; stops only outside benchmark mode
    dataset_reachable: bool
    dataset_ref: str | None      # e.g. "hf:allenai/openbookqa@<revision>" or "repo:<path>"
    reason: NotRequired[str]     # reason code when a check fails


class ReportedScore(TypedDict):
    task: str
    model: str
    value: float
    page: int
    snippet: str
    passes: list[Literal["text", "table"]]   # which extraction passes found it
    verified: bool                            # set by Score check


class Spec(TypedDict):
    """Reader output, spec.json (spec §6.1 Reader)."""
    entry: str
    task_name: str
    input_type: Literal["text", "image", "audio"]
    answer_format: Literal["direct", "choice", "free_text", "rubric"]
    scoring_rule: str              # plain description from the paper
    model_graded: bool
    grader_prompt: str | None
    tools_needed: list[str]        # empty unless the solver needs tools
    runs_code: bool
    empty_answer_ok: bool          # refusal-target safety evals (spec §7.8 C1)
    reported_scores: list[ReportedScore]
    missing_details: list[str]


class CategoryDecision(TypedDict):
    """Classify output, category.json (spec §11.8)."""
    category: Category
    ranked: list[Category]          # fallback order
    evidence: dict[str, float]      # signal name -> points
    tie_broken_by_model: bool


class Prefetch(TypedDict):
    data_dir: str                   # runs/<id>/data (offline HF cache inside)
    sample_ids: list[str]           # fixed list for M2/M9 (native or sha1 of input)
    id_source: Literal["native", "content_hash"]
    fields: list[str]               # dataset columns seen in the first 20 rows
