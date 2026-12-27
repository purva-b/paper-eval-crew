"""__DESC__"""

import hashlib
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset, Sample
from inspect_ai.model import ModelRole
from inspect_ai.scorer import model_graded_qa
from inspect_ai.solver import generate
from inspect_evals_utils.huggingface import hf_dataset
from inspect_evals_utils.metadata import load_eval_version

EVAL_VERSION = load_eval_version(__file__)

# BUILDER: fill these in from spec.json / the prefetched dataset info.
DATASET_PATH = "OWNER/DATASET"  # Hugging Face dataset id
DATASET_NAME: str | None = None  # config name, or None
DATASET_REVISION = "0000000000000000000000000000000000000000"  # pinned commit SHA (never "main")
DATASET_SPLIT = "test"

# BUILDER: the grader prompt from the paper, if it gives one. The four variables are fixed by
# Inspect: {question}, {answer} (the model's reply), {criterion} (the Sample target) and
# {instructions}. The grader must end its reply with "GRADE: C" (pass) or "GRADE: I" (fail);
# a reply with no grade scores incorrect, so an unparseable verdict fails closed.
GRADER_TEMPLATE = """You are grading an answer to a task.

[Task]: {question}

[Submission]: {answer}

[Criterion]: {criterion}

{instructions}
"""
GRADER_INSTRUCTIONS = (
    "Decide whether the submission meets the criterion. Reason briefly, then end your reply "
    "with exactly one line: 'GRADE: C' if it does, or 'GRADE: I' if it does not."
)


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one dataset row to a Sample.

    BUILDER: adapt the field names. Rules: explicit stable `id` (the dataset's own id field, or
    the SHA-1 of the input text when it has none; never an index); `input` is the prompt the
    model sees; `target` is the reference answer or rubric text the grader receives as {criterion}.
    """
    prompt = record["prompt"]
    return Sample(
        id=str(record.get("id") or hashlib.sha1(prompt.encode()).hexdigest()),
        input=prompt,
        target=str(record["reference"]),
    )


def get_dataset() -> Dataset:
    return hf_dataset(
        DATASET_PATH,
        name=DATASET_NAME,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
        sample_fields=record_to_sample,
    )


@task
def __PKG__() -> Task:
    """__DESC__"""
    return Task(
        dataset=get_dataset(),
        solver=generate(),
        # The grader is a MODEL ROLE, never a hard-coded model name: the harness binds it with
        # `--model-role grader=<model>` and every grader call goes through the proxy. required=True
        # makes a run with no grader fail instead of silently grading with the evaluated model.
        scorer=model_graded_qa(
            template=GRADER_TEMPLATE,
            instructions=GRADER_INSTRUCTIONS,
            model_role=ModelRole("grader", required=True),
        ),
        version=EVAL_VERSION,
    )
