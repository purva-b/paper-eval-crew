"""__DESC__"""

from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset, Sample
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice
from inspect_evals_utils.huggingface import hf_dataset
from inspect_evals_utils.metadata import load_eval_version

EVAL_VERSION = load_eval_version(__file__)

# BUILDER: fill these in from spec.json / the prefetched dataset info.
DATASET_PATH = "OWNER/DATASET"  # Hugging Face dataset id
DATASET_NAME: str | None = None  # config name, or None
DATASET_REVISION = "0000000000000000000000000000000000000000"  # pinned commit SHA (never "main")
DATASET_SPLIT = "test"


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one dataset row to a Sample.

    BUILDER: adapt the field names. Rules: explicit stable `id` taken from the row (never an
    index); `choices` is a list of answer strings; `target` is the LETTER of the correct choice.
    """
    letters = "ABCDEFGHIJ"
    choices = list(record["choices"])
    return Sample(
        id=str(record["id"]),
        input=record["question"],
        choices=choices,
        target=letters[choices.index(record["answer"])],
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
        solver=multiple_choice(),
        scorer=choice(),
        version=EVAL_VERSION,
    )
