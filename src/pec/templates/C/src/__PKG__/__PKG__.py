"""__DESC__"""

import hashlib
from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import as_solver, react
from inspect_ai.dataset import Dataset, Sample
from inspect_ai.scorer import includes
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import Tool, tool
from inspect_ai.util import store
from inspect_evals_utils.huggingface import hf_dataset
from inspect_evals_utils.metadata import load_eval_version

EVAL_VERSION = load_eval_version(__file__)

# BUILDER: fill these in from spec.json / the prefetched dataset info. A task with no dataset
# (a game, a simulator) builds its samples in `get_dataset` from a fixed list instead.
DATASET_PATH = "OWNER/DATASET"  # Hugging Face dataset id
DATASET_NAME: str | None = None  # config name, or None
DATASET_REVISION = "0000000000000000000000000000000000000000"  # pinned commit SHA (never "main")
DATASET_SPLIT = "test"

# Tools run inside the eval process and never execute model-written code. Category C may use
# tools that read or change per-sample state held in `store()`. It must NOT use the bash, python,
# computer or web_browser tools or any sandbox: those make the task category F (spec 11.7).
MAX_MESSAGES = 40  # hard stop for an agent that never submits
PROMPT = (
    "You are an agent. Use the tools to find the answer, then call submit() with the answer only. "
    "Reply with a tool call every turn."
)


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one dataset row to a Sample.

    BUILDER: adapt the field names. Rules: explicit stable `id` (the dataset's own id field, or
    the SHA-1 of the input text when it has none; never an index); `target` is what the final
    answer must contain; everything a tool needs goes into `metadata["environment"]`.
    """
    question = record["question"]
    return Sample(
        id=str(record.get("id") or hashlib.sha1(question.encode()).hexdigest()),
        input=question,
        target=str(record["answer"]),
        metadata={"environment": dict(record.get("environment") or {})},
    )


def get_dataset() -> Dataset:
    return hf_dataset(
        DATASET_PATH,
        name=DATASET_NAME,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
        sample_fields=record_to_sample,
    )


@solver
def load_environment() -> Solver:
    """Copy the sample's environment into the per-sample store, where the tools read it."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        store().set("environment", dict(state.metadata.get("environment", {})))
        return state

    return solve


@tool
def lookup() -> Tool:
    """BUILDER: replace with the tools the paper's agent has. This stub reads one key."""

    async def execute(key: str) -> str:
        """Look a key up in the task's environment.

        Args:
            key: The key to look up.

        Returns:
            The stored value, or a message saying there is no such key.
        """
        value = store().get("environment", {}).get(key)
        return f"no entry for {key!r}" if value is None else str(value)

    return execute


@task
def __PKG__() -> Task:
    """__DESC__"""
    return Task(
        dataset=get_dataset(),
        solver=[load_environment(), as_solver(react(prompt=PROMPT, tools=[lookup()]))],
        # BUILDER: for a game or simulator, score the outcome kept in store() with your own @scorer.
        scorer=includes(),
        message_limit=MAX_MESSAGES,
        version=EVAL_VERSION,
    )
