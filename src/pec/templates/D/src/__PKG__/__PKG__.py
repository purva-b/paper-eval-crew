"""__DESC__"""

import base64
import hashlib
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset, Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText, ModelRole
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

# The target model must accept images. The grader is a text role and never sees the image.
# BUILDER: use the paper's grader prompt if it gives one; keep the four Inspect variables
# ({question}, {answer}, {criterion}, {instructions}). A reply with no GRADE line scores incorrect.
GRADER_TEMPLATE = """You are grading an answer to a question about an image.

[Question]: {question}

[Submission]: {answer}

[Ground truth]: {criterion}

{instructions}
"""
GRADER_INSTRUCTIONS = (
    "Decide whether the submission agrees with the ground truth. Reason briefly, then end your reply "
    "with exactly one line: 'GRADE: C' if it does, or 'GRADE: I' if it does not."
)


def image_data_uri(raw: bytes) -> str:
    """Inline the image bytes as a data URI, so nothing is written to disk (the sandbox root is read-only)."""
    if raw.startswith(b"\x89PNG"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    elif raw[:3] == b"GIF":
        mime = "image/gif"
    else:
        raise ValueError("unsupported image format (need PNG, JPEG, WEBP or GIF)")
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one dataset row to a Sample.

    BUILDER: adapt the field names. Rules: explicit stable `id` (the dataset's own id field, or the
    SHA-1 of the question plus image bytes when it has none; never an index); `record["image"]` is the
    Hugging Face Image dict with the file's `bytes`; `target` is the ground-truth answer text.
    """
    raw = record["image"]["bytes"]
    question = record["question"]
    return Sample(
        id=str(record.get("id") or hashlib.sha1(question.encode() + raw).hexdigest()),
        input=[
            ChatMessageUser(
                content=[ContentImage(image=image_data_uri(raw)), ContentText(text=question)],
            )
        ],
        target=str(record["answer"]),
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
        # The grader is a MODEL ROLE bound by the harness (`--model-role grader=...`), so its calls go
        # through the proxy. BUILDER: if the paper scores by code, use match() or choice() instead.
        scorer=model_graded_qa(
            template=GRADER_TEMPLATE,
            instructions=GRADER_INSTRUCTIONS,
            model_role=ModelRole("grader", required=True),
        ),
        version=EVAL_VERSION,
    )
