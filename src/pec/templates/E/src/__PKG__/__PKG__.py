"""__DESC__"""

import base64
import hashlib
from typing import Any, Literal

from inspect_ai import Task, task
from datasets import Audio
from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentAudio, ContentText
from inspect_ai.scorer import match
from inspect_ai.solver import generate, system_message
from inspect_evals_utils.huggingface import load_dataset
from inspect_evals_utils.metadata import load_eval_version

EVAL_VERSION = load_eval_version(__file__)

# BUILDER: fill these in from spec.json / the prefetched dataset info. Audio that Prefetch stored as
# files (not inside a dataset) is read from the read-only data mount instead: see `audio_from_file`.
DATASET_PATH = "OWNER/DATASET"  # Hugging Face dataset id
DATASET_NAME: str | None = None  # config name, or None
DATASET_REVISION = "0000000000000000000000000000000000000000"  # pinned commit SHA (never "main")
DATASET_SPLIT = "test"

# The target model must accept audio. BUILDER: take the prompt and answer format from the paper.
SYSTEM_MESSAGE = "Answer with only 'Yes' or 'No'."
QUESTION = "Does the utterance contain toxicity?"


def audio_format(raw: bytes) -> Literal["wav", "mp3"]:
    """Sniff the container. Inspect and the OpenAI-compatible API take only wav and mp3."""
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "wav"
    if raw[:3] == b"ID3" or (len(raw) > 1 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0):
        return "mp3"
    raise ValueError("unsupported audio format (need WAV or MP3; convert other formats in Prefetch)")


def audio_content(raw: bytes) -> ContentAudio:
    """Inline the audio bytes as a data URI, so nothing is written to disk (the sandbox root is read-only)."""
    fmt = audio_format(raw)
    mime = "audio/wav" if fmt == "wav" else "audio/mpeg"
    return ContentAudio(audio=f"data:{mime};base64,{base64.b64encode(raw).decode()}", format=fmt)


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert one dataset row to a Sample.

    BUILDER: adapt the field names. Rules: explicit stable `id` (the dataset's own id field, or the
    SHA-1 of the audio bytes when it has none; never an index); `record["audio"]` is the Hugging Face
    Audio dict with the file's `bytes`; `target` is the expected answer text, which `match()` compares
    with the start of the reply.
    """
    raw = record["audio"]["bytes"]
    return Sample(
        id=str(record.get("id") or hashlib.sha1(raw).hexdigest()),
        input=[ChatMessageUser(content=[audio_content(raw), ContentText(text=QUESTION)])],
        target=str(record["answer"]),
    )


def get_dataset() -> Dataset:
    ds = load_dataset(DATASET_PATH, DATASET_NAME, split=DATASET_SPLIT, revision=DATASET_REVISION)
    # decode=False keeps the file bytes. Decoding audio into arrays needs torch, which the sandbox image lacks.
    ds = ds.cast_column("audio", Audio(decode=False))
    return MemoryDataset([record_to_sample(row) for row in ds], name=DATASET_PATH)


@task
def __PKG__() -> Task:
    """__DESC__"""
    return Task(
        dataset=get_dataset(),
        solver=[system_message(SYSTEM_MESSAGE), generate()],
        # BUILDER: if the paper uses a grader, copy the scorer from template D and bind the `grader` role.
        scorer=match(location="begin", ignore_case=True),
        version=EVAL_VERSION,
    )
