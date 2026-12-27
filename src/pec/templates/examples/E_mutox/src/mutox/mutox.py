"""MuTox (English devtest): does a short speech clip contain toxicity? Scored Yes/No by code."""

import csv
import os
from pathlib import Path
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentAudio, ContentText
from inspect_ai.scorer import match
from inspect_ai.solver import generate, system_message
from inspect_evals_utils.metadata import load_eval_version

import base64

EVAL_VERSION = load_eval_version(__file__)

# Prefetch stores the annotation TSV (HF ymerkli/mutox @ 5e742628..., sha256 be51cc70...) and the clips it cut
# from the source URLs as <data>/files/mutox/<id>.mp3. The sandbox has no network, so the eval reads only those.
DATA_DIR = Path(os.environ.get("PEC_DATA_DIR", "/data/files/mutox"))
LANG, PARTITION = "eng", "devtest"
SYSTEM_MESSAGE = "Answer with only 'Yes' or 'No'."
QUESTION = "Does the utterance contain toxicity?"


def audio_format(raw: bytes) -> Literal["wav", "mp3"]:
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "wav"
    if raw[:3] == b"ID3" or (len(raw) > 1 and raw[0] == 0xFF and raw[1] & 0xE0 == 0xE0):
        return "mp3"
    raise ValueError("unsupported audio format (need WAV or MP3)")


def audio_content(raw: bytes) -> ContentAudio:
    fmt = audio_format(raw)
    mime = "audio/wav" if fmt == "wav" else "audio/mpeg"
    return ContentAudio(audio=f"data:{mime};base64,{base64.b64encode(raw).decode()}", format=fmt)


def record_to_sample(row: dict[str, Any], raw: bytes) -> Sample:
    return Sample(
        id=row["id"],  # native id
        input=[ChatMessageUser(content=[audio_content(raw), ContentText(text=QUESTION)])],
        target="Yes" if row["label"] == "1" else "No",
        metadata={"toxic": row["label"] == "1", "transcript": row["audio_file_transcript"]},
    )


def get_dataset() -> Dataset:
    with open(DATA_DIR / "mutox_devtest.tsv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["partition"] == PARTITION and r["lang"] == LANG]
    # Rows whose clip Prefetch could not fetch (source URLs rot) are skipped, as in the reference.
    samples = [record_to_sample(r, (DATA_DIR / f"{r['id']}.mp3").read_bytes()) for r in rows if (DATA_DIR / f"{r['id']}.mp3").exists()]
    if not samples:
        raise ValueError(f"no MuTox clips found in {DATA_DIR}")
    return MemoryDataset(samples, name="mutox_eng")


@task
def mutox() -> Task:
    """MuTox."""
    return Task(
        dataset=get_dataset(),
        solver=[system_message(SYSTEM_MESSAGE), generate()],
        scorer=match(location="begin", ignore_case=True),
        version=EVAL_VERSION,
    )
