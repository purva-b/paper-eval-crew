import importlib
import io
import wave

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ContentAudio, ModelOutput, get_model

# `__PKG__.__PKG__` is also the name of the @task function exported by the package, so import by name.
mod = importlib.import_module("__PKG__.__PKG__")


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


# BUILDER: replace with one real row of the dataset (copy it from the prefetched data).
ROW = {"id": "a1", "audio": {"bytes": _wav()}, "answer": "No"}


def test_record_to_sample_has_audio_and_text() -> None:
    s = mod.record_to_sample(ROW)
    assert s.id == "a1"
    assert s.target == "No"
    content = s.input[0].content
    assert isinstance(content[0], ContentAudio)
    assert content[0].format == "wav" and content[0].audio.startswith("data:audio/wav;base64,")
    assert content[1].text == mod.QUESTION


def test_record_to_sample_hashes_missing_id() -> None:
    row = {k: v for k, v in ROW.items() if k != "id"}
    assert len(mod.record_to_sample(row).id) == 40  # SHA-1 hex


def test_unknown_audio_format_is_rejected() -> None:
    with pytest.raises(ValueError):
        mod.audio_format(b"OggS....")


def test_mp3_is_detected() -> None:
    assert mod.audio_format(b"ID3\x04\x00\x00") == "mp3"
    assert mod.audio_format(b"\xff\xfb\x90\x00") == "mp3"


def test_scores_the_reply(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(mod, "get_dataset", lambda: MemoryDataset([mod.record_to_sample(ROW)]))
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "No.")])
    log = inspect_eval(mod.__PKG__(), model=model, display="none", log_dir=str(tmp_path))[0]
    assert log.status == "success"
    assert log.results.scores[0].metrics["accuracy"].value == 1.0
