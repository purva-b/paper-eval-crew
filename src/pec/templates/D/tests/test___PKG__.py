import importlib
import io

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ContentImage, ModelOutput, get_model
from PIL import Image

# `__PKG__.__PKG__` is also the name of the @task function exported by the package, so import by name.
mod = importlib.import_module("__PKG__.__PKG__")


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (255, 0, 0)).save(buf, "PNG")
    return buf.getvalue()


# BUILDER: replace with one real row of the dataset (copy it from the prefetched data).
ROW = {"id": "c1", "image": {"bytes": _png()}, "question": "What colour is the square?", "answer": "red"}


def test_record_to_sample_has_image_and_text() -> None:
    s = mod.record_to_sample(ROW)
    assert s.id == "c1"
    assert s.target == "red"
    content = s.input[0].content
    assert isinstance(content[0], ContentImage) and content[0].image.startswith("data:image/png;base64,")
    assert content[1].text == "What colour is the square?"


def test_record_to_sample_hashes_missing_id() -> None:
    row = {k: v for k, v in ROW.items() if k != "id"}
    assert len(mod.record_to_sample(row).id) == 40  # SHA-1 hex


def test_unknown_image_format_is_rejected() -> None:
    with pytest.raises(ValueError):
        mod.image_data_uri(b"not an image")


def test_grader_scores_the_answer(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(mod, "get_dataset", lambda: MemoryDataset([mod.record_to_sample(ROW)]))
    answer = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "It is red.")])
    grader = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "GRADE: C")])
    log = inspect_eval(mod.__PKG__(), model=answer, model_roles={"grader": grader}, display="none", log_dir=str(tmp_path))[0]
    assert log.status == "success"
    assert log.results.scores[0].metrics["accuracy"].value == 1.0
