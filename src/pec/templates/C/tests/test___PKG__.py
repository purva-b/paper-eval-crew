import importlib

from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ModelOutput, get_model

# `__PKG__.__PKG__` is also the name of the @task function exported by the package, so import by name.
mod = importlib.import_module("__PKG__.__PKG__")

# BUILDER: replace with one real row of the dataset (copy it from the prefetched data).
ROW = {"id": "q1", "question": "What is the capital of France?", "answer": "Paris", "environment": {"capital": "Paris"}}


def test_record_to_sample() -> None:
    s = mod.record_to_sample(ROW)
    assert s.id == "q1"
    assert s.target == "Paris"
    assert s.metadata["environment"] == {"capital": "Paris"}


def test_record_to_sample_hashes_missing_id() -> None:
    row = {k: v for k, v in ROW.items() if k != "id"}
    assert len(mod.record_to_sample(row).id) == 40  # SHA-1 hex


def test_agent_uses_a_tool_then_submits(monkeypatch, tmp_path) -> None:
    """A scripted model calls the tool, reads the environment from the store, and submits."""
    monkeypatch.setattr(mod, "get_dataset", lambda: MemoryDataset([mod.record_to_sample(ROW)]))
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.for_tool_call("mockllm/model", "lookup", {"key": "capital"}),
            ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": "Paris"}),
        ],
    )
    log = inspect_eval(mod.__PKG__(), model=model, display="none", log_dir=str(tmp_path))[0]
    assert log.status == "success"
    assert log.results.scores[0].metrics["accuracy"].value == 1.0
    tool_msgs = [m for m in log.samples[0].messages if m.role == "tool"]
    assert any("Paris" in m.text for m in tool_msgs)
