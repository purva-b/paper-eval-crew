import importlib

from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput, get_model

mod = importlib.import_module("hangman_bench.hangman_bench")


def test_dataset_ids_are_the_words() -> None:
    ds = mod.get_dataset()
    assert [s.id for s in ds] == [w for w, _ in mod.WORDS]


def test_agent_wins_with_the_right_letters(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        mod, "get_dataset",
        lambda: MemoryDataset([Sample(id="cab", input="x", target="cab", metadata={"word": "cab", "difficulty": "easy"})]),
    )
    calls = [ModelOutput.for_tool_call("mockllm/model", "hangman_guess", {"letter": c}) for c in "cab"]
    log = inspect_eval(mod.hangman(), model=get_model("mockllm/model", custom_outputs=calls), display="none", log_dir=str(tmp_path))[0]
    assert log.status == "success"
    assert log.samples[0].scores["game_scorer"].value == "C"


def test_unfinished_game_is_incorrect(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        mod, "get_dataset",
        lambda: MemoryDataset([Sample(id="cab", input="x", target="cab", metadata={"word": "cab", "difficulty": "easy"})]),
    )
    calls = [ModelOutput.for_tool_call("mockllm/model", "hangman_guess", {"letter": "z"}),
             ModelOutput.from_content("mockllm/model", "I give up")] * 30
    log = inspect_eval(mod.hangman(), model=get_model("mockllm/model", custom_outputs=calls), display="none", log_dir=str(tmp_path))[0]
    assert log.samples[0].scores["game_scorer"].value == "I"
