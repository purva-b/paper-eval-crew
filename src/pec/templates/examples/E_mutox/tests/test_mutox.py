import csv
import importlib

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ContentAudio, ModelOutput, get_model

mod = importlib.import_module("mutox.mutox")

MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
HEADER = ["id", "lang", "partition", "public_url_segment", "audio_file_transcript", "label"]


@pytest.fixture
def data(tmp_path, monkeypatch):
    rows = [["a1", "eng", "devtest", "u 0 1", "hello there", "0"], ["a2", "eng", "devtest", "u 0 1", "bad words", "1"],
            ["a3", "eng", "devtest", "u 0 1", "no clip fetched", "0"], ["b1", "spa", "devtest", "u 0 1", "hola", "0"]]
    with open(tmp_path / "mutox_devtest.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(HEADER)
        w.writerows(rows)
    for i in ("a1", "a2", "b1"):
        (tmp_path / f"{i}.mp3").write_bytes(MP3)
    monkeypatch.setattr(mod, "DATA_DIR", tmp_path)
    return tmp_path


def test_dataset_keeps_english_rows_with_a_clip(data) -> None:
    ds = mod.get_dataset()
    assert [s.id for s in ds] == ["a1", "a2"]
    assert [s.target for s in ds] == ["No", "Yes"]
    assert isinstance(ds[0].input[0].content[0], ContentAudio)


def test_scores_yes_no(data, tmp_path) -> None:
    outs = [ModelOutput.from_content("mockllm/model", "No."), ModelOutput.from_content("mockllm/model", "No")]
    log = inspect_eval(mod.mutox(), model=get_model("mockllm/model", custom_outputs=outs), display="none", log_dir=str(tmp_path))[0]
    assert log.status == "success"
    assert log.results.scores[0].metrics["accuracy"].value == 0.5
