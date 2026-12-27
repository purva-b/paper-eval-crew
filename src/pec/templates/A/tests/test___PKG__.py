from __PKG__.__PKG__ import record_to_sample

# BUILDER: replace with one real row of the dataset (copy it from the prefetched data).
ROW = {"id": "q1", "question": "What is 2 + 2?", "choices": ["3", "4", "5", "6"], "answer": "4"}


def test_record_to_sample() -> None:
    s = record_to_sample(ROW)
    assert s.id == "q1"
    assert s.choices == ["3", "4", "5", "6"]
    assert s.target == "B"
