import json

import pytest

from paperscope.arxiv import Paper
from paperscope.testset import load_testset, review

PAPERS = {
    f"2401.0000{i}": Paper(
        f"2401.0000{i}", f"Title {i}", f"Abstract {i}.", ["X"], ["cs.LG"], "2024"
    )
    for i in range(1, 4)
}
DRAFT = [
    {"paper_id": "2401.00001", "query": "first candidate"},
    {"paper_id": "2401.00002", "query": "second candidate"},
    {"paper_id": "2401.00003", "query": "third candidate"},
]


def _scripted(answers: list[str]):
    it = iter(answers)
    return lambda prompt="": next(it)


def test_review_accepts_edits_and_rejects(tmp_path):
    out = tmp_path / "testset.jsonl"
    shown: list[str] = []
    review(DRAFT, PAPERS, out, input_fn=_scripted(["a", "e", "better wording", "r"]),
           print_fn=shown.append)  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows == [
        {"query": "first candidate", "relevant_ids": ["2401.00001"]},
        {"query": "better wording", "relevant_ids": ["2401.00002"]},
    ]
    assert any("Title 1" in s for s in shown)  # the paper is shown next to its question


def test_review_resumes_after_quitting(tmp_path):
    out = tmp_path / "testset.jsonl"
    review(DRAFT, PAPERS, out, input_fn=_scripted(["a", "q"]), print_fn=lambda s: None)
    review(DRAFT, PAPERS, out, input_fn=_scripted(["a", "a"]), print_fn=lambda s: None)
    assert [r["query"] for r in load_testset(out, PAPERS)] == [
        "first candidate", "second candidate", "third candidate",
    ]  # fmt: skip


def test_loader_rejects_unknown_paper_ids(tmp_path):
    out = tmp_path / "testset.jsonl"
    out.write_text(json.dumps({"query": "q", "relevant_ids": ["9999.99999"]}) + "\n")
    with pytest.raises(ValueError, match="9999.99999"):
        load_testset(out, PAPERS)
