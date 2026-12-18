import json

from paperscope.ablation import citation_tests, evaluate, write_report

TESTS = {
    "hand-checked": [
        {"query": "q1", "relevant_ids": ["a"]},
        {"query": "q2", "relevant_ids": ["b"]},
    ]
}
VARIANTS = {
    "perfect": lambda q, k: {"q1": ["a", "x"], "q2": ["b", "y"]}[q],
    "half": lambda q, k: {"q1": ["x", "a"], "q2": ["y", "z"]}[q],
}


def test_evaluate_scores_every_variant_on_every_test():
    rows = evaluate(VARIANTS, TESTS, k=10)
    assert [(r["variant"], r["test"]) for r in rows] == [
        ("perfect", "hand-checked"), ("half", "hand-checked"),
    ]  # fmt: skip
    perfect, half = rows
    assert perfect["recall@10"] == 1.0 and perfect["mrr@10"] == 1.0
    assert half["recall@10"] == 0.5 and half["mrr@10"] == 0.25
    for r in rows:
        assert all(0.0 <= r[m] <= 1.0 for m in ("recall@10", "mrr@10", "ndcg@10"))


def test_citation_test_groups_cited_papers_by_citing_title():
    titles = {"p1": "Citing paper", "p2": "Other"}
    t = citation_tests([("p1", "c1"), ("p1", "c2"), ("p2", "c3")], titles)
    assert {"query": "Citing paper", "relevant_ids": ["c1", "c2"]} in t
    assert len(t) == 2


def test_report_writes_json_markdown_and_chart(tmp_path):
    rows = evaluate(VARIANTS, TESTS, k=10)
    write_report(rows, tmp_path)
    assert json.loads((tmp_path / "ablation.json").read_text()) == rows
    md = (tmp_path / "ablation.md").read_text()
    assert "| perfect |" in md and "| half |" in md
    assert (tmp_path / "ablation.png").stat().st_size > 1000


def test_unseen_citing_keeps_only_papers_never_used_as_training_queries():
    from paperscope.ablation import unseen_citing

    train = [("a", "x"), ("b", "y")]
    held = [("a", "z"), ("c", "x"), ("c", "w")]
    assert unseen_citing(held, train) == [("c", "x"), ("c", "w")]
