import pytest

from paperscope.arxiv import Paper
from paperscope.text import QUERY_PREFIX
from paperscope.train import build_pairs, train

PAPERS = {
    i: Paper(i, f"Title {i}", f"Abstract {i}.", ["X"], ["cs.LG"], "2024") for i in ("a", "b", "c")
}
QUERIES = [{"paper_id": "a", "query": "q about a"}, {"paper_id": "b", "query": "q about b"}]
CITES = [("c", "a")]


def test_pairs_from_questions_and_citations():
    both = build_pairs(QUERIES, CITES, PAPERS, questions=True, citations=True)
    assert (QUERY_PREFIX + "q about a", "Title a. Abstract a.") in both
    assert (QUERY_PREFIX + "Title c", "Title a. Abstract a.") in both  # citing title -> cited
    assert len(build_pairs(QUERIES, CITES, PAPERS, questions=True, citations=False)) == 2
    assert len(build_pairs(QUERIES, CITES, PAPERS, questions=False, citations=True)) == 1


@pytest.mark.slow
def test_training_smoke_produces_a_loadable_model(tmp_path):
    from sentence_transformers import SentenceTransformer

    pairs = [(f"{QUERY_PREFIX}question {i}", f"Paper {i}. About topic {i}.") for i in range(16)]
    out = tmp_path / "model"
    train("sentence-transformers/paraphrase-MiniLM-L3-v2", pairs, out, epochs=1, batch_size=8)
    model = SentenceTransformer(str(out))
    assert model.encode(["hello"]).shape == (1, 384)
