from paperscope.arxiv import Paper
from paperscope.retrieval import BM25Index, rrf
from paperscope.text import QUERY_PREFIX, paper_text, query_text


def _p(i: str, title: str, abstract: str) -> Paper:
    return Paper(i, title, abstract, ["X"], ["cs.LG"], "2024")


PAPERS = [
    _p("a", "Graph neural networks for molecules", "Message passing on molecular graphs."),
    _p("b", "Low-rank adaptation", "Fine-tune large language models with low-rank matrices."),
    _p("c", "Diffusion models", "Image generation by denoising."),
]


def test_bm25_finds_exact_term_match():
    idx = BM25Index(PAPERS)
    assert idx.search("denoising image generation", k=2)[0] == "c"
    assert idx.search("low-rank fine-tune", k=1) == ["b"]


def test_rrf_rewards_agreement_between_lists():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused[:2] == ["a", "b"] or fused[:2] == ["b", "a"]
    assert fused.index("c") > 1 and fused.index("d") > 1
    assert rrf([["x", "y"], ["y"]])[0] == "y"  # in both lists beats first in one


def test_query_and_paper_text_conventions():
    assert query_text("q") == QUERY_PREFIX + "q"
    assert (
        paper_text(PAPERS[1])
        == "Low-rank adaptation. Fine-tune large language models with low-rank matrices."
    )
