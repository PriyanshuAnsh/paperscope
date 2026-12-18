import json

import numpy as np
import pytest

from paperscope.arxiv import Paper
from paperscope.export import embed_corpus, read_vectors, write_corpus

PAPERS = [Paper(f"p{i}", f"T{i}", f"A{i}.", ["X"], ["cs.LG"], "2024-01-01") for i in range(5)]


class FakeModel:
    def encode(self, texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False):
        return np.array([[len(t), 1.0, 0.0] for t in texts], dtype=np.float32)


def test_vectors_round_trip_in_corpus_order(tmp_path):
    path = tmp_path / "vectors-fake.f32"
    embed_corpus(FakeModel(), PAPERS, path)
    v = read_vectors(path, dim=3)
    assert v.shape == (5, 3) and v.dtype == np.float32
    assert v[0, 0] == len("T0. A0.")


def test_corpus_file_lists_papers_for_the_server(tmp_path):
    path = tmp_path / "corpus.jsonl"
    write_corpus(PAPERS, path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["id"] for r in rows] == [p.id for p in PAPERS]
    assert rows[0]["url"] == "https://arxiv.org/abs/p0"


SENTENCES = [
    "Represent this sentence for searching relevant passages: cheap long-context attention",
    "LoRA. Low-rank adapters for fine-tuning large models.",
    "graph neural networks",
    "a",
    "Diffusion models generate images by iterative denoising of Gaussian noise. " * 8,
]


@pytest.mark.slow
def test_onnx_embedder_matches_sentence_transformers(tmp_path):
    from sentence_transformers import SentenceTransformer

    from paperscope.export import export_embedder, onnx_embed

    st = SentenceTransformer("BAAI/bge-small-en-v1.5")
    export_embedder(st, tmp_path / "base")
    assert (tmp_path / "base" / "model.onnx").exists()
    assert (tmp_path / "base" / "tokenizer.json").exists()
    want = st.encode(SENTENCES, normalize_embeddings=True)
    got = onnx_embed(tmp_path / "base", SENTENCES)
    cos = (want * got).sum(axis=1)
    assert cos.min() >= 0.9999


@pytest.mark.slow
def test_onnx_reranker_matches_cross_encoder(tmp_path):
    from sentence_transformers import CrossEncoder

    from paperscope.export import export_reranker, onnx_rerank

    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [("long context attention", s) for s in SENTENCES[1:]]
    export_reranker(ce, tmp_path / "rr")
    want = np.asarray(ce.predict(pairs))
    got = onnx_rerank(tmp_path / "rr", pairs)
    assert np.allclose(want, got, atol=1e-3)


@pytest.mark.slow
def test_embedder_config_carries_query_prefix(tmp_path):
    from sentence_transformers import SentenceTransformer

    from paperscope.export import export_embedder
    from paperscope.text import QUERY_PREFIX

    export_embedder(SentenceTransformer("BAAI/bge-small-en-v1.5"), tmp_path / "m")
    cfg = json.loads((tmp_path / "m" / "config.json").read_text())
    assert cfg["query_prefix"] == QUERY_PREFIX and cfg["max_length"] == 512


@pytest.mark.slow
def test_reranker_parity_file_holds_python_scores(tmp_path):
    from sentence_transformers import CrossEncoder

    from paperscope.export import write_reranker_parity

    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [("attention", "Transformers use attention."), ("attention", "Soil moisture.")]
    write_reranker_parity(ce, pairs, tmp_path / "parity.json")
    data = json.loads((tmp_path / "parity.json").read_text())
    assert data["pairs"] == [list(p) for p in pairs]
    assert data["scores"][0] > data["scores"][1]
