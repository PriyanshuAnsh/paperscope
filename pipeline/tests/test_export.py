import json

import numpy as np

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
