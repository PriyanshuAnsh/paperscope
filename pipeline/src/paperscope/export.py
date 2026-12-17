"""Files the Java server loads: the corpus, one vector file per model, ONNX models and a
parity file. Vectors are raw row-major float32 in corpus order."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from paperscope.arxiv import Paper
from paperscope.text import paper_text


def write_corpus(papers: list[Paper], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in papers:
            f.write(json.dumps(asdict(p) | {"url": f"https://arxiv.org/abs/{p.id}"}) + "\n")


def embed_corpus(model, papers: list[Paper], path: Path, batch_size: int = 128) -> np.ndarray:
    v = model.encode(
        [paper_text(p) for p in papers],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(papers) > 1000,
    )
    v = np.ascontiguousarray(v, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    v.tofile(path)
    return v


def read_vectors(path: Path, dim: int = 384) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(-1, dim)
