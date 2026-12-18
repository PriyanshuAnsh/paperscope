"""Files the Java server loads: the corpus, one vector file per model, ONNX models and a
parity file. Vectors are raw row-major float32 in corpus order."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from paperscope.arxiv import Paper
from paperscope.text import QUERY_PREFIX, paper_text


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


# --- ONNX export -----------------------------------------------------------------------
# Each model is exported with everything after the tokenizer folded in (pooling and
# normalisation for the embedder, the score head for the reranker), so the Java server
# only tokenizes and runs one ONNX graph. The tokenizer is saved as tokenizer.json with
# truncation set, which DJL's HuggingFace tokenizer reads directly.

INPUTS = ["input_ids", "attention_mask", "token_type_ids"]


def _save_tokenizer(hf_tokenizer, max_len: int, out: Path, **config) -> None:
    tok = hf_tokenizer.backend_tokenizer
    tok.enable_truncation(max_len)
    tok.no_padding()
    tok.save(str(out / "tokenizer.json"))
    (out / "config.json").write_text(json.dumps({"max_length": max_len} | config))


def _export(module, out: Path, output_name: str) -> None:
    import torch

    ids = torch.ones(2, 8, dtype=torch.long)
    dyn = {name: {0: "batch", 1: "seq"} for name in INPUTS}
    torch.onnx.export(
        module,
        (ids, torch.ones_like(ids), torch.zeros_like(ids)),
        str(out / "model.onnx"),
        input_names=INPUTS,
        output_names=[output_name],
        dynamic_axes=dyn | {output_name: {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def export_embedder(st_model, out: Path) -> None:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    st_model.to("cpu")
    transformer, pooling = st_model[0].auto_model, st_model[1]
    mode = pooling.get_config_dict()["pooling_mode"]
    if mode not in ("cls", "mean"):
        raise ValueError(f"unsupported pooling mode {mode!r}")
    cls = mode == "cls"

    class Embed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.t = transformer.requires_grad_(False)

        def forward(self, input_ids, attention_mask, token_type_ids):
            h = self.t(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            ).last_hidden_state
            if cls:
                v = h[:, 0]
            else:
                m = attention_mask.unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            return torch.nn.functional.normalize(v, p=2, dim=1)

    transformer.eval()
    with torch.no_grad():
        _export(Embed().eval(), out, "embedding")
    _save_tokenizer(st_model.tokenizer, st_model.max_seq_length, out, query_prefix=QUERY_PREFIX)


def export_reranker(cross_encoder, out: Path, max_len: int = 512) -> None:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    model = cross_encoder.model.to("cpu").eval()

    class Score(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model.requires_grad_(False)

        def forward(self, input_ids, attention_mask, token_type_ids):
            logits = self.m(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            ).logits
            return logits[:, 0]

    with torch.no_grad():
        _export(Score().eval(), out, "score")
    _save_tokenizer(cross_encoder.tokenizer, max_len, out)


def _batch(encodings) -> dict:
    n = max(len(e.ids) for e in encodings)
    arr = {k: np.zeros((len(encodings), n), dtype=np.int64) for k in INPUTS}
    for i, e in enumerate(encodings):
        arr["input_ids"][i, : len(e.ids)] = e.ids
        arr["attention_mask"][i, : len(e.ids)] = e.attention_mask
        arr["token_type_ids"][i, : len(e.ids)] = e.type_ids
    return arr


def _session(model_dir: Path):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    return (
        ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"]),
        Tokenizer.from_file(str(model_dir / "tokenizer.json")),
    )


def onnx_embed(model_dir: Path, texts: list[str]) -> np.ndarray:
    sess, tok = _session(model_dir)
    return sess.run(None, _batch(tok.encode_batch(texts)))[0]


def onnx_rerank(model_dir: Path, pairs: list[tuple[str, str]]) -> np.ndarray:
    sess, tok = _session(model_dir)
    return sess.run(None, _batch(tok.encode_batch(pairs)))[0]


def write_parity(st_model, texts: list[str], path: Path) -> None:
    """Sentences and their Python embeddings; the Java test must reproduce them."""
    v = st_model.encode(texts, normalize_embeddings=True)
    path.write_text(json.dumps({"texts": texts, "embeddings": v.round(7).tolist()}))


def write_reranker_parity(cross_encoder, pairs: list[tuple[str, str]], path: Path) -> None:
    """Query/passage pairs and their Python scores; the Java test must reproduce them."""
    scores = [float(x) for x in cross_encoder.predict(pairs)]
    path.write_text(json.dumps({"pairs": [list(p) for p in pairs], "scores": scores}))
