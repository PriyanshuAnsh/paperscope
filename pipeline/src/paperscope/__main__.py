"""Pipeline CLI: `python -m paperscope <step> [options]`. Each step reads and writes
files under the data dir (see `paperscope.paths`), so steps can be rerun or resumed."""

import argparse
import datetime
import logging
from pathlib import Path

import httpx

from paperscope.paths import data_dir

CATEGORIES = ["cs.LG", "cs.CL", "cs.AI", "cs.CV", "stat.ML"]


def cmd_fetch(args) -> None:
    from paperscope.arxiv import fetch

    until = args.until or datetime.date.today().strftime("%Y-%m")
    with httpx.Client() as client:
        n = fetch(
            CATEGORIES,
            args.total,
            data_dir() / "papers.jsonl",
            client,
            until=until,
            per_month=args.per_month,
        )
    print(f"{n} papers in {data_dir() / 'papers.jsonl'}")


def cmd_citations(args) -> None:
    from paperscope.arxiv import load_papers
    from paperscope.citations import citation_pairs, fetch_openalex, load_rows

    d = data_dir()
    ids = [p.id for p in load_papers(d / "papers.jsonl")]
    with httpx.Client() as client:
        fetch_openalex(ids, d / "openalex.jsonl", client)
    pairs = citation_pairs(load_rows(d / "openalex.jsonl"))
    print(f"{len(pairs)} citation pairs inside the collection of {len(ids)} papers")


def cmd_split(args) -> None:
    from paperscope.arxiv import load_papers
    from paperscope.citations import citation_pairs, load_rows
    from paperscope.splits import make_splits

    d = data_dir()
    ids = [p.id for p in load_papers(d / "papers.jsonl")]
    pairs = citation_pairs(load_rows(d / "openalex.jsonl"))
    s = make_splits(ids, pairs, seed=args.seed, n_qgen=args.qgen)
    s.save(d / "splits.json")
    print(
        f"test papers {len(s.test_papers)}, question papers {len(s.qgen_papers)}, "
        f"train citations {len(s.train_citations)}, held-out {len(s.heldout_citations)}"
    )


def cmd_qgen(args) -> None:
    import asyncio

    from paperscope.arxiv import load_papers
    from paperscope.qgen import generate
    from paperscope.splits import Splits

    d = data_dir()
    wanted = set(Splits.load(d / "splits.json").qgen_papers)
    papers = [p for p in load_papers(d / "papers.jsonl") if p.id in wanted]

    async def run() -> dict:
        async with httpx.AsyncClient(base_url=args.base_url) as client:
            return await generate(
                papers, d / "queries.jsonl", client, args.model, concurrency=args.concurrency
            )

    print(asyncio.run(run()))


def cmd_draft(args) -> None:
    """Draft test questions for the test papers (one LLM pass, same prompt as qgen)."""
    import asyncio

    from paperscope.arxiv import load_papers
    from paperscope.qgen import generate
    from paperscope.splits import Splits

    d = data_dir()
    wanted = set(Splits.load(d / "splits.json").test_papers)
    papers = [p for p in load_papers(d / "papers.jsonl") if p.id in wanted]

    async def run() -> dict:
        async with httpx.AsyncClient(base_url=args.base_url) as client:
            return await generate(papers, d / "testset_draft.jsonl", client, args.model)

    print(asyncio.run(run()))


def cmd_review(args) -> None:
    from paperscope.arxiv import load_papers
    from paperscope.qgen import load_queries
    from paperscope.testset import review

    d = data_dir()
    papers = {p.id: p for p in load_papers(d / "papers.jsonl")}
    draft = load_queries(d / "testset_draft.jsonl")
    if args.one_per_paper:
        seen: set[str] = set()
        draft = [r for r in draft if not (r["paper_id"] in seen or seen.add(r["paper_id"]))]
    review(draft, papers, d / "testset.jsonl")


BASE_MODEL = "BAAI/bge-small-en-v1.5"


def cmd_train(args) -> None:
    from paperscope.arxiv import load_papers
    from paperscope.qgen import load_queries
    from paperscope.splits import Splits
    from paperscope.train import build_pairs, train

    d = data_dir()
    papers = {p.id: p for p in load_papers(d / "papers.jsonl")}
    splits = Splits.load(d / "splits.json")
    test = set(splits.test_papers)
    queries = [q for q in load_queries(d / "queries.jsonl") if q["paper_id"] not in test]
    pairs = build_pairs(
        queries, splits.train_citations, papers, questions=args.questions, citations=args.citations
    )
    print(f"training {args.name} on {len(pairs)} pairs")
    train(
        args.base, pairs, d / "models" / args.name, epochs=args.epochs, batch_size=args.batch_size
    )


RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DENSE = ("base", "ft-questions", "ft-citations", "ft-both")


def _model_path(name: str) -> str:
    return BASE_MODEL if name == "base" else str(data_dir() / "models" / name)


def cmd_embed(args) -> None:
    """Embed every paper with each model -> serve/vectors-<name>.f32 (+ serve/corpus.jsonl)."""
    from sentence_transformers import SentenceTransformer

    from paperscope.arxiv import load_papers
    from paperscope.export import embed_corpus, write_corpus

    d = data_dir()
    papers = load_papers(d / "papers.jsonl")
    write_corpus(papers, d / "serve" / "corpus.jsonl")
    for name in args.models:
        model = SentenceTransformer(_model_path(name))
        v = embed_corpus(model, papers, d / "serve" / f"vectors-{name}.f32")
        print(f"{name}: {v.shape}")


def cmd_ablation(args) -> None:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from paperscope.ablation import citation_tests, evaluate, unseen_citing, write_report
    from paperscope.arxiv import load_papers
    from paperscope.export import read_vectors
    from paperscope.retrieval import BM25Index, DenseIndex, rerank, rrf
    from paperscope.splits import Splits
    from paperscope.testset import load_testset

    d = data_dir()
    papers = load_papers(d / "papers.jsonl")
    by_id = {p.id: p for p in papers}
    tests = {"test set": load_testset(d / "testset.jsonl", by_id)}
    splits = Splits.load(d / "splits.json")
    titles = {p.id: p.title for p in papers}
    if splits.heldout_citations:
        tests["held-out citations"] = citation_tests(splits.heldout_citations, titles)
        unseen = unseen_citing(splits.heldout_citations, splits.train_citations)
        tests["held-out citations, unseen citing papers"] = citation_tests(unseen, titles)

    bm25 = BM25Index(papers)
    variants = {"BM25": bm25.search}
    dense = {}
    for name in DENSE:
        vec = d / "serve" / f"vectors-{name}.f32"
        if not vec.exists():
            print(f"skipping {name}: no {vec.name} (run `embed` first)")
            continue
        dense[name] = DenseIndex(SentenceTransformer(_model_path(name)), papers, read_vectors(vec))
        variants[f"dense: {name}"] = dense[name].search
    best = dense.get("ft-both") or dense.get("base")
    if best is not None:

        def hybrid(q: str, k: int) -> list[str]:
            return rrf([bm25.search(q, 50), best.search(q, 50)])[:k]

        variants["hybrid (BM25 + best dense, RRF)"] = hybrid
        if args.rerank:
            ce = CrossEncoder(RERANKER)
            variants["hybrid + reranker"] = lambda q, k: rerank(ce, q, hybrid(q, 25), by_id, top=k)
    rows = evaluate(variants, tests)
    out = d / args.out
    write_report(rows, out)
    print((out / "ablation.md").read_text())


PARITY_TEXTS = [
    "Represent this sentence for searching relevant passages: cheap long-context attention",
    "Represent this sentence for searching relevant passages: graph neural networks for molecules",
    "LoRA: Low-Rank Adaptation of Large Language Models. We freeze the pretrained weights.",
    "Diffusion models generate images by iteratively denoising Gaussian noise.",
    "x",
]


def cmd_export(args) -> None:
    """ONNX models + tokenizers + parity files for the Java server, under serve/models."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from paperscope.export import (
        export_embedder,
        export_reranker,
        write_parity,
        write_reranker_parity,
    )

    out = data_dir() / "serve" / "models"
    for name in args.models:
        path = _model_path(name)
        if name != "base" and not Path(path).exists():
            print(f"skipping {name}: not trained")
            continue
        st = SentenceTransformer(path, device="cpu")
        export_embedder(st, out / name)
        write_parity(st, PARITY_TEXTS, out / name / "parity.json")
        print(f"exported {name}")
    ce = CrossEncoder(RERANKER, device="cpu")
    export_reranker(ce, out / "reranker")
    pairs = [(t.split(": ", 1)[-1], d) for t in PARITY_TEXTS[:2] for d in PARITY_TEXTS[2:]]
    write_reranker_parity(ce, pairs, out / "reranker" / "parity.json")
    print("exported reranker")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(prog="paperscope")
    sub = p.add_subparsers(dest="step", required=True)
    f = sub.add_parser("fetch", help="download arXiv metadata")
    f.add_argument("--total", type=int, default=50_000)
    f.add_argument("--per-month", type=int, default=2_100, help="cap per month (spreads dates)")
    f.add_argument("--until", help="newest month to fetch, YYYY-MM (default: this month)")
    f.set_defaults(func=cmd_fetch)
    c = sub.add_parser("citations", help="download citation links from OpenAlex")
    c.set_defaults(func=cmd_citations)
    sp = sub.add_parser("split", help="split papers and citations into train and test")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--qgen", type=int, default=20_000, help="papers that get LLM questions")
    sp.set_defaults(func=cmd_split)
    q = sub.add_parser("qgen", help="write search questions for papers with an LLM")
    q.add_argument("--base-url", default="http://127.0.0.1:8000")
    q.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    q.add_argument("--concurrency", type=int, default=64)
    q.set_defaults(func=cmd_qgen)
    dr = sub.add_parser("draft", help="draft test questions for the test papers")
    dr.add_argument("--base-url", default="http://127.0.0.1:8000")
    dr.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    dr.set_defaults(func=cmd_draft)
    rv = sub.add_parser("review", help="accept, edit or reject drafted test questions")
    rv.add_argument("--one-per-paper", action=argparse.BooleanOptionalAction, default=True)
    rv.set_defaults(func=cmd_review)
    t = sub.add_parser("train", help="fine-tune the embedding model")
    t.add_argument("--name", required=True, help="output model name, e.g. ft-both")
    t.add_argument("--base", default=BASE_MODEL)
    t.add_argument("--questions", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--citations", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--batch-size", type=int, default=64)
    t.set_defaults(func=cmd_train)
    e = sub.add_parser("embed", help="embed all papers with each model")
    e.add_argument("--models", nargs="+", default=list(DENSE))
    e.set_defaults(func=cmd_embed)
    a = sub.add_parser("ablation", help="score every search variant on the test sets")
    a.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include the cross-encoder variant (slow on CPU)",
    )
    a.add_argument("--out", default="results", help="output folder under the data dir")
    a.set_defaults(func=cmd_ablation)
    x = sub.add_parser("export", help="export ONNX models for the Java server")
    x.add_argument("--models", nargs="+", default=["base", "ft-both"])
    x.set_defaults(func=cmd_export)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
