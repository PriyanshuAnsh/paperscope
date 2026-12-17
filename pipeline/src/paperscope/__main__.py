"""Pipeline CLI: `python -m paperscope <step> [options]`. Each step reads and writes
files under the data dir (see `paperscope.paths`), so steps can be rerun or resumed."""

import argparse
import datetime
import logging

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
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
