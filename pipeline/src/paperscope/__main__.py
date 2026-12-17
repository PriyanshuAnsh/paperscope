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
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
