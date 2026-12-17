"""The hand-checked test set: LLM-drafted questions that a person accepts, edits or rejects.

Each accepted question's answer is the paper it was drafted from. Decisions are logged
as they are made, so a review can stop (q) and continue later where it left off.
"""

import json
import textwrap
from collections.abc import Callable
from pathlib import Path

from paperscope.arxiv import Paper

HELP = "[a]ccept  [e]dit  [r]eject  [q]uit"


def _key(row: dict) -> str:
    return f"{row['paper_id']}\t{row['query']}"


def review(
    draft: list[dict],
    papers: dict[str, Paper],
    out: Path,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> None:
    log_path = out.with_name(out.name + ".decided")
    decided = set(log_path.read_text().splitlines()) if log_path.exists() else set()
    todo = [r for r in draft if _key(r) not in decided]
    with out.open("a") as f, log_path.open("a") as log:
        for n, row in enumerate(todo, 1):
            p = papers[row["paper_id"]]
            print_fn(
                f"\n[{n}/{len(todo)}] {p.title}\n"
                + textwrap.fill(p.abstract, 100)
                + f"\n\n  question: {row['query']}\n  {HELP}"
            )
            while (choice := input_fn("> ").strip().lower()) not in ("a", "e", "r", "q"):
                print_fn(HELP)
            if choice == "q":
                return
            query = row["query"]
            if choice == "e":
                query = input_fn("new wording> ").strip() or query
            if choice in ("a", "e"):
                f.write(json.dumps({"query": query, "relevant_ids": [p.id]}) + "\n")
                f.flush()
            log.write(_key(row) + "\n")
            log.flush()


def load_testset(path: Path, papers: dict[str, Paper]) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    for r in rows:
        unknown = [i for i in r["relevant_ids"] if i not in papers]
        if unknown:
            raise ValueError(f"test question {r['query']!r} names unknown papers {unknown}")
    return rows
