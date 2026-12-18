"""Generate realistic search questions for papers with an LLM.

Any OpenAI-compatible server works (vLLM, kvserve). Questions go to `queries.jsonl`
as (paper_id, query) rows; every paper that got an answer, even an unusable one, is
listed in a `.done` file so a rerun only retries papers whose request failed.
"""

import asyncio
import json
import logging
import re
from pathlib import Path

import httpx

from paperscope.arxiv import Paper

log = logging.getLogger(__name__)
MAX_CHARS = 200

SYSTEM = (
    "You write search queries that a machine-learning researcher might type into a paper "
    "search engine. Write queries about the problem, method or finding, in the searcher's own "
    "words. Do not copy the title. Vary the style: a question, a short keyword phrase, a "
    "description of the need."
)


def build_prompt(paper: Paper) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Paper [{paper.id}]\nTitle: {paper.title}\nAbstract: {paper.abstract}\n\n"
            "Write 3 different search queries this paper answers, one per line, no numbering.",
        },
    ]


_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)]|q\d+[:.)])\s*", re.IGNORECASE)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _copies_title(query: str, title: str) -> bool:
    q, t = _words(query), _words(title)
    return bool(q) and len(q & t) / len(q | t) >= 0.7


def parse_questions(text: str, title: str, limit: int = 3) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        q = _PREFIX.sub("", line).strip().strip("\"'“”").strip()
        if len(q) < 8 or len(q) > MAX_CHARS or _copies_title(q, title):
            continue
        if q.lower() not in {o.lower() for o in out}:
            out.append(q)
    return out[:limit]


def load_queries(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


async def generate(
    papers: list[Paper],
    out: Path,
    client: httpx.AsyncClient,
    model: str,
    concurrency: int = 64,
    temperature: float = 0.7,
) -> dict:
    done_path = out.with_name(out.name + ".done")
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    todo = [p for p in papers if p.id not in done]
    stats = {"done": 0, "failed": 0, "queries": 0}
    sem = asyncio.Semaphore(concurrency)

    with out.open("a") as qf, done_path.open("a") as df:

        async def one(p: Paper) -> None:
            async with sem:
                try:
                    r = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": model,
                            "messages": build_prompt(p),
                            "temperature": temperature,
                            "max_tokens": 200,
                        },
                        timeout=300,
                    )
                    r.raise_for_status()
                    text = r.json()["choices"][0]["message"]["content"] or ""
                except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
                    stats["failed"] += 1
                    log.warning("question generation failed for %s: %s", p.id, e)
                    return
            qs = parse_questions(text, p.title)
            for q in qs:
                qf.write(json.dumps({"paper_id": p.id, "query": q}) + "\n")
            df.write(p.id + "\n")
            stats["done"] += 1
            stats["queries"] += len(qs)
            if stats["done"] % 500 == 0:
                qf.flush()
                df.flush()
                log.info("questions: %d/%d papers", stats["done"], len(todo))

        await asyncio.gather(*(one(p) for p in todo))
    return stats
