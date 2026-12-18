"""Citation links between papers in the collection, from OpenAlex.

arXiv papers have DataCite DOIs (10.48550/arXiv.<id>), so OpenAlex can be asked for 50
papers per request by DOI. Each paper's OpenAlex id and reference list are appended to
a JSONL file (papers OpenAlex doesn't know are recorded with no id, so a rerun skips them).
"""

import json
import logging
import time
from pathlib import Path

import httpx

API = "https://api.openalex.org/works"
USER_AGENT = "paperscope/0.1"
log = logging.getLogger(__name__)


def _short(openalex_url: str) -> str:
    return openalex_url.rsplit("/", 1)[-1]


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _get(client: httpx.Client, params: dict, retries: int = 5) -> dict:
    for attempt in range(retries):
        try:
            r = client.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
            if r.status_code == 429 and attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:
            if attempt == retries - 1:
                raise
            log.warning("OpenAlex request failed (%s); retrying", e)
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_openalex(
    ids: list[str], out: Path, client: httpx.Client, batch: int = 50, delay: float = 0.2
) -> None:
    done = {r["arxiv_id"] for r in load_rows(out)}
    todo = [i for i in ids if i not in done]
    with out.open("a") as f:
        for b in range(0, len(todo), batch):
            chunk = todo[b : b + batch]
            data = _get(
                client,
                {
                    "filter": "doi:" + "|".join(f"10.48550/arXiv.{i}" for i in chunk),
                    "per-page": batch,
                    "select": "id,doi,referenced_works",
                },
            )
            found = {}
            for w in data.get("results", []):
                arxiv_id = (w.get("doi") or "").lower().split("10.48550/arxiv.")[-1]
                found[arxiv_id] = w
            for i in chunk:
                w = found.get(i.lower())
                row = {
                    "arxiv_id": i,
                    "openalex_id": _short(w["id"]) if w else None,
                    "referenced_works": [_short(r) for r in w["referenced_works"]] if w else [],
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
            if (b // batch) % 20 == 0:
                log.info("openalex: %d/%d", b + len(chunk), len(todo))
            if delay:
                time.sleep(delay)


def citation_pairs(rows: list[dict]) -> list[tuple[str, str]]:
    """(citing arXiv id, cited arXiv id) for citations between papers in the collection."""
    by_work = {r["openalex_id"]: r["arxiv_id"] for r in rows if r["openalex_id"]}
    pairs = set()
    for r in rows:
        for ref in r["referenced_works"]:
            cited = by_work.get(ref)
            if cited and cited != r["arxiv_id"]:
                pairs.add((r["arxiv_id"], cited))
    return sorted(pairs)
