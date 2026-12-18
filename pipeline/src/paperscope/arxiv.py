"""Fetch paper metadata (titles, abstracts) from the arXiv API.

arXiv will not page past ~30k results for one query, so the fetch walks back one
calendar month at a time, newest first. Results are appended to a JSONL file and
finished months are recorded in a cursor file, so an interrupted fetch resumes
without duplicates.
"""

import calendar
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

API = "https://export.arxiv.org/api/query"
USER_AGENT = "paperscope/0.1"
_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published: str  # YYYY-MM-DD

    def __hash__(self) -> int:
        return hash(self.id)


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_feed(xml: str) -> list[Paper]:
    root = ET.fromstring(xml)
    papers = []
    for e in root.findall("a:entry", _NS):
        raw_id = _clean(e.findtext("a:id", namespaces=_NS)).split("/abs/")[-1]
        papers.append(
            Paper(
                id=re.sub(r"v\d+$", "", raw_id),
                title=_clean(e.findtext("a:title", namespaces=_NS)),
                abstract=_clean(e.findtext("a:summary", namespaces=_NS)),
                authors=[
                    _clean(a.findtext("a:name", namespaces=_NS)) for a in e.findall("a:author", _NS)
                ],
                categories=[c.get("term", "") for c in e.findall("a:category", _NS)],
                published=_clean(e.findtext("a:published", namespaces=_NS))[:10],
            )
        )
    return papers


def months_back(until: str, n: int) -> list[str]:
    """`n` months as YYYY-MM, starting at `until` and going back in time."""
    year, month = map(int, until.split("-"))
    out = []
    for _ in range(n):
        out.append(f"{year:04d}-{month:02d}")
        year, month = (year, month - 1) if month > 1 else (year - 1, 12)
    return out


def _query(categories: list[str], month: str) -> str:
    year, mon = map(int, month.split("-"))
    last = calendar.monthrange(year, mon)[1]
    cats = " OR ".join(f"cat:{c}" for c in categories)
    return f"({cats}) AND submittedDate:[{year}{mon:02d}010000 TO {year}{mon:02d}{last}2359]"


def _get(client: httpx.Client, params: dict, retries: int = 4) -> str:
    for attempt in range(retries):
        try:
            r = client.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
            r.raise_for_status()
            return r.text
        except httpx.HTTPError as e:
            if attempt == retries - 1:
                raise
            log.warning("arXiv request failed (%s); retrying", e)
            time.sleep(10 * (attempt + 1))
    raise AssertionError("unreachable")


def load_papers(path: Path) -> list[Paper]:
    if not path.exists():
        return []
    return [Paper(**json.loads(line)) for line in path.read_text().splitlines() if line]


def fetch(
    categories: list[str],
    total: int,
    out: Path,
    client: httpx.Client,
    until: str,
    page_size: int = 1000,
    delay: float = 3.0,
    max_months: int = 120,
    per_month: int | None = None,
) -> int:
    """Append papers to `out` until it holds `total`, taking at most `per_month` from each
    month (spreads the collection over time). Returns the number of papers held."""
    cursor = out.with_name(out.name + ".cursor.json")
    done = set(json.loads(cursor.read_text())["done_months"]) if cursor.exists() else set()
    seen = {p.id for p in load_papers(out)}
    with out.open("a") as f:
        for month in months_back(until, max_months):
            if len(seen) >= total:
                break
            if month in done:
                continue
            prefix = month[2:4] + month[5:7]  # arXiv ids start with YYMM
            in_month = sum(1 for i in seen if i.startswith(prefix))
            cap = per_month if per_month is not None else total
            start = 0
            while len(seen) < total and in_month < cap:
                text = _get(
                    client,
                    {
                        "search_query": _query(categories, month),
                        "start": start,
                        "max_results": page_size,
                        "sortBy": "submittedDate",
                        "sortOrder": "descending",
                    },
                )
                page = parse_feed(text)
                for p in page:
                    if p.id not in seen and len(seen) < total and in_month < cap:
                        seen.add(p.id)
                        in_month += 1
                        f.write(json.dumps(asdict(p)) + "\n")
                f.flush()
                start += page_size
                if delay:
                    time.sleep(delay)
                month_full = per_month is not None and in_month >= per_month
                if len(page) < page_size or month_full:
                    done.add(month)
                    cursor.write_text(json.dumps({"done_months": sorted(done)}))
                    log.info("month %s done; %d papers", month, len(seen))
                    break
    return len(seen)
