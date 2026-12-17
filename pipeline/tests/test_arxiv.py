import json
from pathlib import Path

import httpx

from paperscope.arxiv import Paper, fetch, months_back, parse_feed

FIXTURE = (Path(__file__).parent / "fixtures" / "arxiv_page.xml").read_text()


def test_parse_feed_strips_versions_and_whitespace():
    papers = parse_feed(FIXTURE)
    assert [p.id for p in papers] == ["2401.01234", "2401.05678"]
    first = papers[0]
    assert first.title == "Efficient Attention for Long Contexts"
    assert first.abstract == "We propose a method that scales attention."
    assert first.authors == ["Ada Lovelace", "Alan Turing"]
    assert first.categories == ["cs.LG", "cs.CL"]
    assert first.published == "2024-01-02"


def test_months_back_walks_newest_first():
    assert months_back("2026-02", 3) == ["2026-02", "2026-01", "2025-12"]


def _feed(ids: list[str]) -> str:
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{i}v1</id><published>2026-01-01T00:00:00Z</published>"
        f"<title>T {i}</title><summary>A {i}</summary><author><name>X</name></author>"
        f'<category term="cs.LG"/></entry>'
        for i in ids
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'


def _fake_arxiv(per_month: int, page_size: int, calls: list):
    """Each month has `per_month` papers with ids <yymm>.<n>, served in pages."""

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params["search_query"]
        start = int(request.url.params["start"])
        month = q.split("submittedDate:[")[1][:6]  # e.g. 202601
        calls.append((month, start))
        ids = [f"{month[2:]}.{n:05d}" for n in range(per_month)][start : start + page_size]
        return httpx.Response(200, text=_feed(ids))

    return handler


def _ids(out: Path) -> list[str]:
    return [json.loads(line)["id"] for line in out.read_text().splitlines()]


def test_fetch_collects_unique_papers_across_months(tmp_path):
    calls: list = []
    out = tmp_path / "papers.jsonl"
    client = httpx.Client(transport=httpx.MockTransport(_fake_arxiv(5, 2, calls)))
    fetch(["cs.LG"], total=8, out=out, client=client, until="2026-02", page_size=2, delay=0)
    ids = _ids(out)
    assert len(ids) == 8 and len(set(ids)) == 8
    assert ids[0].startswith("2602.")  # newest month first


def test_fetch_resumes_without_duplicates(tmp_path):
    out = tmp_path / "papers.jsonl"
    calls: list = []
    client = httpx.Client(transport=httpx.MockTransport(_fake_arxiv(5, 2, calls)))
    fetch(["cs.LG"], total=3, out=out, client=client, until="2026-02", page_size=2, delay=0)
    calls.clear()
    fetch(["cs.LG"], total=8, out=out, client=client, until="2026-02", page_size=2, delay=0)
    ids = _ids(out)
    assert len(ids) == 8 and len(set(ids)) == 8
    done_month = [c for c in calls if c[0] == "202602"]
    assert done_month, "an unfinished month is fetched again"


def test_fetch_skips_months_already_completed(tmp_path):
    out = tmp_path / "papers.jsonl"
    calls: list = []
    client = httpx.Client(transport=httpx.MockTransport(_fake_arxiv(3, 2, calls)))
    fetch(["cs.LG"], total=6, out=out, client=client, until="2026-02", page_size=2, delay=0)
    calls.clear()
    fetch(["cs.LG"], total=7, out=out, client=client, until="2026-02", page_size=2, delay=0)
    assert all(c[0] not in ("202602", "202601") for c in calls)
    assert len(_ids(out)) == 7


def test_paper_round_trips_through_json():
    p = parse_feed(FIXTURE)[0]
    assert Paper(**json.loads(json.dumps(p.__dict__))) == p


def test_fetch_caps_papers_per_month_to_spread_the_collection(tmp_path):
    out = tmp_path / "papers.jsonl"
    calls: list = []
    client = httpx.Client(transport=httpx.MockTransport(_fake_arxiv(5, 2, calls)))
    fetch(
        ["cs.LG"], total=6, out=out, client=client, until="2026-02", page_size=2, delay=0,
        per_month=2,
    )  # fmt: skip
    months = [i.split(".")[0] for i in _ids(out)]
    assert months == ["2602", "2602", "2601", "2601", "2512", "2512"]
