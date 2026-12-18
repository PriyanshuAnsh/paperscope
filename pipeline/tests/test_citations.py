import json

import httpx

from paperscope.citations import citation_pairs, fetch_openalex, load_rows

# OpenAlex work ids for papers in a toy collection, plus one outside it (W9).
WORKS = {
    "2401.00001": ("W1", ["W2", "W9"]),
    "2401.00002": ("W2", ["W1", "W2"]),  # cites itself: dropped
    "2401.00003": ("W3", []),
}


def _fake_openalex(calls: list):
    def handler(request: httpx.Request) -> httpx.Response:
        flt = request.url.params["filter"]
        dois = flt.removeprefix("doi:").split("|")
        calls.append(len(dois))
        results = []
        for doi in dois:
            arxiv_id = doi.lower().removeprefix("10.48550/arxiv.")
            if arxiv_id in WORKS:  # unknown ids are simply absent, as in OpenAlex
                wid, refs = WORKS[arxiv_id]
                results.append(
                    {
                        "id": f"https://openalex.org/{wid}",
                        "doi": f"https://doi.org/10.48550/arxiv.{arxiv_id}",
                        "referenced_works": [f"https://openalex.org/{r}" for r in refs],
                    }
                )
        return httpx.Response(200, json={"results": results})

    return handler


def test_fetch_records_every_id_and_resumes(tmp_path):
    out = tmp_path / "openalex.jsonl"
    calls: list = []
    client = httpx.Client(transport=httpx.MockTransport(_fake_openalex(calls)))
    ids = ["2401.00001", "2401.00002", "2401.00003", "2401.09999"]
    fetch_openalex(ids[:2], out, client, batch=2, delay=0)
    fetch_openalex(ids, out, client, batch=2, delay=0)
    rows = load_rows(out)
    assert sorted(r["arxiv_id"] for r in rows) == sorted(ids)  # missing ones recorded too
    assert calls == [2, 2]  # the second run only asked for the two new ids
    missing = next(r for r in rows if r["arxiv_id"] == "2401.09999")
    assert missing["openalex_id"] is None


def test_citation_pairs_keep_in_collection_targets_without_self_citations(tmp_path):
    out = tmp_path / "openalex.jsonl"
    client = httpx.Client(transport=httpx.MockTransport(_fake_openalex([])))
    fetch_openalex(list(WORKS), out, client, batch=50, delay=0)
    pairs = citation_pairs(load_rows(out))
    assert sorted(pairs) == [("2401.00001", "2401.00002"), ("2401.00002", "2401.00001")]


def test_rows_are_json_lines(tmp_path):
    out = tmp_path / "openalex.jsonl"
    client = httpx.Client(transport=httpx.MockTransport(_fake_openalex([])))
    fetch_openalex(["2401.00001"], out, client, batch=50, delay=0)
    row = json.loads(out.read_text().splitlines()[0])
    assert row == {"arxiv_id": "2401.00001", "openalex_id": "W1", "referenced_works": ["W2", "W9"]}
