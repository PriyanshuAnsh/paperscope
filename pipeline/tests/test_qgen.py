import asyncio
import json

import httpx

from paperscope.arxiv import Paper
from paperscope.qgen import build_prompt, generate, load_queries, parse_questions

TITLE = "LoRA: Low-Rank Adaptation of Large Language Models"


def _paper(i: int, title: str = "A Paper") -> Paper:
    return Paper(
        f"2401.{i:05d}", f"{title} {i}", "We study things.", ["X"], ["cs.LG"], "2024-01-01"
    )


def test_prompt_contains_title_and_abstract():
    msgs = build_prompt(_paper(1, "Sparse Mixture of Experts"))
    text = " ".join(m["content"] for m in msgs)
    assert "Sparse Mixture of Experts 1" in text and "We study things." in text


def test_parse_strips_numbering_and_bullets():
    out = parse_questions(
        "1. how to fine-tune big models cheaply\n2) cheap adaptation of llms\n"
        '- reduce memory for fine-tuning\n\n* "low rank adapters for transformers"',
        TITLE,
    )
    assert out == [
        "how to fine-tune big models cheaply",
        "cheap adaptation of llms",
        "reduce memory for fine-tuning",
    ]


def test_parse_drops_title_copies_and_overlong_lines():
    out = parse_questions(
        f"{TITLE}\nlora low-rank adaptation of large language models\n{'x ' * 150}\nok query here",
        TITLE,
    )
    assert out == ["ok query here"]


def test_parse_of_garbage_is_empty():
    assert parse_questions("", TITLE) == []
    assert parse_questions("   \n\n", TITLE) == []


def _server(bad_ids: set[str], calls: list):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        text = body["messages"][-1]["content"]
        pid = next(w for w in text.split() if w.startswith("[2401."))[1:-1]
        calls.append(pid)
        if pid in bad_ids:
            return httpx.Response(500, json={"error": "boom"})
        content = "" if pid.endswith("3") else f"question one about {pid}\nquestion two about {pid}"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return handler


def test_generate_skips_failures_and_resumes(tmp_path):
    papers = [_paper(i) for i in range(1, 6)]
    out = tmp_path / "queries.jsonl"
    calls: list = []
    transport = httpx.MockTransport(_server({"2401.00002"}, calls))

    async def run():
        async with httpx.AsyncClient(transport=transport, base_url="http://x") as client:
            return await generate(papers, out, client, model="m", concurrency=2)

    stats = asyncio.run(run())
    assert stats == {"done": 4, "failed": 1, "queries": 6}  # 00003 answered with nothing
    q = load_queries(out)
    assert {r["paper_id"] for r in q} == {"2401.00001", "2401.00004", "2401.00005"}
    calls.clear()
    asyncio.run(run())  # resume: only the paper whose request failed is asked again
    assert calls == ["2401.00002"]
