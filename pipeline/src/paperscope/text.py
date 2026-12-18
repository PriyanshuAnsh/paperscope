"""How queries and papers are turned into model input. Training, evaluation, export and
the Java server all follow these two rules (bge models expect a prefix on queries only)."""

from paperscope.arxiv import Paper

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def query_text(query: str) -> str:
    return QUERY_PREFIX + query


def paper_text(paper: Paper) -> str:
    return f"{paper.title}. {paper.abstract}"
