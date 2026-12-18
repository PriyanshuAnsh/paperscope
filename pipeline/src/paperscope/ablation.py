"""The ablation: score every search variant on the same test sets.

A variant is any `search(query, k) -> ranked ids`. Tests are lists of
{"query", "relevant_ids"}: the hand-checked set (the headline) and held-out citations
("find what this paper cites", queried by the citing paper's title).
"""

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from paperscope.metrics import mrr_at_k, ndcg_at_k, recall_at_k

Search = Callable[[str, int], list[str]]
METRICS = ("recall@10", "mrr@10", "ndcg@10")


def evaluate(variants: dict[str, Search], tests: dict[str, list[dict]], k: int = 10) -> list[dict]:
    rows = []
    for test_name, cases in tests.items():
        for name, search in variants.items():
            totals = dict.fromkeys(METRICS, 0.0)
            for case in cases:
                ranked = search(case["query"], max(k, 50))
                relevant = set(case["relevant_ids"])
                totals["recall@10"] += recall_at_k(ranked, relevant, k)
                totals["mrr@10"] += mrr_at_k(ranked, relevant, k)
                totals["ndcg@10"] += ndcg_at_k(ranked, relevant, k)
            n = max(len(cases), 1)
            rows.append(
                {"variant": name, "test": test_name, "n": len(cases)}
                | {m: round(v / n, 4) for m, v in totals.items()}
            )
    return rows


def citation_tests(pairs: list[tuple[str, str]], titles: dict[str, str]) -> list[dict]:
    cited: dict[str, list[str]] = defaultdict(list)
    for a, b in pairs:
        cited[a].append(b)
    return [{"query": titles[a], "relevant_ids": sorted(bs)} for a, bs in sorted(cited.items())]


def unseen_citing(
    held: list[tuple[str, str]], train: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Held-out pairs whose citing paper never appears as a training query.

    Held-out links are sampled per pair, so a citing paper's title is often a training query for
    its other references; this subset is the strict test."""
    anchors = {a for a, _ in train}
    return [(a, b) for a, b in held if a not in anchors]


def write_report(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation.json").write_text(json.dumps(rows, indent=2))
    lines = []
    for test in dict.fromkeys(r["test"] for r in rows):
        sub = [r for r in rows if r["test"] == test]
        lines += [
            f"### {test} ({sub[0]['n']} queries)",
            "",
            "| variant | " + " | ".join(METRICS) + " |",
        ]
        lines.append("|---" * (len(METRICS) + 1) + "|")
        lines += [
            f"| {r['variant']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |" for r in sub
        ]
        lines.append("")
    (out / "ablation.md").write_text("\n".join(lines))

    tests = list(dict.fromkeys(r["test"] for r in rows))
    fig, axes = plt.subplots(1, len(tests), figsize=(6.5 * len(tests), 4.2), squeeze=False)
    for ax, test in zip(axes[0], tests, strict=True):
        sub = [r for r in rows if r["test"] == test][::-1]  # first variant on top
        y = range(len(sub))
        for off, metric, color in ((0.2, "recall@10", "#257de0"), (-0.2, "ndcg@10", "#f47230")):
            vals = [r[metric] for r in sub]
            ax.barh([i + off for i in y], vals, height=0.38, color=color, label=metric)
            for i, v in zip(y, vals, strict=True):
                ax.text(v + 0.01, i + off, f"{v:.2f}", va="center", fontsize=8, color="#191919")
        ax.set_yticks(list(y), [r["variant"] for r in sub])
        ax.set_xlim(0, 1.08)
        ax.set_title(f"{test} ({sub[0]['n']} queries)", loc="left", fontsize=11)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "ablation.png", dpi=150, facecolor="white")
    plt.close(fig)
