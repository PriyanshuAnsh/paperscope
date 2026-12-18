"""Train/test split by paper, made once before any training.

Test papers are the answers of the hand-checked test set. They get no generated
questions, and every citation pair that involves one is dropped, so nothing about a
test paper reaches training. A slice of the remaining citation pairs is held out as a
second, "find what this paper cites" test.
"""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Splits:
    test_papers: list[str]
    qgen_papers: list[str]
    train_citations: list[tuple[str, str]]
    heldout_citations: list[tuple[str, str]]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> "Splits":
        d = json.loads(path.read_text())
        return cls(
            test_papers=d["test_papers"],
            qgen_papers=d["qgen_papers"],
            train_citations=[tuple(p) for p in d["train_citations"]],
            heldout_citations=[tuple(p) for p in d["heldout_citations"]],
        )


def make_splits(
    paper_ids: list[str],
    pairs: list[tuple[str, str]],
    seed: int,
    n_test_papers: int = 200,
    n_qgen: int = 20_000,
    citation_holdout: float = 0.1,
) -> Splits:
    rng = random.Random(seed)
    ids = sorted(paper_ids)
    rng.shuffle(ids)
    test = ids[:n_test_papers]
    qgen = ids[n_test_papers : n_test_papers + n_qgen]
    test_set = set(test)
    usable = sorted(p for p in pairs if p[0] not in test_set and p[1] not in test_set)
    rng.shuffle(usable)
    n_held = round(len(usable) * citation_holdout)
    return Splits(
        test_papers=sorted(test),
        qgen_papers=sorted(qgen),
        train_citations=sorted(usable[n_held:]),
        heldout_citations=sorted(usable[:n_held]),
    )
