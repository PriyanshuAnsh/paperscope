import random

from paperscope.splits import Splits, make_splits

IDS = [f"p{i}" for i in range(1000)]
_rng = random.Random(1)
PAIRS = sorted(
    {(a, b) for a, b in ((_rng.choice(IDS), _rng.choice(IDS)) for _ in range(3000)) if a != b}
)


def _splits(seed=0) -> Splits:
    return make_splits(IDS, PAIRS, seed=seed, n_test_papers=50, n_qgen=300, citation_holdout=0.1)


def test_question_papers_never_include_test_papers():
    s = _splits()
    assert len(s.test_papers) == 50 and len(s.qgen_papers) == 300
    assert not set(s.qgen_papers) & set(s.test_papers)


def test_no_citation_pair_touches_a_test_paper():
    s = _splits()
    test = set(s.test_papers)
    for a, b in s.train_citations + s.heldout_citations:
        assert a not in test and b not in test


def test_heldout_is_about_ten_percent_and_disjoint_from_train():
    s = _splits()
    total = len(s.train_citations) + len(s.heldout_citations)
    assert 0.08 < len(s.heldout_citations) / total < 0.12
    assert not set(s.train_citations) & set(s.heldout_citations)


def test_splits_are_deterministic_for_a_seed():
    assert _splits(seed=3) == _splits(seed=3)
    assert _splits(seed=3).test_papers != _splits(seed=4).test_papers


def test_splits_round_trip_through_json(tmp_path):
    s = _splits()
    path = tmp_path / "splits.json"
    s.save(path)
    assert Splits.load(path) == s
