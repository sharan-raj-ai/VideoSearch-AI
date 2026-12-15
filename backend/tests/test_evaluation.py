from src.evaluation import first_relevant_rank, is_relevant, mrr, recall_at_k


def test_relevance_window_with_tolerance():
    assert is_relevant(41.0, [(42.0, 55.0)], tolerance=2.0)
    assert not is_relevant(39.0, [(42.0, 55.0)], tolerance=2.0)


def test_first_relevant_rank():
    assert first_relevant_rank([5.0, 50.0, 60.0], [(42.0, 55.0)], 0) == 2
    assert first_relevant_rank([5.0], [(42.0, 55.0)], 0) is None


def test_recall_and_mrr():
    ranks = [1, 3, None, 2]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 5) == 0.75
    assert abs(mrr(ranks) - (1 + 1 / 3 + 0 + 1 / 2) / 4) < 1e-9
    assert recall_at_k([], 5) == 0.0
