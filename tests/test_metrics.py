from tools.metrics import precision_at_k, recall_at_k


def test_precision_at_k() -> None:
    assert precision_at_k([1, 3, 2, 4], {1, 3}, k=2) == 1.0
    assert precision_at_k([1, 2, 3, 4], {9}, k=2) == 0.0


def test_recall_at_k() -> None:
    assert recall_at_k([1, 2, 3], {1, 2, 9}, k=2) == 2 / 3
