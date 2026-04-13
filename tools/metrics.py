from __future__ import annotations

from collections.abc import Callable


def precision_at_k(recommended_ids: list[int], relevant_ids: set[int], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top = recommended_ids[:k]
    hits = sum(1 for i in top if i in relevant_ids)
    return hits / min(k, len(top))


def recall_at_k(recommended_ids: list[int], relevant_ids: set[int], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = set(recommended_ids[:k])
    return len(top & relevant_ids) / len(relevant_ids)


def duplicate_rate_among_ids(
    paper_ids: list[int],
    duplicate_checker: Callable[[int, int], bool],
) -> float:
    if len(paper_ids) < 2:
        return 0.0
    pairs = 0
    dups = 0
    for i in range(len(paper_ids)):
        for j in range(i + 1, len(paper_ids)):
            pairs += 1
            if duplicate_checker(paper_ids[i], paper_ids[j]):
                dups += 1
    return dups / pairs if pairs else 0.0
