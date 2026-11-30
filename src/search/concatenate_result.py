from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ConcatenateResultsProtocol(Protocol):
    """Protocol for fusing multiple ranked search result lists into one."""

    def concatenate(
        self,
        result_lists: Sequence[Sequence[Any]],
        *,
        limit: int | None = None,
    ) -> list[Any]: ...


class RRF:
    """Reciprocal Rank Fusion (RRF) combiner for ranked search results."""

    def __init__(self, k: int = 60) -> None:
        self.k = k

    def concatenate(
        self,
        result_lists: Sequence[Sequence[Any]],
        *,
        limit: int | None = None,
    ) -> list[Any]:
        """Combine ranked hit lists using score(d) = sum(1 / (k + rank))."""
        scores: dict[Any, float] = {}
        items: dict[Any, Any] = {}

        for hits in result_lists:
            for rank, hit in enumerate(hits, start=1):
                hit_id = hit.id
                scores[hit_id] = scores.get(hit_id, 0.0) + 1.0 / (self.k + rank)
                items.setdefault(hit_id, hit)

        ranked_ids = sorted(scores, key=lambda hid: scores[hid], reverse=True)
        if limit is not None:
            ranked_ids = ranked_ids[:limit]

        fused: list[Any] = []
        for hid in ranked_ids:
            hit = items[hid]
            fused_score = scores[hid]
            if hasattr(hit, "model_copy"):
                fused.append(hit.model_copy(update={"score": fused_score}))
            else:
                fused.append(hit)
        return fused
