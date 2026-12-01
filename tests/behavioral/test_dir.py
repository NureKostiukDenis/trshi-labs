"""CheckList — Directional Expectation Test (DIR) functions."""

from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.search.api import GtnhRagApi
from tests.behavioral.conftest import (
    BehavioralTestResult,
    find_tier_metadata_rank,
    find_title_rank,
    hit_matches_tier_metadata,
    is_refusal,
    top_k_overlap_ratio,
)
from tests.behavioral.perturbations import PerturbationProtocol


def run_dir_tier_swap(
    api: GtnhRagApi,
    *,
    case_id: str,
    base_query: str,
    swapped_query: str,
    target_tier: str,
    limit: int = 5,
) -> BehavioralTestResult:
    """DIR: swapping tier must shift top-K results AND return hits whose metadata matches target_tier."""
    orig_hits = api.search(base_query, mode="hybrid", limit=max(limit, 10))
    swapped_hits = api.search(swapped_query, mode="hybrid", limit=max(limit, 10))
    overlap = top_k_overlap_ratio(orig_hits, swapped_hits, k=limit)

    top_swapped = swapped_hits[:limit]
    tier_rank = find_tier_metadata_rank(swapped_hits, target_tier)
    meta_matches = sum(1 for h in top_swapped if hit_matches_tier_metadata(h, target_tier))

    passed = (
        bool(orig_hits)
        and bool(top_swapped)
        and overlap < 1.0
        and tier_rank is not None
        and tier_rank <= limit
    )
    details = f"tier->{target_tier}, meta={meta_matches}/{len(top_swapped)}, overlap={overlap:.2f}"
    return BehavioralTestResult(
        category="DIR",
        case_id=case_id,
        query=base_query,
        perturbed_query=swapped_query,
        expected=f"tier meta={target_tier}",
        passed=passed,
        rank=tier_rank,
        has_rank_metric=True,
        details=details,
    )


def run_dir_entity_swap(
    api: GtnhRagApi,
    *,
    case_id: str,
    query: str,
    target_a: str,
    target_b: str,
    perturbation: PerturbationProtocol,
    limit: int = 5,
) -> BehavioralTestResult:
    """DIR: applying a word/entity swap perturbation must flip which document ranks higher."""
    swapped_query = perturbation.apply(query)
    hits_a = api.search(query, mode="hybrid", limit=max(limit, 10))
    hits_b = api.search(swapped_query, mode="hybrid", limit=max(limit, 10))

    rank_a_in_a = find_title_rank(hits_a, target_a)
    rank_b_in_a = find_title_rank(hits_a, target_b)
    rank_b_in_b = find_title_rank(hits_b, target_b)
    rank_a_in_b = find_title_rank(hits_b, target_a)

    passed = (
        swapped_query != query
        and rank_a_in_a is not None
        and rank_a_in_a <= limit
        and rank_b_in_b is not None
        and rank_b_in_b <= limit
        and (rank_b_in_a is None or rank_a_in_a < rank_b_in_a)
        and (rank_a_in_b is None or rank_b_in_b < rank_a_in_b)
    )
    details = f"A_rank={rank_a_in_a}, B_rank={rank_b_in_b}"
    return BehavioralTestResult(
        category="DIR",
        case_id=case_id,
        query=query,
        perturbed_query=swapped_query,
        expected=target_b,
        passed=passed,
        rank=rank_b_in_b,
        has_rank_metric=True,
        details=details,
    )


def run_dir_source_filter(
    api: GtnhRagApi,
    *,
    case_id: str,
    query: str,
    source: str,
    limit: int = 5,
) -> BehavioralTestResult:
    """DIR: applying a source filter ('wiki' or 'quest') must restrict 100% of hits."""
    query_filter = Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
    hits = api.search(query, mode="hybrid", limit=limit, query_filter=query_filter)
    matching = sum(1 for h in hits if (h.payload or {}).get("source") == source)
    passed = bool(hits) and matching == len(hits)
    return BehavioralTestResult(
        category="DIR",
        case_id=case_id,
        query=f"{query} [source={source}]",
        expected=f"all {source}",
        passed=passed,
        details=f"{matching}/{len(hits)} {source}",
    )


def run_dir_remove_context_refusal(
    api: GtnhRagApi,
    *,
    case_id: str,
    query: str,
) -> BehavioralTestResult:
    """DIR: removing all retrieved context must force refusal instead of parametric recall."""
    answer = api.llm_api.run(query, [])
    passed = is_refusal(answer)
    return BehavioralTestResult(
        category="DIR",
        case_id=case_id,
        query=query,
        expected="refusal (empty ctx)",
        passed=passed,
        details="refused" if passed else "hallucinated without context",
    )
