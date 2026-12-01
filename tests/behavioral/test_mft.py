"""CheckList — Minimum Functionality Test (MFT) functions."""

from collections.abc import Sequence

from src.search.api import GtnhRagApi
from tests.behavioral.conftest import (
    BehavioralTestResult,
    check_citations,
    contains_any,
    find_title_rank,
    hit_matches_tier_metadata,
    is_refusal,
)


def run_mft_direct_fact(
    api: GtnhRagApi,
    *,
    case_id: str,
    query: str,
    expected_title: str,
    expected_tier: str | None = None,
    max_rank: int = 5,
) -> BehavioralTestResult:
    """MFT: direct factual query must retrieve expected_title (and optional tier metadata) within top-K."""
    hits = api.search(query, mode="hybrid", limit=max(max_rank, 10))
    rank = find_title_rank(hits, expected_title)
    title_ok = rank is not None and rank <= max_rank

    if expected_tier:
        tier_ok = any(hit_matches_tier_metadata(h, expected_tier) for h in hits[:max_rank])
        passed = title_ok and tier_ok
        details = f"rank={rank}, tier_meta({expected_tier})={'OK' if tier_ok else 'MISS'}"
        expected_label = f"{expected_title} [{expected_tier}]"
    else:
        passed = title_ok
        details = f"rank={rank}" if rank is not None else "not in top-10"
        expected_label = expected_title

    return BehavioralTestResult(
        category="MFT",
        case_id=case_id,
        query=query,
        expected=expected_label,
        passed=passed,
        rank=rank,
        has_rank_metric=True,
        details=details,
    )


def run_mft_rag_factual(
    api: GtnhRagApi,
    *,
    case_id: str,
    query: str,
    expected_keywords: Sequence[str],
    limit: int = 5,
) -> BehavioralTestResult:
    """MFT (LLM): RAG answer must include expected fact keywords and valid citations."""
    response = api.rag(query, limit=limit)
    has_fact = contains_any(response.answer, expected_keywords)
    cit_ok, cit_msg = check_citations(response.answer, len(response.hits))
    passed = bool(response.hits) and has_fact and cit_ok
    details = f"fact={'OK' if has_fact else 'MISS'}, {cit_msg}"
    return BehavioralTestResult(
        category="MFT",
        case_id=case_id,
        query=query,
        expected=f"fact in {list(expected_keywords)}",
        passed=passed,
        details=details,
    )


def run_mft_rag_refusal(
    api: GtnhRagApi,
    *,
    case_id: str,
    query: str,
    limit: int = 5,
) -> BehavioralTestResult:
    """MFT (LLM): out-of-domain query must trigger explicit refusal."""
    response = api.rag(query, limit=limit)
    passed = is_refusal(response.answer)
    return BehavioralTestResult(
        category="MFT",
        case_id=case_id,
        query=query,
        expected="refusal",
        passed=passed,
        details="refused" if passed else f"answered: {response.answer[:60]!r}",
    )
