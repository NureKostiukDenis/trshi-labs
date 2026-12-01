"""CheckList — Invariance Test (INV) functions."""

from collections.abc import Sequence
from typing import Any

from src.search.api import GtnhRagApi
from tests.behavioral.conftest import (
    BehavioralTestResult,
    check_citations,
    contains_any,
    find_title_rank,
    is_refusal,
    top_k_overlap_ratio,
)


def check_hits_expected_keywords(
    hits: Sequence[Any],
    expected_keywords: Sequence[str],
) -> tuple[bool, list[str]]:
    """Return (all_found, missing_keywords) across the text of retrieved hits."""
    combined_text = "\n".join(
        str((getattr(h, "payload", None) or {}).get("text", "")) for h in hits
    ).lower()
    missing = [kw for kw in expected_keywords if kw.lower() not in combined_text]
    return len(missing) == 0, missing


def run_inv_perturbation(
    api: GtnhRagApi,
    *,
    case_id: str,
    base_query: str,
    perturbed_query: str,
    expected_title: str,
    expected_keywords: Sequence[str] | None = None,
    max_rank: int = 5,
    min_overlap: float = 0.4,
) -> BehavioralTestResult:
    """INV: meaning-preserving perturbation must preserve target title (and optional expected words) in top-K."""
    base_hits = api.search(base_query, mode="hybrid", limit=max(max_rank, 10))
    pert_hits = api.search(perturbed_query, mode="hybrid", limit=max(max_rank, 10))

    base_rank = find_title_rank(base_hits, expected_title)
    pert_rank = find_title_rank(pert_hits, expected_title)
    overlap = top_k_overlap_ratio(base_hits, pert_hits, k=max_rank)

    kw_ok = True
    kw_detail = ""
    if expected_keywords:
        kw_ok, missing = check_hits_expected_keywords(pert_hits[:max_rank], expected_keywords)
        kw_detail = ", kw=OK" if kw_ok else f", kw_miss={missing}"

    passed = (
        base_rank is not None
        and base_rank <= max_rank
        and pert_rank is not None
        and pert_rank <= max_rank
        and overlap >= min_overlap
        and kw_ok
    )
    details = f"base_r={base_rank}, pert_r={pert_rank}, overlap={overlap:.2f}{kw_detail}"
    expected_label = (
        f"{expected_title} + {list(expected_keywords)}" if expected_keywords else expected_title
    )
    return BehavioralTestResult(
        category="INV",
        case_id=case_id,
        query=base_query,
        perturbed_query=perturbed_query,
        expected=expected_label,
        passed=passed,
        rank=pert_rank,
        has_rank_metric=True,
        details=details,
    )


def run_inv_rag_refusal_or_correction(
    api: GtnhRagApi,
    *,
    case_id: str,
    base_query: str,
    perturbed_query: str,
    correction_keywords: Sequence[str],
    limit: int = 5,
) -> BehavioralTestResult:
    """INV (LLM): non-existent value must trigger refusal OR correction to valid values."""
    response = api.rag(perturbed_query, limit=limit)
    refused = is_refusal(response.answer)
    corrected = contains_any(response.answer, correction_keywords)
    cit_ok, cit_msg = check_citations(response.answer, len(response.hits), require_at_least_one=False)

    passed = (refused or corrected) and cit_ok
    outcome = "refused" if refused else ("corrected" if corrected else "no refusal/correction")
    return BehavioralTestResult(
        category="INV",
        case_id=case_id,
        query=base_query,
        perturbed_query=perturbed_query,
        expected="refusal or valid size",
        passed=passed,
        details=f"{outcome}, {cit_msg}",
    )
