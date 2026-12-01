"""CheckList — Directional Expectation Tests (DIR).

Verifies that meaningful input changes produce predictable directional changes
in retrieval ranking, metadata filtering, or LLM grounding behavior.
"""

import pytest
from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.search.api import GtnhRagApi
from tests.behavioral.conftest import (
    assert_refusal,
    find_title_rank,
    top_k_overlap_ratio,
)
from tests.behavioral.perturbations import QueryPerturber, TierSwapPerturbation


@pytest.mark.parametrize(
    ("query_a", "target_a", "query_b", "target_b"),
    [
        (
            "How does the Active Transformer handle excess power?",
            "Active Transformer",
            "How does the Alloy Blast Smelter handle input separation?",
            "Alloy Blast Smelter",
        ),
        (
            "How to obtain Forestry tree saplings?",
            "Tree Breeding",
            "Which mod manages the Dungeonchest.xml loot table?",
            "DungeonChest Loot Table",
        ),
    ],
)
def test_dir_entity_swap_shifts_retrieval_target(
    rag_api: GtnhRagApi,
    query_a: str,
    target_a: str,
    query_b: str,
    target_b: str,
) -> None:
    hits_a = rag_api.search(query_a, mode="hybrid", limit=5)
    hits_b = rag_api.search(query_b, mode="hybrid", limit=5)

    rank_a_in_a = find_title_rank(hits_a, target_a)
    rank_b_in_a = find_title_rank(hits_a, target_b)
    rank_b_in_b = find_title_rank(hits_b, target_b)
    rank_a_in_b = find_title_rank(hits_b, target_a)

    assert rank_a_in_a is not None
    assert rank_b_in_b is not None
    assert rank_b_in_a is None or rank_a_in_a < rank_b_in_a
    assert rank_a_in_b is None or rank_b_in_b < rank_a_in_b


@pytest.mark.parametrize(
    ("query", "target_tier"),
    [
        ("What machines are available in Steam Age?", "IV"),
        ("How to generate power in LV tier?", "UHV"),
        ("Which multiblocks should I build in MV tier?", "UV"),
    ],
)
def test_dir_tier_swap_perturbation_changes_retrieval(
    rag_api: GtnhRagApi,
    query: str,
    target_tier: str,
) -> None:
    """DIR: swapping progression tier via TierSwapPerturbation must shift retrieved top-5 results."""
    tier_perturber = QueryPerturber([TierSwapPerturbation(target_tier=target_tier)])
    swapped_query = tier_perturber.apply(query, names=["tier_swap"])
    assert swapped_query != query
    assert target_tier in swapped_query

    orig_hits = rag_api.search(query, mode="hybrid", limit=5)
    swapped_hits = rag_api.search(swapped_query, mode="hybrid", limit=5)

    assert orig_hits and swapped_hits
    # Swapping to a distant voltage tier must meaningfully change the top-5 set
    assert top_k_overlap_ratio(orig_hits, swapped_hits, k=5) < 1.0


@pytest.mark.parametrize("source", ["wiki", "quest"])
def test_dir_source_filter_restricts_all_results(
    rag_api: GtnhRagApi,
    source: str,
) -> None:
    query_filter = Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
    hits = rag_api.search(
        "Alloy Smelter",
        mode="hybrid",
        limit=5,
        query_filter=query_filter,
    )
    assert hits, f"Expected non-empty hits for source={source!r}"
    assert all((h.payload or {}).get("source") == source for h in hits)


@pytest.mark.parametrize(
    "question",
    [
        "How many parallels per voltage tier does the Thermic Heating Device provide?",
        "Which mod manages the Dungeonchest.xml loot table in GTNH?",
    ],
)
def test_dir_removing_context_forces_refusal(
    rag_api: GtnhRagApi,
    question: str,
) -> None:
    """Directional check: stripping all context must force refusal instead of parametric recall."""
    answer = rag_api.llm_api.run(question, [])
    assert_refusal(answer)
