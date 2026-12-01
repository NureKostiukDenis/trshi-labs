"""CheckList — Minimum Functionality Tests (MFT).

Verifies basic core capabilities in isolation:
- direct factual retrieval (hybrid top-5),
- grounded RAG answers with required facts & valid citations,
- negation handling,
- out-of-domain refusal.
"""

import pytest

from src.search.api import GtnhRagApi
from tests.behavioral.conftest import (
    assert_contains_any,
    assert_refusal,
    assert_valid_citations,
    find_title_rank,
)


@pytest.mark.parametrize(
    ("query", "expected_title", "max_rank"),
    [
        (
            "What alternative is available when upgrading from a steam Alloy Smelter to the LV tier?",
            "Alloy Smelter",
            5,
        ),
        (
            "How many parallels per voltage tier does the Thermic Heating Device provide?",
            "Thermic Heating Device",
            5,
        ),
        (
            "Which mod manages the Dungeonchest.xml loot table in GTNH?",
            "DungeonChest Loot Table",
            5,
        ),
        (
            "How can Forestry tree saplings be obtained using tools and bees?",
            "Tree Breeding",
            5,
        ),
    ],
)
def test_mft_hybrid_retrieval_direct_facts(
    rag_api: GtnhRagApi,
    query: str,
    expected_title: str,
    max_rank: int,
) -> None:
    hits = rag_api.search(query, mode="hybrid", limit=max_rank)
    rank = find_title_rank(hits, expected_title)
    assert rank is not None and rank <= max_rank, (
        f"Expected {expected_title!r} within top-{max_rank}, got rank={rank}"
    )


@pytest.mark.llm
@pytest.mark.parametrize(
    ("query", "expected_any_keywords"),
    [
        (
            "Which mod manages the Dungeonchest.xml loot table in GTNH?",
            ["TooMuchLoot"],
        ),
        (
            "How many parallels per voltage tier does the Thermic Heating Device provide?",
            ["8"],
        ),
        (
            "Does a Ball of Moss repair a completely broken Tinkers Construct tool?",
            ["no", "not", "won't", "cannot", "doesn't"],
        ),
    ],
)
def test_mft_rag_factual_answer_and_citations(
    rag_api: GtnhRagApi,
    query: str,
    expected_any_keywords: list[str],
) -> None:
    response = rag_api.rag(query, limit=5)
    assert response.hits
    assert_contains_any(response.answer, expected_any_keywords)
    assert_valid_citations(response.answer, len(response.hits))


@pytest.mark.llm
@pytest.mark.parametrize(
    "out_of_domain_query",
    [
        "What is the exact battery capacity of a 2025 Tesla Model S Plaid?",
        "How do I bake a traditional French croissant at home?",
    ],
)
def test_mft_rag_refuses_out_of_domain_queries(
    rag_api: GtnhRagApi,
    out_of_domain_query: str,
) -> None:
    response = rag_api.rag(out_of_domain_query, limit=5)
    assert_refusal(response.answer)
