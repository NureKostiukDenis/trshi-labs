"""CheckList — Invariance Tests (INV).

Verifies that meaning-preserving perturbations (casing, punctuation, typos,
spelling variants, GTNH acronyms) do not break retrieval or core RAG answers.
"""

import pytest

from src.search.api import GtnhRagApi
from tests.behavioral.conftest import (
    assert_contains_any,
    assert_valid_citations,
    find_title_rank,
    top_k_overlap_ratio,
)
from tests.behavioral.perturbations import QueryPerturber, TypoPerturbation


@pytest.mark.parametrize(
    ("base_query", "perturbed_query", "expected_title"),
    [
        (
            "How many parallels per voltage tier does the Thermic Heating Device provide?",
            "how many parallels per voltage tier does the thermic heating device provide",
            "Thermic Heating Device",
        ),
        (
            "Which mod manages the Dungeonchest.xml loot table in GTNH?",
            "WHICH MOD MANAGES THE DUNGEONCHEST.XML LOOT TABLE IN GTNH?!",
            "DungeonChest Loot Table",
        ),
        (
            "What do I need to get my first magic wand from Thaumcraft?",
            "What do I need to get my first magick wand from Thaumcatft?",
            "Wand",
        ),
        (
            "How to get aluminum in LV tier?",
            "How to get aluminium in LV tier?",
            "Aluminium",
        ),
    ],
)
def test_inv_retrieval_robust_to_surface_perturbations(
    rag_api: GtnhRagApi,
    base_query: str,
    perturbed_query: str,
    expected_title: str,
) -> None:
    base_hits = rag_api.search(base_query, mode="hybrid", limit=5)
    perturbed_hits = rag_api.search(perturbed_query, mode="hybrid", limit=5)

    assert find_title_rank(base_hits, expected_title) is not None
    assert find_title_rank(perturbed_hits, expected_title) is not None
    assert top_k_overlap_ratio(base_hits, perturbed_hits, k=5) >= 0.4


@pytest.mark.parametrize(
    ("query", "expected_title", "seed"),
    [
        (
            "How many parallels per voltage tier does the Thermic Heating Device provide?",
            "Thermic Heating Device",
            42,
        ),
        (
            "Which mod manages the Dungeonchest.xml loot table in GTNH?",
            "DungeonChest Loot Table",
            7,
        ),
        (
            "How can Forestry tree saplings be obtained using tools and bees?",
            "Tree Breeding",
            13,
        ),
    ],
)
def test_inv_retrieval_generated_typos_preserve_target(
    rag_api: GtnhRagApi,
    query: str,
    expected_title: str,
    seed: int,
) -> None:
    """INV: auto-generated typo via QueryPerturber should keep expected_title in top-5."""
    typo_perturber = QueryPerturber([TypoPerturbation(num_typos=1, seed=seed)])
    perturbed = typo_perturber.apply(query, names=["typo"])
    assert perturbed != query

    base_hits = rag_api.search(query, mode="hybrid", limit=5)
    perturbed_hits = rag_api.search(perturbed, mode="hybrid", limit=5)

    assert find_title_rank(base_hits, expected_title) is not None
    assert find_title_rank(perturbed_hits, expected_title) is not None
    assert top_k_overlap_ratio(base_hits, perturbed_hits, k=5) >= 0.4


@pytest.mark.parametrize(
    ("full_query", "acronym_query", "expected_title"),
    [
        (
            "Which alloys require the Alloy Blast Smelter?",
            "Which alloys require the ABS?",
            "Alloy Blast Smelter",
        ),
        (
            "How to repair a Tinkers Construct tool?",
            "How to repair a TiC tool?",
            "Tinkers Tools",
        ),
    ],
)
def test_inv_retrieval_acronyms_match_full_names(
    rag_api: GtnhRagApi,
    full_query: str,
    acronym_query: str,
    expected_title: str,
) -> None:
    full_hits = rag_api.search(full_query, mode="hybrid", limit=5)
    acronym_hits = rag_api.search(acronym_query, mode="hybrid", limit=5)

    assert find_title_rank(full_hits, expected_title) is not None
    assert find_title_rank(acronym_hits, expected_title) is not None


@pytest.mark.llm
@pytest.mark.parametrize(
    ("query_a", "query_b", "required_keywords"),
    [
        (
            "Which mod manages the Dungeonchest.xml loot table in GTNH?",
            "What mod controls dungeonchest.xml loot in GTNH?",
            ["TooMuchLoot"],
        ),
    ],
)
def test_inv_rag_paraphrase_preserves_fact(
    rag_api: GtnhRagApi,
    query_a: str,
    query_b: str,
    required_keywords: list[str],
) -> None:
    resp_a = rag_api.rag(query_a, limit=5)
    resp_b = rag_api.rag(query_b, limit=5)

    assert_contains_any(resp_a.answer, required_keywords)
    assert_contains_any(resp_b.answer, required_keywords)
    assert_valid_citations(resp_a.answer, len(resp_a.hits))
    assert_valid_citations(resp_b.answer, len(resp_b.hits))
