import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from src.config import load_config
from src.index.sentece_indexig import load_model
from src.llm.api import LlmApi
from src.search.api import GtnhRagApi
from src.search.persistentdb.postgress import PostgresDB
from src.search.vector.qdrant import QdrantClient

REFUSAL_MARKERS: tuple[str, ...] = (
    "insufficient",
    "not enough",
    "cannot answer",
    "can't answer",
    "does not contain",
    "do not contain",
    "no information",
    "not provided",
    "not mentioned",
    "недостатньо",
    "немає інформації",
    "не містить",
    "не можу відповісти",
)


@dataclass(frozen=True)
class BehavioralTestResult:
    """Uniform result returned by every CheckList test function (MFT / INV / DIR)."""

    category: Literal["MFT", "INV", "DIR"]
    case_id: str
    query: str
    expected: str
    passed: bool
    perturbed_query: str | None = None
    rank: int | None = None
    has_rank_metric: bool = False
    details: str = ""

    @property
    def hit_at_5(self) -> bool:
        return self.rank is not None and self.rank <= 5

    def to_record(self) -> dict[str, Any]:
        """Serialize to a JSONL record containing every column shown in the report table."""
        return {
            "category": self.category,
            "case_id": self.case_id,
            "query": self.query,
            "perturbed_query": self.perturbed_query,
            "expected": self.expected,
            "rank": self.rank,
            "r_at_5": self.hit_at_5 if self.has_rank_metric else None,
            "has_rank_metric": self.has_rank_metric,
            "status": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "details": self.details,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "BehavioralTestResult":
        """Deserialize a BehavioralTestResult from a JSONL record."""
        return cls(
            category=record["category"],
            case_id=str(record["case_id"]),
            query=str(record["query"]),
            perturbed_query=str(record["perturbed_query"]) if record.get("perturbed_query") is not None else None,
            expected=str(record["expected"]),
            passed=bool(record["passed"]),
            rank=int(record["rank"]) if record.get("rank") is not None else None,
            has_rank_metric=bool(record.get("has_rank_metric", False)),
            details=str(record.get("details", "")),
        )


def build_rag_api() -> GtnhRagApi:
    """Build a configured GtnhRagApi instance for behavioral evaluation."""
    cfg = load_config()
    model = load_model(cfg.index.model_name, device=cfg.index.device)
    vector_store = QdrantClient(cfg.qdrant)
    persistent_db = PostgresDB(cfg.db)
    return GtnhRagApi(
        vector_store=vector_store,
        persistent_db=persistent_db,
        embedding_model=model,
        llm_api=LlmApi(max_chunks=5),
        default_search_config=cfg.search,
        normalize_embeddings=cfg.index.normalize_embeddings,
    )


def hit_titles(hits: Sequence[Any]) -> list[str]:
    """Extract normalized titles from retrieved Qdrant/DB hits."""
    return [str((getattr(h, "payload", None) or {}).get("title", "")).strip() for h in hits]


def hit_ids(hits: Sequence[Any]) -> list[Any]:
    """Extract hit IDs from retrieved results."""
    return [getattr(h, "id", None) for h in hits]


def find_title_rank(hits: Sequence[Any], expected_title: str) -> int | None:
    """Return 1-based rank of the first hit matching expected_title (case-insensitive)."""
    target = expected_title.strip().lower()
    for idx, title in enumerate(hit_titles(hits), start=1):
        if title.lower() == target or target in title.lower():
            return idx
    return None


def hit_matches_tier_metadata(hit: Any, target_tier: str) -> bool:
    """Check whether a hit's metadata (tier, categories, chapter, title) matches target_tier."""
    payload = getattr(hit, "payload", None) or {}
    tier_clean = target_tier.strip()
    if not tier_clean:
        return False

    # Boundary-aware regex so 'IV' matches 'IV' and 'Tier5IV' but not 'UIV' or 'five'
    pattern = re.compile(rf"(?<![A-Za-z]){re.escape(tier_clean)}(?![A-Za-z])", re.IGNORECASE)

    meta_values: list[str] = []
    for key in ("tier", "chapter", "title"):
        val = payload.get(key)
        if val:
            meta_values.append(str(val))
    categories = payload.get("categories")
    if isinstance(categories, list):
        meta_values.extend(str(c) for c in categories if c)

    return any(pattern.search(v) for v in meta_values)


def find_tier_metadata_rank(hits: Sequence[Any], target_tier: str) -> int | None:
    """Return 1-based rank of the first hit whose metadata matches target_tier."""
    for idx, hit in enumerate(hits, start=1):
        if hit_matches_tier_metadata(hit, target_tier):
            return idx
    return None


def top_k_overlap_ratio(hits_a: Sequence[Any], hits_b: Sequence[Any], k: int = 5) -> float:
    """Compute overlap ratio |A cap B| / max(1, min(|A|, |B|)) between two top-K hit lists."""
    ids_a = set(hit_ids(hits_a[:k]))
    ids_b = set(hit_ids(hits_b[:k]))
    denom = max(1, min(len(ids_a), len(ids_b)))
    return len(ids_a & ids_b) / denom


def contains_any(text: str, keywords: Sequence[str]) -> bool:
    """Return True if text contains at least one expected keyword (case-insensitive)."""
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in keywords)


def check_citations(
    answer: str,
    num_hits: int,
    *,
    require_at_least_one: bool = True,
) -> tuple[bool, str]:
    """Validate that all [N] citations belong to 1..num_hits."""
    valid_ids = set(range(1, num_hits + 1))
    cited = LlmApi.extract_cited_ids(answer)
    invalid = LlmApi.find_invalid_citations(answer, valid_ids)
    if invalid:
        return False, f"invalid citations {invalid}"
    if require_at_least_one and not cited:
        return False, "no citations"
    return True, f"cited={cited}"


def is_refusal(answer: str) -> bool:
    """Return True if the model explicitly refused due to insufficient context."""
    return contains_any(answer, REFUSAL_MARKERS)
