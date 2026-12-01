from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from qdrant_client.models import Filter, SparseVector
from sentence_transformers import SentenceTransformer

from src.config import SearchConfig
from src.index.encoder.bm25enc import BM25Encoder
from src.index.sentece_indexig import encode_query
from src.llm.api import DbLookupPlan, LlmApi
from src.search.concatenate_result import RRF, ConcatenateResultsProtocol
from src.search.persistentdb.api import ItemDetails, MobDropInfo, PersistentDBProtocol, RecipeSummary
from src.search.vector.api import VectorDBProtocol


@dataclass(frozen=True)
class DbContextHit:
    """Hit-compatible wrapper for context blocks aggregated from the persistent DB."""

    id: str
    score: float
    payload: dict[str, Any]


@dataclass(frozen=True)
class RagResponse:
    """Aggregated output of the full RAG pipeline (vector + persistent DB + LLM)."""

    hits: tuple[Any, ...]
    answer: str


class GtnhRagApi:
    """High-level facade owning retrieval, persistent DB aggregation, and LLM generation."""

    def __init__(
        self,
        vector_store: VectorDBProtocol,
        persistent_db: PersistentDBProtocol | None,
        embedding_model: SentenceTransformer,
        *,
        llm_api: LlmApi | None = None,
        bm25_encoder: BM25Encoder | None = None,
        result_combiner: ConcatenateResultsProtocol | None = None,
        default_search_config: SearchConfig | None = None,
        normalize_embeddings: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.persistent_db = persistent_db
        self.embedding_model = embedding_model
        self.llm_api = llm_api or LlmApi()
        self.bm25_encoder = bm25_encoder or BM25Encoder()
        self.result_combiner: ConcatenateResultsProtocol = result_combiner or RRF(k=60)
        self.default_search_config = default_search_config or SearchConfig()
        self.normalize_embeddings = normalize_embeddings

    def __dense_search(
        self,
        query_vector: list[float],
        *,
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        return self.vector_store.search(
            query_vector,
            search_config=search_config,
            limit=limit,
            query_filter=query_filter,
        )

    def __sparse_search(
        self,
        query_vector: SparseVector,
        *,
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        return self.vector_store.sparse_search(
            query_vector,
            search_config=search_config,
            limit=limit,
            query_filter=query_filter,
        )

    def __hybrid_search(
        self,
        prompt: str,
        *,
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        cfg = search_config or self.default_search_config
        final_limit = limit if limit is not None else cfg.top_k
        prefetch_limit = max(final_limit * 2, 20)

        dense_vector = encode_query(
            self.embedding_model,
            prompt,
            query_instruction=cfg.query_instruction,
            normalize_embeddings=self.normalize_embeddings,
        )
        dense_hits = self.__dense_search(
            query_vector=dense_vector,
            search_config=cfg,
            query_filter=query_filter,
            limit=prefetch_limit,
        )

        sparse_vector = self.bm25_encoder.encode_query(prompt)
        sparse_hits = (
            self.__sparse_search(
                sparse_vector,
                search_config=cfg,
                query_filter=query_filter,
                limit=prefetch_limit,
            )
            if sparse_vector.indices
            else []
        )

        return self.result_combiner.concatenate(
            [dense_hits, sparse_hits],
            limit=final_limit,
        )

    @staticmethod
    def __build_db_context_hit(
        target: str,
        details: ItemDetails | None,
        recipes: list[RecipeSummary],
        drops: list[MobDropInfo],
        *,
        requested_tier: str | None = None,
    ) -> DbContextHit | None:
        """Analyze raw persistent DB records and format them into a single DbContextHit."""
        if not details and not recipes and not drops:
            return None

        title = details.localized_name if details else target
        lines: list[str] = [f"[DB Reference > {title}]"]
        if requested_tier:
            lines.append(f"Requested Tier: {requested_tier}")
        if details and details.tooltip:
            tooltip_preview = details.tooltip[:300].replace("\n", "; ")
            lines.append(f"Tooltip: {tooltip_preview}")
        if details and details.aspects:
            lines.append("Aspects: " + ", ".join(details.aspects))
        if recipes:
            lines.append("Recipes:")
            for rec in recipes:
                meta_parts: list[str] = [rec.recipe_type]
                if rec.voltage_tier:
                    meta_parts.append(rec.voltage_tier)
                if rec.voltage is not None:
                    meta_parts.append(f"{rec.voltage} EU/t")
                if rec.duration_ticks is not None:
                    meta_parts.append(f"{rec.duration_ticks / 20:.1f}s")
                if rec.voltage is not None and rec.duration_ticks is not None:
                    meta_parts.append(f"Total {rec.voltage * rec.duration_ticks} EU")
                if rec.requires_cleanroom:
                    meta_parts.append("Cleanroom")
                all_in = list(rec.inputs) + list(rec.fluid_inputs)
                in_str = ", ".join(all_in[:8]) if all_in else "N/A"
                lines.append(f"- ({', '.join(meta_parts)}): {in_str} -> {rec.output_name} x{rec.output_amount}")
        if drops:
            drop_strs = [f"{d.mob_name} ({d.probability * 100:.1f}%, x{d.stack_size})" for d in drops]
            lines.append("Mob drops: " + ", ".join(drop_strs))

        return DbContextHit(
            id=f"db:{details.nesql_id if details else target}",
            score=1.0,
            payload={
                "source": "db",
                "title": title,
                "section": "Recipes & Details",
                "text": "\n".join(lines),
            },
        )

    def __fetch_db_context_hits(
        self,
        hits: list[Any],
        *,
        max_db_items: int = 2,
    ) -> list[DbContextHit]:
        """Lookup item details, recipes, and mob drops by nesql ID from quest required_items."""
        if self.persistent_db is None or max_db_items <= 0:
            return []

        candidate_ids: list[str] = []
        for hit in hits:
            payload = getattr(hit, "payload", None) or {}
            for item_id in payload.get("required_items", ()):
                sid = str(item_id).strip()
                if sid.startswith("i~") and sid not in candidate_ids:
                    candidate_ids.append(sid)
                if len(candidate_ids) >= max_db_items:
                    break
            if len(candidate_ids) >= max_db_items:
                break

        db_hits: list[DbContextHit] = []
        for item_id in candidate_ids:
            try:
                details = self.persistent_db.get_item_details(item_id)
                recipes = self.persistent_db.get_item_recipes(item_id, limit=3)
                drops = self.persistent_db.get_mob_drops(item_id, limit=3)
            except Exception:
                continue

            db_hit = self.__build_db_context_hit(item_id, details, recipes, drops)
            if db_hit is not None:
                db_hits.append(db_hit)

        return db_hits

    @staticmethod
    def __extract_context_hints(hits: Sequence[Any], *, max_hints: int = 8) -> list[str]:
        """Collect short deduplicated titles and required item names from top vector hits for query formalization."""
        hints: list[str] = []
        for hit in hits:
            payload = getattr(hit, "payload", None) or {}
            title = str(payload.get("title", "")).strip()
            if title and title not in hints:
                hints.append(title)
            for item_name in payload.get("required_item_names", ()):
                cleaned = str(item_name).strip()
                if cleaned and cleaned not in hints:
                    hints.append(cleaned)
                if len(hints) >= max_hints:
                    return hints
            if len(hints) >= max_hints:
                return hints
        return hints

    def search_persistent_db(
        self,
        prompt: str,
        *,
        limit: int = 3,
        context_hints: Sequence[str] | None = None,
    ) -> list[DbContextHit]:
        """Formalize user prompt into JSON via LLM (with optional vector hints) and query PostgresDB."""
        if self.persistent_db is None or not prompt.strip():
            return []

        plan = self.llm_api.formalize_query(prompt, context_hints=context_hints)
        ordered_targets = list(dict.fromkeys([*plan.item_details, *plan.item_recipes, *plan.mob_drops]))
        recipe_targets = set(plan.item_recipes)
        drop_targets = set(plan.mob_drops)

        db_hits: list[DbContextHit] = []
        for target in ordered_targets:
            try:
                details = self.persistent_db.get_item_details(target)
                recipes = (
                    self.persistent_db.get_item_recipes(target, limit=limit, recipe_type=plan.recipe_type)
                    if target in recipe_targets
                    else []
                )
                drops = self.persistent_db.get_mob_drops(target, limit=limit) if target in drop_targets else []
            except Exception:
                continue

            db_hit = self.__build_db_context_hit(
                target,
                details,
                recipes,
                drops,
                requested_tier=plan.tier,
            )
            if db_hit is not None:
                db_hits.append(db_hit)

        return db_hits

    def search(
        self,
        prompt: str,
        *,
        mode: Literal["dense", "sparse", "hybrid"] = "dense",
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
    ) -> list[Any]:
        """Encode user prompt and retrieve top-K relevant chunks using dense, sparse, or hybrid search."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return []

        cfg = search_config or self.default_search_config

        if mode == "hybrid":
            return self.__hybrid_search(
                cleaned_prompt,
                search_config=cfg,
                query_filter=query_filter,
                limit=limit,
            )

        if mode == "sparse":
            sparse_vector = self.bm25_encoder.encode_query(cleaned_prompt)
            if not sparse_vector.indices:
                return []

            return self.__sparse_search(
                sparse_vector,
                search_config=cfg,
                query_filter=query_filter,
                limit=limit,
            )

        if mode == "dense":
            query_vector = encode_query(
                self.embedding_model,
                cleaned_prompt,
                query_instruction=cfg.query_instruction,
                normalize_embeddings=self.normalize_embeddings,
            )
            return self.__dense_search(
                query_vector=query_vector,
                search_config=cfg,
                query_filter=query_filter,
                limit=limit,
            )

        raise ValueError(f"Unsupported search mode: {mode}")

    def rag(
        self,
        prompt: str,
        *,
        retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid",
        search_config: SearchConfig | None = None,
        query_filter: Filter | None = None,
        limit: int | None = None,
        max_db_items: int = 2,
    ) -> RagResponse:
        """Run full RAG pipeline: retrieve chunks, combine LLM-formalized + quest DB facts, and generate answer."""
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return RagResponse(hits=(), answer=self.llm_api.INSUFFICIENT_CONTEXT_MSG)

        max_total = limit if limit is not None else self.llm_api.max_chunks
        hits = self.search(
            cleaned_prompt,
            mode=retrieval_mode,
            search_config=search_config,
            query_filter=query_filter,
            limit=max_total,
        )

        # Combine persistent DB results from LLM-formalized query plan (with vector hints) + quest required_items
        context_hints = self.__extract_context_hints(hits)
        merged_db_hits: list[DbContextHit] = []
        seen_db_ids: set[str] = set()
        for db_hit in (
            *self.search_persistent_db(cleaned_prompt, limit=3, context_hints=context_hints),
            *self.__fetch_db_context_hits(hits, max_db_items=max_db_items),
        ):
            if db_hit.id not in seen_db_ids:
                seen_db_ids.add(db_hit.id)
                merged_db_hits.append(db_hit)
            if len(merged_db_hits) >= max_db_items:
                break

        # Append DB blocks without truncating retrieved vector chunks
        combined_hits: list[Any] = list(hits) + merged_db_hits
        answer = self.llm_api.run(cleaned_prompt, combined_hits, max_chunks=len(combined_hits))
        return RagResponse(hits=tuple(combined_hits), answer=answer)
