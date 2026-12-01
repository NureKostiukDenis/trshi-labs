import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from src.llm import llm

CITATION_GROUP_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class DbLookupPlan(BaseModel):
    """Structured JSON query plan matching PostgresDB methods (item_details, item_recipes, mob_drops)."""

    item_details: list[str] = Field(
        default_factory=list,
        description="English in-game item/machine names for PostgresDB.get_item_details.",
    )
    item_recipes: list[str] = Field(
        default_factory=list,
        description="English in-game item/machine names whose recipes are needed for PostgresDB.get_item_recipes.",
    )
    mob_drops: list[str] = Field(
        default_factory=list,
        description="English in-game item names to check mob drop sources for PostgresDB.get_mob_drops.",
    )
    tier: str | None = Field(
        default=None,
        description="Voltage or progression tier (e.g. 'Steam', 'LV', 'MV', 'HV', 'EV', 'IV', 'LuV', 'ZPM', 'UV', 'UHV'), or null.",
    )
    recipe_type: str | None = Field(
        default=None,
        description="Machine or recipe type if explicitly requested (e.g. 'Assembler', 'Crafting', 'Compressor', 'Crucible', 'Electric Blast Furnace'), or null.",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Key GTNH entities, expanded acronyms, and mechanics extracted from the query.",
    )


class LlmApi:
    """RAG generation facade calling the local LLM via src.llm.llm with citation contract validation."""

    FORMALIZER_SYSTEM = (
        "You are a query formalizer for database lookup.\n"
        "Extract structured English in-game search targets from the user's question and return ONLY valid JSON.\n"
        "Focus strictly on:\n"
        "1. Tiers: Stone Age, Steam, ULV, LV, MV, HV, EV, IV, LuV, ZPM, UV, UHV, UEV, UIV, UMV, UXV, MAX.\n"
        "2. Exact English item, machine, bee, or fluid names.\n"
        "3. Expand GTNH acronyms to full names: EBF -> Electric Blast Furnace, MEBF -> Mega Electric Blast Furnace, "
        "ABS -> Alloy Blast Smelter, BV -> Bacterial Vat, LSC -> Lapotronic Supercapacitor, "
        "PDD -> Pollution Detection Device, EAF -> Electric Air Filter, TiC -> Tinkers Construct, RC -> Railcraft.\n"
        "4. Populate fields matching the database methods:\n"
        "   - item_details: items/machines whose tooltip or stats are needed.\n"
        "   - item_recipes: items/machines the user wants to craft, obtain, or check recipe/EU cost for.\n"
        "   - mob_drops: items the user asks which mob drops or where to farm from mobs.\n"
        "   - tier: progression/voltage tier if mentioned or clearly implied, else null.\n"
        "   - recipe_type: machine or crafting method if mentioned (e.g. 'Assembler', 'Crafting', 'Compressor', 'Crucible'), else null.\n"
        "   - keywords: key technical terms and expanded names.\n"
        "5. If retrieved context hints are provided, use them to disambiguate exact in-game item names.\n"
        "Leave lists empty ([]) if a category does not apply."
    )

    FORMALIZER_PROMPT = (
        "{hints_block}"
        "User question:\n{question}\n\n"
        "Return JSON matching the DbLookupPlan schema:"
    )

    SYSTEM = (
        "You are an expert GregTech: New Horizons (GTNH) assistant.\n"
        "Answer the user's question strictly and ONLY using the numbered context sources [1], [2], ... provided below.\n"
        "Context sources may include:\n"
        "- (wiki | ...): official GTNH Wiki mechanics, guides, and tables.\n"
        "- (quest | ...): in-game BetterQuesting progression hints and required items.\n"
        "- (db | ... | Recipes & Details): exact in-game item tooltips, crafting/machine recipes (EU/t, tier, duration), and mob drops.\n"
        "Rules:\n"
        "1. Ground every factual claim (numbers, tiers, recipes, drop rates, rules) with inline source citations like [1] or [2].\n"
        "2. When exact recipes, voltages, or drop rates are present in (db | ...) sources, prefer those exact figures and cite them.\n"
        "3. Never use outside knowledge, guess missing recipes/tiers, or cite source numbers that are not in the Context.\n"
        "4. If the provided context does not contain enough information to answer the question, explicitly refuse to answer and state what is missing.\n"
        "5. Keep the answer concise, well-structured (use short bullet points for recipes or steps), and respond in the same language as the user's question."
    )

    USER_PROMPT = (
        "Context sources:\n"
        "{context}\n\n"
        "User question:\n"
        "{question}\n\n"
        "Grounded answer (cite ONLY existing sources [1], [2], ...):"
    )

    RETRY_PROMPT = (
        "{base_prompt}\n\n"
        "Previous answer:\n"
        "{previous_answer}\n\n"
        "Correction required: your previous answer cited invalid source IDs ({invalid_ids}). "
        "Only source IDs {valid_range} exist in the provided context. "
        "Rewrite the answer citing ONLY valid source IDs, or refuse if the context is insufficient."
    )

    INSUFFICIENT_CONTEXT_MSG = "Недостатньо контексту для відповіді на це запитання."
    UNCERTAIN_RESPONSE_MSG = (
        "Невпевнена відповідь: модель послалася на джерела поза межами знайденого контексту. "
        "Перевірте знайдені фрагменти вручну або уточніть запит."
    )

    def __init__(
        self,
        *,
        max_chunks: int = 5,
        temperature: float = 0.0,
    ) -> None:
        self.max_chunks = max(1, max_chunks)
        self.temperature = temperature

    @staticmethod
    def extract_cited_ids(text: str) -> list[int]:
        """Parse model output and return all cited numeric source IDs in order of appearance."""
        cited: list[int] = []
        for match in CITATION_GROUP_PATTERN.finditer(text):
            for num in match.group(1).split(","):
                cited.append(int(num.strip()))
        return cited

    @classmethod
    def find_invalid_citations(cls, text: str, valid_ids: set[int]) -> list[int]:
        """Return deduplicated cited IDs that do not belong to valid_ids."""
        seen: list[int] = []
        for cid in cls.extract_cited_ids(text):
            if cid not in valid_ids and cid not in seen:
                seen.append(cid)
        return seen

    @staticmethod
    def _extract_chunk_parts(chunk: Any) -> tuple[str, str]:
        """Extract (metadata_label, text) from a ScoredPoint, payload dict, or raw string."""
        if isinstance(chunk, str):
            return "", chunk.strip()

        payload = getattr(chunk, "payload", None)
        if not isinstance(payload, dict):
            payload = chunk if isinstance(chunk, dict) else {}

        text = str(payload.get("text", "")).strip()
        source = str(payload.get("source", "")).strip()
        title = str(payload.get("title", "")).strip()
        location = str(payload.get("section") or payload.get("chapter") or "").strip()

        meta_parts = [p for p in (source, title, location) if p]
        label = " | ".join(meta_parts)
        return label, text

    def __build_context(
        self,
        chunks: Sequence[Any],
        *,
        max_chunks: int | None = None,
    ) -> tuple[str, set[int]]:
        """Format up to max_chunks retrieved chunks as numbered sources and return valid IDs."""
        limit = max(1, max_chunks) if max_chunks is not None else self.max_chunks
        formatted: list[str] = []
        valid_ids: set[int] = set()
        idx = 1
        for chunk in chunks[:limit]:
            label, text = self._extract_chunk_parts(chunk)
            if not text:
                continue
            header = f"[{idx}] ({label})" if label else f"[{idx}]"
            formatted.append(f"{header}\n{text}")
            valid_ids.add(idx)
            idx += 1
        return "\n\n".join(formatted), valid_ids

    def formalize_query(
        self,
        question: str,
        *,
        context_hints: Sequence[str] | None = None,
    ) -> DbLookupPlan:
        """Use the local LLM to extract a structured JSON DbLookupPlan from the user's question and vector hints."""
        cleaned = question.strip()
        if not cleaned:
            return DbLookupPlan()

        hints = [str(h).strip() for h in (context_hints or ()) if str(h).strip()]
        hints_block = (
            "Top retrieved context titles/entities:\n- " + "\n- ".join(hints) + "\n\n"
            if hints
            else ""
        )
        prompt = self.FORMALIZER_PROMPT.format(hints_block=hints_block, question=cleaned)
        try:
            parsed, _ = llm.ask_json(
                prompt,
                DbLookupPlan,
                system=self.FORMALIZER_SYSTEM,
                temperature=0.0,
            )
            return parsed
        except llm.LLMError:
            return DbLookupPlan()

    def run(
        self,
        question: str,
        chunks: Sequence[Any],
        *,
        max_chunks: int | None = None,
    ) -> str:
        """Generate a grounded answer, validate cited source IDs, and retry once on mismatch."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return self.INSUFFICIENT_CONTEXT_MSG

        context, valid_ids = self.__build_context(chunks, max_chunks=max_chunks)
        if not context or not valid_ids:
            return self.INSUFFICIENT_CONTEXT_MSG

        base_prompt = self.USER_PROMPT.format(context=context, question=cleaned_question)
        answer = llm.ask_text(base_prompt, system=self.SYSTEM, temperature=self.temperature).strip()

        invalid_ids = self.find_invalid_citations(answer, valid_ids)
        if not invalid_ids:
            return answer

        valid_range = ", ".join(f"[{i}]" for i in sorted(valid_ids))
        invalid_str = ", ".join(f"[{i}]" for i in invalid_ids)
        retry_prompt = self.RETRY_PROMPT.format(
            base_prompt=base_prompt,
            previous_answer=answer,
            invalid_ids=invalid_str,
            valid_range=valid_range,
        )
        retry_answer = llm.ask_text(retry_prompt, system=self.SYSTEM, temperature=self.temperature).strip()

        if not self.find_invalid_citations(retry_answer, valid_ids):
            return retry_answer

        return self.UNCERTAIN_RESPONSE_MSG
