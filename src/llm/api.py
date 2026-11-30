import re
from collections.abc import Sequence
from typing import Any

from src.llm import llm

CITATION_GROUP_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class LlmApi:
    """RAG generation facade calling the local LLM via src.llm.llm with citation contract validation."""

    SYSTEM = (
        "You are a helpful GregTech: New Horizons (GTNH) assistant.\n"
        "Answer the user's question using ONLY the numbered context snippets provided below.\n"
        "Rules:\n"
        "1. Cite the source numbers in square brackets (e.g. [1], [2]) for every factual claim.\n"
        "2. Do not use outside knowledge or invent facts not explicitly supported by the context.\n"
        "3. If the provided context does not contain enough information to answer the question, "
        "explicitly refuse to answer and state that the context is insufficient.\n"
        "4. Answer concisely in the same language as the user's question."
    )

    USER_PROMPT = "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer (cite sources as [1], [2], ...):"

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
        self.max_chunks = max(1, min(max_chunks, 5))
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

    def __build_context(self, chunks: Sequence[Any]) -> tuple[str, set[int]]:
        """Format up to max_chunks (3–5) retrieved chunks as numbered sources and return valid IDs."""
        formatted: list[str] = []
        valid_ids: set[int] = set()
        idx = 1
        for chunk in chunks[: self.max_chunks]:
            label, text = self._extract_chunk_parts(chunk)
            if not text:
                continue
            header = f"[{idx}] ({label})" if label else f"[{idx}]"
            formatted.append(f"{header}\n{text}")
            valid_ids.add(idx)
            idx += 1
        return "\n\n".join(formatted), valid_ids

    def run(self, question: str, chunks: Sequence[Any]) -> str:
        """Generate a grounded answer, validate cited source IDs, and retry once on mismatch."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return self.INSUFFICIENT_CONTEXT_MSG

        context, valid_ids = self.__build_context(chunks)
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
