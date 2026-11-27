import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from pipeline.data import GeneralChunk
from src.config import load_config
from src.index.sentece_indexig import load_model

WORD_SPAN_PATTERN = re.compile(r"\S+")


def resolve_embedding_model(
    model: SentenceTransformer | str | None = None,
    *,
    device: str | None = None,
) -> SentenceTransformer:
    """Return a SentenceTransformer instance from a model object, name, or pipeline config."""
    if isinstance(model, SentenceTransformer):
        return model
    if isinstance(model, str) and model.strip():
        return load_model(model.strip(), device=device)
    cfg = load_config()
    return load_model(cfg.index.model_name, device=device or cfg.index.device)


class TokenSplitter:
    """Token-aware text splitter backed by an embedding model's tokenizer and max_seq_length."""

    def __init__(
        self,
        model: SentenceTransformer | str | None = None,
        *,
        max_tokens: int | None = None,
        overlap_tokens: int = 64,
    ) -> None:
        self.model = resolve_embedding_model(model)
        self.tokenizer = self.model.tokenizer
        model_limit = int(self.model.max_seq_length)
        self.max_tokens = min(max_tokens, model_limit) if max_tokens is not None else model_limit
        self.special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.max_content_tokens = max(16, self.max_tokens - self.special_tokens)
        self.overlap_tokens = max(1, min(overlap_tokens, self.max_content_tokens // 2))

    def count_tokens(self, text: str) -> int:
        """Count tokenizer tokens in text without adding special tokens."""
        if not text:
            return 0
        # Split very long strings into pieces to avoid tokenizer length-warning spam.
        if len(text) > 2000:
            words = text.split()
            total = 0
            step = 200
            for i in range(0, len(words), step):
                chunk = " ".join(words[i : i + step])
                total += len(self.tokenizer.encode(chunk, add_special_tokens=False))
            return total
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def content_budget(self, prefix: str = "") -> int:
        """Return remaining token budget for chunk body after reserving prefix + special tokens."""
        prefix_tokens = self.count_tokens(prefix) if prefix else 0
        return max(16, self.max_content_tokens - prefix_tokens)

    def tail_overlap(self, text: str, overlap_tokens: int | None = None) -> str:
        """Return trailing words from text fitting within overlap_tokens, preserving original casing."""
        limit = self.overlap_tokens if overlap_tokens is None else max(0, overlap_tokens)
        if not text.strip() or limit <= 0:
            return ""

        spans = list(WORD_SPAN_PATTERN.finditer(text))
        if not spans:
            return ""

        selected_start = spans[-1].start()
        for idx in range(len(spans) - 1, -1, -1):
            candidate = text[spans[idx].start() :].strip()
            if self.count_tokens(candidate) <= limit:
                selected_start = spans[idx].start()
            else:
                break
        return text[selected_start:].strip()

    def _split_oversized_word(self, word: str, budget: int) -> list[str]:
        """Fallback character split if a single whitespace-free token exceeds budget."""
        parts: list[str] = []
        start = 0
        while start < len(word):
            lo, hi = start + 1, len(word)
            best = lo
            while lo <= hi:
                mid = (lo + hi) // 2
                if self.count_tokens(word[start:mid]) <= budget:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            parts.append(word[start:best])
            start = best
        return parts

    def split_text(
        self,
        text: str,
        budget: int,
        overlap_tokens: int | None = None,
    ) -> list[str]:
        """Split text into token-bounded chunks with mandatory token overlap, preserving casing."""
        stripped = text.strip()
        if not stripped:
            return []
        if self.count_tokens(stripped) <= budget:
            return [stripped]

        overlap = self.overlap_tokens if overlap_tokens is None else max(1, overlap_tokens)
        overlap = min(overlap, max(1, budget // 2))

        spans = list(WORD_SPAN_PATTERN.finditer(stripped))
        if not spans:
            return [stripped]

        chunks: list[str] = []
        start_idx = 0
        n = len(spans)

        while start_idx < n:
            if self.count_tokens(stripped[spans[start_idx].start() : spans[start_idx].end()]) > budget:
                oversized = stripped[spans[start_idx].start() : spans[start_idx].end()]
                chunks.extend(self._split_oversized_word(oversized, budget))
                start_idx += 1
                continue

            lo = start_idx
            hi = n - 1
            best = start_idx
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = stripped[spans[start_idx].start() : spans[mid].end()].strip()
                if self.count_tokens(candidate) <= budget:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            chunk_text = stripped[spans[start_idx].start() : spans[best].end()].strip()
            if chunk_text:
                chunks.append(chunk_text)

            if best >= n - 1:
                break

            # Walk backwards from `best` to keep `overlap` tokens in the next chunk.
            next_start = best + 1
            for back in range(best, start_idx, -1):
                tail = stripped[spans[back].start() : spans[best].end()].strip()
                if self.count_tokens(tail) <= overlap:
                    next_start = back
                else:
                    break

            start_idx = next_start if next_start > start_idx else best + 1

        return chunks

    def split_lines(
        self,
        lines: list[str],
        budget: int,
        overlap_tokens: int | None = None,
    ) -> list[str]:
        """Group lines into token-bounded chunks with line-level overlap."""
        overlap = self.overlap_tokens if overlap_tokens is None else max(1, overlap_tokens)
        overlap = min(overlap, max(1, budget // 2))

        chunks: list[str] = []
        current: list[str] = []

        for line in lines:
            if self.count_tokens(line) > budget:
                if current:
                    chunks.append("\n".join(current))
                    current = []
                chunks.extend(self.split_text(line, budget, overlap))
                continue

            candidate = "\n".join([*current, line]) if current else line
            if current and self.count_tokens(candidate) > budget:
                chunks.append("\n".join(current))
                # Carry over trailing lines fitting within overlap_tokens.
                carry: list[str] = []
                for prev_line in reversed(current):
                    test_carry = [prev_line, *carry]
                    if self.count_tokens("\n".join(test_carry)) <= overlap:
                        carry = test_carry
                    else:
                        break
                if carry and self.count_tokens("\n".join([*carry, line])) <= budget:
                    current = [*carry, line]
                else:
                    current = [line]
            else:
                current.append(line)

        if current:
            chunks.append("\n".join(current))

        return chunks


class ChunkingStrategy(ABC):
    """Abstract base strategy for splitting a document into chunks."""

    @abstractmethod
    def chunk(self, text: str, title: str, **metadata: Any) -> list[GeneralChunk]:
        """Split document text into a list of GeneralChunk instances."""


class Chunker:
    """Context class that executes a configurable ChunkingStrategy."""

    def __init__(self, strategy: ChunkingStrategy) -> None:
        self.strategy = strategy

    def set_strategy(self, strategy: ChunkingStrategy) -> None:
        """Swap the active chunking strategy at runtime."""
        self.strategy = strategy

    def chunk_text(self, text: str, title: str, **metadata: Any) -> list[GeneralChunk]:
        """Chunk a single document using the active strategy."""
        return self.strategy.chunk(text, title=title, **metadata)

    def chunk_directory(
        self,
        source_root: Path,
        glob_pattern: str = "*.txt",
        output_jsonl: Path | None = None,
    ) -> list[GeneralChunk]:
        """Chunk all matching files in source_root and optionally write JSONL."""
        files = sorted(p for p in source_root.rglob(glob_pattern) if p.is_file())
        all_chunks: list[GeneralChunk] = []

        for src_path in tqdm(files, desc="Chunking files", unit="file"):
            title = src_path.stem
            text = src_path.read_text(encoding="utf-8")
            chunks = self.chunk_text(
                text,
                title=title,
                relative_path=str(src_path.relative_to(source_root)),
            )
            all_chunks.extend(chunks)

        if output_jsonl is not None:
            output_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with output_jsonl.open("w", encoding="utf-8") as f:
                for chunk in all_chunks:
                    f.write(json.dumps(chunk.to_payload(), ensure_ascii=False) + "\n")

        return all_chunks
