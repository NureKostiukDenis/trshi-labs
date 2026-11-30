import re
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

from pipeline.chunking.chunker import Chunker, ChunkingStrategy, TokenSplitter
from pipeline.data import WikiChunk

HEADING_PATTERN = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
CATEGORY_PATTERN = re.compile(r"\[\[Category:([^\]|]+)(?:\|[^\]]*)?\]\]", re.IGNORECASE)
INFOBOX_TIER_PATTERN = re.compile(r"^\|\s*tier\s*=\s*(.+)$", re.IGNORECASE | re.MULTILINE)
WIKILINK_PATTERN = re.compile(r"\[\[([^|\]]+\|)?([^\]]+)\]\]")
NESTED_PAREN_INNER_PATTERN = re.compile(r"\(([^()]*)\(([^()]*)\)")
LONG_PAREN_PATTERN = re.compile(r"\s*\([^()]{12,}\)")
HEADER_COLON_SUFFIX_PATTERN = re.compile(r"\s*:.*$")


def _strip_wikilink_markup(text: str) -> str:
    """Convert [[Target|Label]] or [[Target]] to plain label text."""
    return WIKILINK_PATTERN.sub(r"\2", text).strip()


def _extract_categories(text: str) -> tuple[list[str], str]:
    """Extract [[Category:...]] names and remove category tags from text."""
    categories = [m.group(1).strip() for m in CATEGORY_PATTERN.finditer(text)]
    cleaned = CATEGORY_PATTERN.sub("", text)
    return categories, cleaned


def _extract_tier(text: str) -> str | None:
    """Extract voltage tier from an Infobox if present."""
    match = INFOBOX_TIER_PATTERN.search(text)
    if not match:
        return None
    tier = _strip_wikilink_markup(match.group(1))
    return tier or None


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split MediaWiki text into (section_path, body) pairs by == headings ==."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_path = "Overview"
    buf: list[str] = []

    for line in text.splitlines():
        match = HEADING_PATTERN.match(line.strip())
        if match:
            body = "\n".join(buf).strip()
            if body:
                sections.append((current_path, body))
            buf.clear()

            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_path = " > ".join(h for _, h in heading_stack)
        else:
            buf.append(line)

    body = "\n".join(buf).strip()
    if body:
        sections.append((current_path, body))

    return sections


def _shorten_table_header(header: str) -> str:
    """Shorten verbose table column headers by removing long parenthetical notes and ': ...' suffixes."""
    short = header.strip()
    while NESTED_PAREN_INNER_PATTERN.search(short):
        short = NESTED_PAREN_INNER_PATTERN.sub(r"(\1\2", short)
    short = LONG_PAREN_PATTERN.sub("", short)
    short = HEADER_COLON_SUFFIX_PATTERN.sub("", short)
    short = short.strip()
    return short or header.strip()


def _linearize_markdown_table(lines: list[str]) -> list[str]:
    """Convert a Markdown table into '(Header: Value | ...)' lines using shortened headers."""
    if len(lines) <= 2:
        return lines

    def parse_row(line: str) -> list[str]:
        stripped = line.strip().strip("|")
        return [cell.replace("\\|", "|").strip() for cell in stripped.split("|")]

    headers = parse_row(lines[0])
    short_headers = [_shorten_table_header(h) for h in headers]

    linearized: list[str] = []
    for row_line in lines[2:]:
        cells = parse_row(row_line)
        pairs = [
            f"{short_headers[idx]}: {cells[idx]}"
            for idx in range(min(len(short_headers), len(cells)))
            if cells[idx]
        ]
        if pairs:
            linearized.append("(" + " | ".join(pairs) + ")")
    return linearized


def _split_markdown_table(
    lines: list[str],
    splitter: TokenSplitter,
    budget: int,
) -> list[str]:
    """Split a Markdown table by rows within token budget, repeating header and row overlap."""
    if len(lines) <= 2:
        return ["\n".join(lines)]

    header = lines[:2]
    rows = lines[2:]
    header_text = "\n".join(header)
    row_budget = max(16, budget - splitter.count_tokens(header_text) - 1)
    overlap = min(splitter.overlap_tokens, max(1, row_budget // 2))

    chunks: list[str] = []
    current_rows: list[str] = []

    for row in rows:
        if splitter.count_tokens(row) > row_budget:
            if current_rows:
                chunks.append("\n".join([*header, *current_rows]))
                current_rows = []
            for part in splitter.split_text(row, row_budget, overlap):
                chunks.append(f"{header_text}\n{part}")
            continue

        candidate = "\n".join([*header, *current_rows, row])
        if current_rows and splitter.count_tokens(candidate) > budget:
            chunks.append("\n".join([*header, *current_rows]))
            carry: list[str] = []
            for prev_row in reversed(current_rows):
                test_carry = [prev_row, *carry]
                if splitter.count_tokens("\n".join(test_carry)) <= overlap:
                    carry = test_carry
                else:
                    break
            if carry and splitter.count_tokens("\n".join([*header, *carry, row])) <= budget:
                current_rows = [*carry, row]
            else:
                current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        chunks.append("\n".join([*header, *current_rows]))

    return chunks


class WikiChunkingStrategy(ChunkingStrategy):
    """Structural, table-aware, token-bounded chunking strategy for cleaned MediaWiki pages."""

    def __init__(
        self,
        model: SentenceTransformer | str | None = None,
        max_tokens: int | None = None,
        overlap_tokens: int = 64,
        linearize_table_min_rows: int = 10,
        min_tokens: int = 80,
    ) -> None:
        self.splitter = TokenSplitter(
            model,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        self.max_tokens = self.splitter.max_tokens
        self.overlap_tokens = self.splitter.overlap_tokens
        self.linearize_table_min_rows = linearize_table_min_rows
        self.min_tokens = min_tokens

    def _merge_short_sections(self, sections: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Merge short sections (< min_tokens) with adjacent sections within model token budget."""
        if len(sections) <= 1 or self.min_tokens <= 0:
            return sections

        def combine_paths(p1: str, p2: str) -> str:
            if p1 == p2:
                return p1
            top1 = p1.split(" > ", maxsplit=1)[0]
            top2 = p2.split(" > ", maxsplit=1)[0]
            if top1 == top2:
                return top1
            return f"{p1} + {p2}"

        def combine_bodies(p1: str, b1: str, p2: str, b2: str) -> str:
            sub2 = p2.rsplit(" > ", maxsplit=1)[-1]
            return f"{b1}\n\n{sub2}:\n{b2}"

        budget = max(64, self.splitter.max_content_tokens - 32)
        merged: list[tuple[str, str]] = []
        i = 0

        while i < len(sections):
            path, body = sections[i]
            while (
                self.splitter.count_tokens(body) < self.min_tokens
                and i + 1 < len(sections)
                and self.splitter.count_tokens(combine_bodies(path, body, sections[i + 1][0], sections[i + 1][1]))
                <= budget
            ):
                next_path, next_body = sections[i + 1]
                body = combine_bodies(path, body, next_path, next_body)
                path = combine_paths(path, next_path)
                i += 1

            if (
                self.splitter.count_tokens(body) < self.min_tokens
                and merged
                and self.splitter.count_tokens(combine_bodies(merged[-1][0], merged[-1][1], path, body)) <= budget
            ):
                prev_path, prev_body = merged[-1]
                merged[-1] = (
                    combine_paths(prev_path, path),
                    combine_bodies(prev_path, prev_body, path, body),
                )
            else:
                merged.append((path, body))
            i += 1

        return merged

    def _split_section_body(self, body: str, prefix: str) -> list[str]:
        """Split a section body into token-bounded chunks with mandatory overlap."""
        budget = self.splitter.content_budget(f"{prefix}\n")
        blocks = self._group_blocks(body)
        parts: list[str] = []
        current_blocks: list[str] = []

        def flush() -> str:
            nonlocal current_blocks
            if not current_blocks:
                return ""
            flushed_body = "\n\n".join(current_blocks)
            parts.append(f"{prefix}\n{flushed_body}")
            current_blocks = []
            return flushed_body

        for is_table, block_lines in blocks:
            if is_table and len(block_lines) - 2 > self.linearize_table_min_rows:
                flush()
                linear_lines = _linearize_markdown_table(block_lines)
                for text_part in self.splitter.split_lines(linear_lines, budget):
                    parts.append(f"{prefix}\n{text_part}")
                continue

            block_text = "\n".join(block_lines)
            if is_table and self.splitter.count_tokens(block_text) > budget:
                flush()
                for table_part in _split_markdown_table(block_lines, self.splitter, budget):
                    parts.append(f"{prefix}\n{table_part}")
                continue

            if self.splitter.count_tokens(block_text) > budget:
                flush()
                for text_part in self.splitter.split_text(block_text, budget):
                    parts.append(f"{prefix}\n{text_part}")
                continue

            candidate_body = "\n\n".join([*current_blocks, block_text]) if current_blocks else block_text
            if current_blocks and self.splitter.count_tokens(candidate_body) > budget:
                prev_body = flush()
                overlap_tail = self.splitter.tail_overlap(prev_body)
                if overlap_tail and self.splitter.count_tokens(f"{overlap_tail}\n\n{block_text}") <= budget:
                    current_blocks = [overlap_tail, block_text]
                else:
                    current_blocks = [block_text]
            else:
                current_blocks.append(block_text)

        flush()
        return parts

    @staticmethod
    def _group_blocks(body: str) -> list[tuple[bool, list[str]]]:
        """Group section lines into (is_markdown_table, lines) blocks."""
        blocks: list[tuple[bool, list[str]]] = []
        lines = body.splitlines()
        i = 0

        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
                continue

            if line.lstrip().startswith("|"):
                table_lines: list[str] = []
                while i < len(lines) and lines[i].lstrip().startswith("|"):
                    table_lines.append(lines[i])
                    i += 1
                is_md_table = len(table_lines) >= 2 and "---" in table_lines[1]
                blocks.append((is_md_table, table_lines))
                continue

            para_lines: list[str] = []
            while i < len(lines) and lines[i].strip() and not lines[i].lstrip().startswith("|"):
                para_lines.append(lines[i])
                i += 1
            blocks.append((False, para_lines))

        return blocks

    def chunk(self, text: str, title: str, **metadata: Any) -> list[WikiChunk]:
        categories, cleaned_text = _extract_categories(text)
        tier = _extract_tier(cleaned_text)
        sections = self._merge_short_sections(_split_sections(cleaned_text))

        chunks: list[WikiChunk] = []
        chunk_idx = 0
        for section_path, body in sections:
            prefix = f"[{title} > {section_path}]"
            for chunk_text in self._split_section_body(body, prefix):
                chunks.append(
                    WikiChunk(
                        text=chunk_text,
                        title=title,
                        chunk_index=chunk_idx,
                        section=section_path,
                        tier=tier,
                        categories=categories,
                    )
                )
                chunk_idx += 1
        return chunks


def main() -> None:
    from src.config import load_config

    cfg = load_config()
    strategy = WikiChunkingStrategy(
        model=cfg.index.model_name,
        overlap_tokens=cfg.index.overlap_tokens,
    )
    chunker = Chunker(strategy)
    chunks = chunker.chunk_directory(
        cfg.wiki_clean_dir,
        output_jsonl=cfg.chunks_dir / "wiki_chunks.jsonl",
    )
    print(
        f"Created {len(chunks)} wiki chunks "
        f"(max_tokens={strategy.max_tokens}, overlap_tokens={strategy.overlap_tokens}) "
        f"-> {cfg.chunks_dir / 'wiki_chunks.jsonl'}"
    )


if __name__ == "__main__":
    main()
