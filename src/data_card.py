import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.config import load_config

WORD_PATTERN = re.compile(r"[a-z]{2,}")

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "down", "during", "each", "either", "few", "for", "from", "further",
    "get", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "however", "if", "in", "into", "is", "it",
    "its", "itself", "just", "ll", "make", "may", "me", "more", "most", "much",
    "must", "my", "myself", "need", "no", "nor", "not", "now", "of", "off", "on",
    "once", "one", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "re", "same", "see", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "two",
    "under", "until", "up", "use", "used", "using", "ve", "very", "want", "was",
    "way", "we", "well", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "within", "without", "would", "you", "your",
    "yours", "yourself", "yourselves",
    # Chunk formatting markers
    "required", "items", "rewards", "prerequisites", "chapter", "quest", "title",
    "section", "table", "row",
}


@dataclass(frozen=True)
class DirStats:
    file_count: int
    total_bytes: int
    total_chars: int


@dataclass(frozen=True)
class ChunkStats:
    name: str
    chunk_count: int
    total_chars: int
    total_words: int
    min_chars: int
    max_chars: int

    @property
    def avg_chars(self) -> float:
        return self.total_chars / self.chunk_count if self.chunk_count else 0.0

    @property
    def avg_words(self) -> float:
        return self.total_words / self.chunk_count if self.chunk_count else 0.0


def collect_dir_stats(directory: Path, pattern: str) -> DirStats:
    """Count files, total size in bytes, and total characters in a directory."""
    if not directory.exists():
        return DirStats(0, 0, 0)

    file_count = 0
    total_bytes = 0
    total_chars = 0
    for path in directory.rglob(pattern):
        if not path.is_file():
            continue
        file_count += 1
        total_bytes += path.stat().st_size
        total_chars += len(path.read_text(encoding="utf-8", errors="ignore"))

    return DirStats(file_count, total_bytes, total_chars)


def collect_chunk_stats(
    chunk_path: Path,
    word_counter: Counter[str],
) -> ChunkStats:
    """Collect chunk length statistics and update global word frequencies."""
    if not chunk_path.exists():
        return ChunkStats(chunk_path.name, 0, 0, 0, 0, 0)

    chunk_count = 0
    total_chars = 0
    total_words = 0
    min_chars: int | None = None
    max_chars = 0

    with chunk_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = str(record.get("text", ""))
            char_len = len(text)
            words = text.split()

            chunk_count += 1
            total_chars += char_len
            total_words += len(words)
            min_chars = char_len if min_chars is None else min(min_chars, char_len)
            max_chars = max(max_chars, char_len)

            for word in WORD_PATTERN.findall(text.lower()):
                if word not in STOPWORDS:
                    word_counter[word] += 1

    return ChunkStats(
        name=chunk_path.name,
        chunk_count=chunk_count,
        total_chars=total_chars,
        total_words=total_words,
        min_chars=min_chars or 0,
        max_chars=max_chars,
    )


def _fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _fmt_float(value: float, digits: int = 1) -> str:
    formatted = f"{value:,.{digits}f}"
    return formatted.replace(",", " ").replace(".", ",")


def _fmt_size(stats: DirStats) -> str:
    mb = stats.total_bytes / (1024 * 1024)
    return f"{_fmt_float(mb, 2)} МБ ({_fmt_int(stats.total_bytes)} Б; {_fmt_int(stats.total_chars)} симв.)"


def _fmt_reduction(before_bytes: int, after_bytes: int) -> str:
    if before_bytes <= 0:
        return "--"
    pct = (after_bytes - before_bytes) / before_bytes * 100.0
    sign = "−" if pct < 0 else "+"
    return f"{sign}{_fmt_float(abs(pct), 1)}%"


def build_data_card_markdown(top_n: int = 20) -> str:
    """Compute corpus/chunk statistics and render Markdown tables for the Data Card."""
    cfg = load_config()

    wiki_raw = collect_dir_stats(cfg.wiki_dir, "*.txt")
    wiki_clean = collect_dir_stats(cfg.wiki_clean_dir, "*.txt")
    quests_raw = collect_dir_stats(cfg.quests_dir, "*.json")
    quests_clean = collect_dir_stats(cfg.quests_clean_dir, "*.json")
    quests_enriched = collect_dir_stats(cfg.quests_enriched_dir, "*.json")

    total_raw = DirStats(
        file_count=wiki_raw.file_count + quests_raw.file_count,
        total_bytes=wiki_raw.total_bytes + quests_raw.total_bytes,
        total_chars=wiki_raw.total_chars + quests_raw.total_chars,
    )
    total_clean = DirStats(
        file_count=wiki_clean.file_count + quests_clean.file_count,
        total_bytes=wiki_clean.total_bytes + quests_clean.total_bytes,
        total_chars=wiki_clean.total_chars + quests_clean.total_chars,
    )

    word_counter: Counter[str] = Counter()
    chunk_stats_list: list[ChunkStats] = [
        collect_chunk_stats(cfg.chunks_dir / filename, word_counter)
        for filename in cfg.index.chunk_files
    ]

    total_chunks = sum(s.chunk_count for s in chunk_stats_list)
    total_chunk_chars = sum(s.total_chars for s in chunk_stats_list)
    total_chunk_words = sum(s.total_words for s in chunk_stats_list)
    non_empty = [s for s in chunk_stats_list if s.chunk_count > 0]
    overall_min = min((s.min_chars for s in non_empty), default=0)
    overall_max = max((s.max_chars for s in non_empty), default=0)
    overall_chunks = ChunkStats(
        name="Усього",
        chunk_count=total_chunks,
        total_chars=total_chunk_chars,
        total_words=total_chunk_words,
        min_chars=overall_min,
        max_chars=overall_max,
    )

    lines: list[str] = [
        "# Data Card — статистика корпусу GTNH",
        "",
        "## 1. Розмір корпусу до та після очищення",
        "",
        "| Частина корпусу | Кількість файлів | Розмір до очищення | Розмір після очищення | Скорочення |",
        "| :-- | --: | --: | --: | --: |",
        (
            f"| **Вікі (`{cfg.wiki_dir}` → `{cfg.wiki_clean_dir}`)** "
            f"| {_fmt_int(wiki_raw.file_count)} → {_fmt_int(wiki_clean.file_count)} `.txt` "
            f"| {_fmt_size(wiki_raw)} "
            f"| {_fmt_size(wiki_clean)} "
            f"| {_fmt_reduction(wiki_raw.total_bytes, wiki_clean.total_bytes)} |"
        ),
        (
            f"| **Квести (`{cfg.quests_dir}` → `{cfg.quests_clean_dir}`)** "
            f"| {_fmt_int(quests_raw.file_count)} → {_fmt_int(quests_clean.file_count)} `.json` "
            f"| {_fmt_size(quests_raw)} "
            f"| {_fmt_size(quests_clean)} "
            f"| {_fmt_reduction(quests_raw.total_bytes, quests_clean.total_bytes)} |"
        ),
        (
            f"| **Квести після збагачення (`{cfg.quests_enriched_dir}`)** "
            f"| {_fmt_int(quests_enriched.file_count)} `.json` "
            f"| -- "
            f"| {_fmt_size(quests_enriched)} "
            f"| -- |"
        ),
        (
            f"| **Разом (до → після очищення)** "
            f"| **{_fmt_int(total_raw.file_count)} → {_fmt_int(total_clean.file_count)}** "
            f"| **{_fmt_size(total_raw)}** "
            f"| **{_fmt_size(total_clean)}** "
            f"| **{_fmt_reduction(total_raw.total_bytes, total_clean.total_bytes)}** |"
        ),
        "",
        "## 2. Статистика чанків",
        "",
        "| Набір чанків | Кількість чанків | Загальний обсяг тексту | Середній розмір (симв.) | Середній розмір (слів) | Мін / Макс (симв.) |",
        "| :-- | --: | --: | --: | --: | --: |",
    ]

    for stats in chunk_stats_list:
        lines.append(
            f"| **`{stats.name}`** "
            f"| {_fmt_int(stats.chunk_count)} "
            f"| {_fmt_int(stats.total_chars)} симв. "
            f"| **{_fmt_float(stats.avg_chars)}** "
            f"| {_fmt_float(stats.avg_words)} "
            f"| {_fmt_int(stats.min_chars)} / {_fmt_int(stats.max_chars)} |"
        )

    lines.append(
        f"| **Усього** "
        f"| **{_fmt_int(overall_chunks.chunk_count)}** "
        f"| **{_fmt_int(overall_chunks.total_chars)} симв.** "
        f"| **{_fmt_float(overall_chunks.avg_chars)}** "
        f"| **{_fmt_float(overall_chunks.avg_words)}** "
        f"| **{_fmt_int(overall_chunks.min_chars)} / {_fmt_int(overall_chunks.max_chars)}** |"
    )

    lines.extend([
        "",
        f"## 3. Найчастіші слова у чанках (Топ-{top_n})",
        "",
        "| № | Слово | Частота |",
        "| --: | :-- | --: |",
    ])
    for idx, (word, freq) in enumerate(word_counter.most_common(top_n), start=1):
        lines.append(f"| {idx} | `{word}` | {_fmt_int(freq)} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Збір статистики для Data Card корпусу GTNH.")
    parser.add_argument("--top", type=int, default=20, help="Кількість найчастіших слів (за замовчуванням 20).")
    parser.add_argument("--output", type=Path, default=None, help="Опціональний шлях для збереження Markdown-звіту.")
    args = parser.parse_args()

    markdown = build_data_card_markdown(top_n=args.top)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
        print(f"Data card saved -> {args.output}")
    else:
        print(markdown)


if __name__ == "__main__":
    main()
