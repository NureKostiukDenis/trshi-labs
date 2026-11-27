import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.clean_wiki import clean_wikitext_styling  # noqa: E402
from pipeline.wiki_tables import (  # noqa: E402
    _expand_spans,
    _find_innermost_table,
    _format_markdown_table,
    _parse_cell,
    _parse_wikitable,
    _split_outside_brackets,
    _unwrap_layout_table,
    convert_wikitables_to_markdown,
)

POLLUTION_RAW_PATH = ROOT_DIR / "data" / "wiki" / "Pollution.txt"
POLLUTION_CLEAN_PATH = ROOT_DIR / "data" / "wiki_clean" / "Pollution.txt"

ROCKET_WIKITABLE = """{| class="wikitable"
| style="background-color:#12364B; color:white;" |Rocket Tier
| style="background-color:#12364B; color:white;" |While ignited
| style="background-color:#12364B; color:white;" |While flying
|-
| Tier 1 || 100 || 10,000
|-
| Tier 2 || 200 || 20,000
|-
| Cargo || 200 || 20,000
|-
| Tier 3 || 400 || 40,000
|-
| Tier 4 || 800 || 80,000
|-
| Tier 5 || 1,600 || 160,000
|-
| Tier 6 || 3,200 || 320,000
|-
| Tier 7 || 6,400 || 640,000
|-
| Tier 8 || 12,800 || 1,280,000
|}"""

ROCKET_MARKDOWN = """| Rocket Tier | While ignited | While flying |
| --- | --- | --- |
| Tier 1 | 100 | 10,000 |
| Tier 2 | 200 | 20,000 |
| Cargo | 200 | 20,000 |
| Tier 3 | 400 | 40,000 |
| Tier 4 | 800 | 80,000 |
| Tier 5 | 1,600 | 160,000 |
| Tier 6 | 3,200 | 320,000 |
| Tier 7 | 6,400 | 640,000 |
| Tier 8 | 12,800 | 1,280,000 |"""

MUFFLER_WIKITABLE = """{| class="wikitable"
| style="background-color:#12364B; color:white;" |Muffler Tier
| style="background-color:#12364B; color:white;" |Basic Muffler
| style="background-color:#12364B; color:white;" |Advanced Muffler
|-
| LV || 100% || 95%
|-
| MV || 87% || 64%
|-
| HV || 75% || 40%
|-
| EV || 62% || 26%
|-
| IV || 50% || 16% [1]
|-
| LuV || 37% || 10% [1]
|-
| ZPM || 25% || 6% [1]
|-
| UV || 12% || 4% [1]
|-
| UHV || 0% || 0% [1,2]
|}"""

MUFFLER_MARKDOWN = """| Muffler Tier | Basic Muffler | Advanced Muffler |
| --- | --- | --- |
| LV | 100% | 95% |
| MV | 87% | 64% |
| HV | 75% | 40% |
| EV | 62% | 26% |
| IV | 50% | 16% [1] |
| LuV | 37% | 10% [1] |
| ZPM | 25% | 6% [1] |
| UV | 12% | 4% [1] |
| UHV | 0% | 0% [1,2] |"""


@pytest.mark.parametrize(
    ("text", "delimiter", "expected"),
    [
        (" Tier 1 || 100 || 10,000", "||", [" Tier 1 ", " 100 ", " 10,000"]),
        (" IV || 50% || 16% <sup>[1]</sup>", "||", [" IV ", " 50% ", " 16% <sup>[1]</sup>"]),
        (
            ' style="background-color:#12364B; color:white;" |Rocket Tier',
            "|",
            [' style="background-color:#12364B; color:white;" ', "Rocket Tier"],
        ),
        (
            " [[Medium Voltage (MV)|MV]] || 87% || 64%",
            "||",
            [" [[Medium Voltage (MV)|MV]] ", " 87% ", " 64%"],
        ),
    ],
)
def test_split_outside_brackets(text: str, delimiter: str, expected: list[str]) -> None:
    assert _split_outside_brackets(text, delimiter) == expected


@pytest.mark.parametrize(
    ("raw_cell", "expected"),
    [
        (
            ' style="background-color:#12364B; color:white;" |Rocket Tier',
            (1, 1, "Rocket Tier"),
        ),
        (" Tier 1 ", (1, 1, "Tier 1")),
        (' rowspan="2" | 200', (2, 1, "200")),
        (' colspan="2" style="text-align:center;" | Muffler Efficiency', (1, 2, "Muffler Efficiency")),
    ],
)
def test_parse_cell(raw_cell: str, expected: tuple[int, int, str]) -> None:
    assert _parse_cell(raw_cell) == expected


@pytest.mark.parametrize(
    ("table_text", "expected_caption", "expected_rows"),
    [
        (
            '{| class="wikitable"\n'
            '| style="background-color:#12364B; color:white;" |Rocket Tier\n'
            '| style="background-color:#12364B; color:white;" |While ignited\n'
            '| style="background-color:#12364B; color:white;" |While flying\n'
            "|-\n"
            "| Tier 1 || 100 || 10,000\n"
            "|}",
            None,
            [
                [(1, 1, "Rocket Tier"), (1, 1, "While ignited"), (1, 1, "While flying")],
                [(1, 1, "Tier 1"), (1, 1, "100"), (1, 1, "10,000")],
            ],
        ),
        (
            '{| class="wikitable"\n'
            "|+ Muffler Hatches\n"
            "! Muffler Tier !! Basic Muffler !! Advanced Muffler\n"
            "|-\n"
            "| LV || 100% || 95%\n"
            "|}",
            "Muffler Hatches",
            [
                [(1, 1, "Muffler Tier"), (1, 1, "Basic Muffler"), (1, 1, "Advanced Muffler")],
                [(1, 1, "LV"), (1, 1, "100%"), (1, 1, "95%")],
            ],
        ),
    ],
)
def test_parse_wikitable(
    table_text: str,
    expected_caption: str | None,
    expected_rows: list[list[tuple[int, int, str]]],
) -> None:
    caption, rows = _parse_wikitable(table_text.splitlines())
    assert caption == expected_caption
    assert rows == expected_rows


@pytest.mark.parametrize(
    ("raw_rows", "expected_grid"),
    [
        (
            [
                [(1, 1, "Rocket Tier"), (1, 1, "While ignited"), (1, 1, "While flying")],
                [(1, 1, "Tier 2"), (2, 1, "200"), (2, 1, "20,000")],
                [(1, 1, "Cargo")],
            ],
            [
                ["Rocket Tier", "While ignited", "While flying"],
                ["Tier 2", "200", "20,000"],
                ["Cargo", "200", "20,000"],
            ],
        ),
        (
            [
                [(1, 1, "Muffler Tier"), (1, 2, "Efficiency")],
                [(1, 1, "UHV"), (1, 1, "0%"), (1, 1, "0% [1,2]")],
            ],
            [
                ["Muffler Tier", "Efficiency", "Efficiency"],
                ["UHV", "0%", "0% [1,2]"],
            ],
        ),
    ],
)
def test_expand_spans(
    raw_rows: list[list[tuple[int, int, str]]],
    expected_grid: list[list[str]],
) -> None:
    assert _expand_spans(raw_rows) == expected_grid


@pytest.mark.parametrize(
    ("caption", "grid", "expected_lines"),
    [
        (
            None,
            [
                ["Rocket Tier", "While ignited", "While flying"],
                ["Tier 1", "100", "10,000"],
            ],
            [
                "| Rocket Tier | While ignited | While flying |",
                "| --- | --- | --- |",
                "| Tier 1 | 100 | 10,000 |",
            ],
        ),
        (
            "Muffler Efficiency",
            [
                ["Muffler Tier", "Basic Muffler", "Advanced Muffler"],
                ["LV", "100%", "95%"],
            ],
            [
                "Muffler Efficiency",
                "| Muffler Tier | Basic Muffler | Advanced Muffler |",
                "| --- | --- | --- |",
                "| LV | 100% | 95% |",
            ],
        ),
    ],
)
def test_format_markdown_table(
    caption: str | None,
    grid: list[list[str]],
    expected_lines: list[str],
) -> None:
    assert _format_markdown_table(caption, grid) == expected_lines


@pytest.mark.parametrize(
    ("layout_lines", "expected"),
    [
        (
            [
                '{| border="0"',
                "| Rocket Pollution",
                "| Rocket Tier | While ignited | While flying |",
                "| --- | --- | --- |",
                "| Tier 1 | 100 | 10,000 |",
                "|}",
            ],
            [
                "Rocket Pollution",
                "| Rocket Tier | While ignited | While flying |",
                "| --- | --- | --- |",
                "| Tier 1 | 100 | 10,000 |",
            ],
        ),
        (
            [
                '{| border="0"',
                '| style="vertical-align:top;" | Muffler summary',
                "|}",
            ],
            ["Muffler summary"],
        ),
    ],
)
def test_unwrap_layout_table(layout_lines: list[str], expected: list[str]) -> None:
    assert _unwrap_layout_table(layout_lines) == expected


@pytest.mark.parametrize(
    ("lines", "expected_span"),
    [
        (
            [
                "Rocket launches also cause a large amount of pollution:",
                '{| class="wikitable"',
                "| Tier 1 || 100 || 10,000",
                "|}",
            ],
            (1, 4),
        ),
        (
            [
                '{| border="0"',
                "| Outer",
                '{| class="wikitable"',
                "| LV || 100% || 95%",
                "|}",
                "|}",
            ],
            (2, 5),
        ),
        (
            ["Pollution is a chunk-based effect."],
            None,
        ),
    ],
)
def test_find_innermost_table(
    lines: list[str],
    expected_span: tuple[int, int] | None,
) -> None:
    assert _find_innermost_table(lines) == expected_span


@pytest.mark.parametrize(
    ("raw_table", "expected_markdown"),
    [
        (ROCKET_WIKITABLE, ROCKET_MARKDOWN),
        (MUFFLER_WIKITABLE, MUFFLER_MARKDOWN),
        (
            '{| class="wikitable"\n'
            "! Rocket Tier !! While ignited !! While flying\n"
            "|-\n"
            '| Tier 2 || rowspan="2" | 200 || rowspan="2" | 20,000\n'
            "|-\n"
            "| Cargo\n"
            "|}",
            "| Rocket Tier | While ignited | While flying |\n"
            "| --- | --- | --- |\n"
            "| Tier 2 | 200 | 20,000 |\n"
            "| Cargo | 200 | 20,000 |",
        ),
        (
            '{| border="0"\n'
            '| style="vertical-align:top;" |\n'
            '{| class="wikitable"\n'
            "| Muffler Tier || Basic Muffler || Advanced Muffler\n"
            "|-\n"
            "| LV || 100% || 95%\n"
            "|}\n"
            "|}",
            "| Muffler Tier | Basic Muffler | Advanced Muffler |\n"
            "| --- | --- | --- |\n"
            "| LV | 100% | 95% |",
        ),
    ],
)
def test_convert_wikitables_to_markdown(raw_table: str, expected_markdown: str) -> None:
    assert convert_wikitables_to_markdown(raw_table) == expected_markdown


@pytest.mark.parametrize(
    "expected_table",
    [
        ROCKET_MARKDOWN,
        MUFFLER_MARKDOWN,
    ],
)
def test_pollution_tables_match_cleaned_wiki_file(expected_table: str) -> None:
    raw_text = POLLUTION_RAW_PATH.read_text(encoding="utf-8")
    cleaned_from_pipeline = clean_wikitext_styling(raw_text)
    cleaned_on_disk = POLLUTION_CLEAN_PATH.read_text(encoding="utf-8")

    assert expected_table in cleaned_on_disk
    assert expected_table in cleaned_from_pipeline
