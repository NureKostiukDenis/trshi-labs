import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.chunking.wiki_chunking import _linearize_markdown_table  # noqa: E402
from pipeline.clean_wiki import (  # noqa: E402
    BR_PATTERN,
    HTML_COMMENT_PATTERN,
    STYLE_TAG_OPEN_CLOSE,
    _remove_external_links,
    _remove_file_links,
    _replace_gallery_tags,
    _replace_ref_tags,
    _unwrap_color_templates,
    _unwrap_infobox_templates,
    _unwrap_wikilinks,
    clean_wikitext_styling,
)

STEAM_AGE_PATH = ROOT_DIR / "data" / "wiki" / "Steam Age.txt"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Steam is hot.<!-- verify heat limit --> Wooden pipes are perfectly fine for transporting water.",
            "Steam is hot. Wooden pipes are perfectly fine for transporting water.",
        ),
        (
            "<!--\nTODO: update for GTNH 2.9\n-->The Coal Boiler is your first boiler.",
            "The Coal Boiler is your first boiler.",
        ),
        (
            "Fluids in GregTech are measured using the following units:",
            "Fluids in GregTech are measured using the following units:",
        ),
    ],
)
def test_html_comment_removal(raw: str, expected: str) -> None:
    assert HTML_COMMENT_PATTERN.sub("", raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Steam powers these machines at a rate of {{Color|orange|2 L of steam per 1 EU}}.",
            "Steam powers these machines at a rate of 2 L of steam per 1 EU.",
        ),
        (
            "{{Color|red|text=Do not use wooden pipes for steam!}}",
            "Do not use wooden pipes for steam!",
        ),
        (
            "Minecraft runs at {{nowrap|20 ticks per second (/t)}}.",
            "Minecraft runs at 20 ticks per second (/t).",
        ),
        (
            "For example: 6 L/t × 20 t/s = 120 L/s.{{clear}}",
            "For example: 6 L/t × 20 t/s = 120 L/s.{{clear}}",
        ),
    ],
)
def test_unwrap_color_templates(raw: str, expected: str) -> None:
    assert _unwrap_color_templates(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "<gallery>\nFile:Gregtech Machines Simple.jpg|A simple arrangement of steam machines.\n</gallery>",
            "A simple arrangement of steam machines.",
        ),
        (
            "<gallery>\n"
            "File:Gregtech Boiler Simple.jpg|A basic setup using high pressure coal boilers.\n"
            "File:BasicSteamPipeBuffer.png|alt=a 3x3 dark wood water tank feeding wooden fluid pipes to three orange and brick coal boilers, connected to more bronze pipes that lead to three steam tier single block machines, connecting to their bottom sides.|[[Water Tank]], Coal Boilers and machines.\n"
            "File:BasicSteamRCTankBuffer.png|alt=Dark brown wooden water tank on fence legs, feeding water via wooden fluid pipes into three bronze solar boilers.  Orange bronze pipes connect the boilers to a white 3x5 tank with glass windows.  Lower bronze pipe on the other side connects to machines.|Solar boilers, with a [[Railcraft Tank]] as a buffer.\n"
            "File:SteamSetupNoWaterPipes.jpg|alt=Dark brown wooden water tank on fence legs, feeding water via wooden fluid pipes into three bronze coal boilers. The coal boilers feed into bronze pipes connected to three steam machines.|Coal Boilers, using [[Water Tank]]'s auto-output.\n"
            "</gallery>",
            "A basic setup using high pressure coal boilers.\n"
            "a 3x3 dark wood water tank feeding wooden fluid pipes to three orange and brick coal boilers, connected to more bronze pipes that lead to three steam tier single block machines, connecting to their bottom sides. [[Water Tank]], Coal Boilers and machines.\n"
            "Dark brown wooden water tank on fence legs, feeding water via wooden fluid pipes into three bronze solar boilers.  Orange bronze pipes connect the boilers to a white 3x5 tank with glass windows.  Lower bronze pipe on the other side connects to machines. Solar boilers, with a [[Railcraft Tank]] as a buffer.\n"
            "Dark brown wooden water tank on fence legs, feeding water via wooden fluid pipes into three bronze coal boilers. The coal boilers feed into bronze pipes connected to three steam machines. Coal Boilers, using [[Water Tank]]'s auto-output.",
        ),
        (
            "== Steam Machines ==\n"
            "<gallery>\n"
            "File:Gregtech Machines Simple.jpg|A simple arrangement of steam machines.\n"
            "</gallery>A '''Steam Machine''' is a single-block device.",
            "== Steam Machines ==\n"
            "A simple arrangement of steam machines.A '''Steam Machine''' is a single-block device.",
        ),
    ],
)
def test_replace_gallery_tags(raw: str, expected: str) -> None:
    assert _replace_gallery_tags(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "[[File:TooltipBronzeFluidPipe.png|thumb|alt=Black tooltip for Bronze Fluid Pipe stating a Fluid Capacity of 2,400 liters per second and a heat limit of 2,000 K.|Hover over pipes to see a tooltip.]]Machines in this tier are powered by '''steam'''.",
            "Black tooltip for Bronze Fluid Pipe stating a Fluid Capacity of 2,400 liters per second and a heat limit of 2,000 K. Hover over pipes to see a tooltip. Machines in this tier are powered by '''steam'''.",
        ),
        (
            "[[File:ExplodingSteamPipes.gif|thumb|alt=short animation of a dark brown wood pipe leaking white steam, then exploding and catching the nearby boiler on fire.|Do ''not'' use wooden pipes for steam!]]",
            "short animation of a dark brown wood pipe leaking white steam, then exploding and catching the nearby boiler on fire. Do ''not'' use wooden pipes for steam! ",
        ),
        (
            "[[File:TooltipBronzeFluidPipe.png|thumb|250px]]Steam is hot.",
            "Steam is hot.",
        ),
    ],
)
def test_remove_file_links(raw: str, expected: str) -> None:
    assert _remove_file_links(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "{{Infobox|title=Steam Age|image=Gregtech Boiler Simple.jpg|rate=2 L of steam per 1 EU|goal=Electronic Circuit}}",
            "(Title: Steam Age, Rate: 2 L of steam per 1 EU, Goal: Electronic Circuit)\n\n",
        ),
        (
            "{{Infobox|image=Gregtech Machines Simple.jpg}}",
            "",
        ),
        (
            "The Coal Boiler is your first boiler.",
            "The Coal Boiler is your first boiler.",
        ),
    ],
)
def test_unwrap_infobox_templates(raw: str, expected: str) -> None:
    assert _unwrap_infobox_templates(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "unlocked once you craft a Coal Boiler and complete the [[Stone Age]].",
            "unlocked once you craft a Coal Boiler and complete the Stone Age.",
        ),
        (
            "craft a Steam Turbine and break into [[Low Voltage (LV)]].",
            "craft a Steam Turbine and break into Low Voltage (LV).",
        ),
        (
            "which is generated by [[#Boilers|boilers]] combining heat and water.",
            "which is generated by boilers combining heat and water.",
        ),
        (
            "use a seared tank from [[Tinkers Tools|TiC]] to carry lava",
            "use a seared tank from TiC to carry lava",
        ),
        (
            "Railcraft also offers a set of [[Railcraft Boiler|multiblock boilers]] that produce steam",
            "Railcraft also offers a set of multiblock boilers that produce steam",
        ),
        (
            "[[Category:Tiers]]\n[[Category:Steam Age|!]]",
            "[[Category:Tiers]]\n[[Category:Steam Age|!]]",
        ),
    ],
)
def test_unwrap_wikilinks(raw: str, expected: str) -> None:
    assert _unwrap_wikilinks(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Every Minecraft [https://minecraft.wiki/w/Chunk chunk] has an associated pollution amount.",
            "Every Minecraft chunk has an associated pollution amount.",
        ),
        (
            "connect the device to a [https://www.curseforge.com/minecraft/mc-mods/nuclear-control-2 Nuclear Control] Information Panel",
            "connect the device to a Nuclear Control Information Panel",
        ),
        (
            "See [https://wiki.gtnewhorizons.com/wiki/Steam_Age] for details.",
            "See  for details.",
        ),
        (
            "Join Discord at https://discord.gg/FNRQjmr.",
            "Join Discord at .",
        ),
        (
            "Steam powers these machines at a rate of 2 L of steam per 1 EU.",
            "Steam powers these machines at a rate of 2 L of steam per 1 EU.",
        ),
    ],
)
def test_remove_external_links(raw: str, expected: str) -> None:
    assert _remove_external_links(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Boilers convert water into steam at a rate of 1 L of Water = 160 L of Steam.<ref>Applies to GT singleblock boilers.</ref>",
            "Boilers convert water into steam at a rate of 1 L of Water = 160 L of Steam. (Applies to GT singleblock boilers.)",
        ),
        (
            'One bucket of lava is equivalent to 200,000 L of steam at full heat.<ref name="lava" /><references />',
            "One bucket of lava is equivalent to 200,000 L of steam at full heat.",
        ),
        (
            "The Alloy Smelter serves two purposes:",
            "The Alloy Smelter serves two purposes:",
        ),
    ],
)
def test_replace_ref_tags(raw: str, expected: str) -> None:
    assert _replace_ref_tags(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "1 mB (millibucket) = 1 Liter (L)<br>1 Bucket = 1000 L = 1 Cubic Meter",
            "1 mB (millibucket) = 1 Liter (L) 1 Bucket = 1000 L = 1 Cubic Meter",
        ),
        (
            "Steam Input - Any side except the front.<br/>Item Input - Any side except the front.",
            "Steam Input - Any side except the front. Item Input - Any side except the front.",
        ),
        (
            "Prior to version 2.8.0, Obzinite was Alumite instead<div/>",
            "Prior to version 2.8.0, Obzinite was Alumite instead ",
        ),
    ],
)
def test_br_pattern(raw: str, expected: str) -> None:
    assert BR_PATTERN.sub(" ", raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            '<span style="color:red">Do not use wooden pipes for steam</span>',
            "Do not use wooden pipes for steam",
        ),
        (
            "<b>High Pressure Coal Boiler</b> produces <small>15 L/t (300 L/s)</small> of steam.",
            "High Pressure Coal Boiler produces 15 L/t (300 L/s) of steam.",
        ),
        (
            '<div class="notice">Exhaust Vent - Indicated by a grey square.</div>',
            "Exhaust Vent - Indicated by a grey square.",
        ),
    ],
)
def test_style_tag_open_close(raw: str, expected: str) -> None:
    assert STYLE_TAG_OPEN_CLOSE.sub("", raw) == expected


def test_clean_wikitext_styling_on_steam_age_page() -> None:
    raw = STEAM_AGE_PATH.read_text(encoding="utf-8")
    cleaned = clean_wikitext_styling(raw)

    assert "<gallery>" not in cleaned
    assert "</gallery>" not in cleaned
    assert "[[File:" not in cleaned
    assert "[[#Boilers|boilers]]" not in cleaned
    assert "'''Steam Age'''" not in cleaned

    assert "The Steam Age is the second technological age in GregTech: New Horizons" in cleaned
    assert "Hover over pipes to see a tooltip." in cleaned
    assert "A simple arrangement of steam machines." in cleaned
    assert "which is generated by boilers combining heat and water." in cleaned
    assert "[[Category:Tiers]]" in cleaned
    assert "[[Category:Steam Age|!]]" in cleaned


@pytest.mark.parametrize(
    ("table_lines", "expected_rows"),
    [
        (
            [
                "| Bee (Species name as listed in NEI, suffixed with 'princess' or 'drone'. All bees will be attributed to Forestry.) | Tier (Bees are marked with the earliest tier they're available, with normal pack progression.) | Produces (Specialty products will only be generated if the Queen is jubilant.) |",
                "| --- | --- | --- |",
                "| Abandoned | HV | Forgotten Comb (24%) |",
            ],
            ["(Bee: Abandoned | Tier: HV | Produces: Forgotten Comb (24%))"],
        ),
        (
            [
                "| Bee (Species name (ExB) Extra Bees / (GTNH) pack exclusive) | Tier (Earliest tier (LV/MV/HV) available) | Produces (Specialty products (italics, S:) only in preferred climate) |",
                "| --- | --- | --- |",
                "| Iron | LV | Ferrous Comb (15%) |",
            ],
            ["(Bee: Iron | Tier: LV | Produces: Ferrous Comb (15%))"],
        ),
        (
            [
                "| Output Hatch (K) | Minimum | Flow (L/t) |",
                "| --- | --- | --- |",
                "| ULV (8,000 L) | 3,874 L | 120 |",
            ],
            ["(Output Hatch (K): ULV (8,000 L) | Minimum: 3,874 L | Flow (L/t): 120)"],
        ),
        (
            [
                "| Rocket Tier | While ignited | While flying |",
                "| --- | --- | --- |",
                "| Tier 1 | 100 | 10,000 |",
            ],
            ["(Rocket Tier: Tier 1 | While ignited: 100 | While flying: 10,000)"],
        ),
        (
            [
                "| Bee: Species name in NEI | Tier: Earliest available | Produces: Main comb |",
                "| --- | --- | --- |",
                "| Agrarian | LV | Wheaty Comb |",
            ],
            ["(Bee: Agrarian | Tier: LV | Produces: Wheaty Comb)"],
        ),
    ],
)
def test_linearize_markdown_table_excessive_headers(
    table_lines: list[str],
    expected_rows: list[str],
) -> None:
    assert _linearize_markdown_table(table_lines) == expected_rows
