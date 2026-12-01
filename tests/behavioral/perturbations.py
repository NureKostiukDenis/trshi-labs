import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol, Self, runtime_checkable

DEFAULT_ACRONYMS_PATH = Path("data/wiki_clean/Acronyms and Nicknames.txt")
ACRONYM_LINE_PATTERN = re.compile(r"^\*\s*([^:\n-]+?)\s*(?::|-)\s*(.+)$")

GTNH_TIERS: tuple[str, ...] = (
    "Steam Age",
    "ULV",
    "LV",
    "MV",
    "HV",
    "EV",
    "IV",
    "LuV",
    "ZPM",
    "UV",
    "UHV",
    "UEV",
    "UIV",
    "UMV",
    "UXV",
    "MAX",
)

# Match longer names first ("Steam Age" before single-word tiers)
TIER_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(GTNH_TIERS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"\b[A-Za-z]{4,}\b")


@runtime_checkable
class PerturbationProtocol(Protocol):
    """Protocol for any pluggable query perturbation."""

    name: str

    def apply(self, text: str) -> str: ...


class TierSwapPerturbation:
    """Replace a GTNH tier (from Steam Age to MAX) with another tier."""

    name: str = "tier_swap"

    def __init__(
        self,
        *,
        target_tier: str | None = None,
        step: int = 1,
        tiers: Sequence[str] = GTNH_TIERS,
    ) -> None:
        self.target_tier = target_tier
        self.step = step
        self.tiers = tuple(tiers)
        self._index_map = {t.lower(): idx for idx, t in enumerate(self.tiers)}

    def apply(self, text: str) -> str:
        def _replace(match: re.Match[str]) -> str:
            found = match.group(1)
            if self.target_tier is not None:
                return self.target_tier
            idx = self._index_map.get(found.lower())
            if idx is None:
                return found
            new_idx = (idx + self.step) % len(self.tiers)
            return self.tiers[new_idx]

        return TIER_PATTERN.sub(_replace, text, count=1)


class WordSwapPerturbation:
    """Replace a specific word or phrase with a replacement phrase (case-insensitive)."""

    name: str = "word_swap"

    def __init__(self, source: str, replacement: str) -> None:
        self.source = source
        self.replacement = replacement
        self._pattern = re.compile(rf"\b{re.escape(source)}\b", re.IGNORECASE)

    def apply(self, text: str) -> str:
        return self._pattern.sub(self.replacement, text, count=1)


def load_acronyms_from_wiki(path: Path = DEFAULT_ACRONYMS_PATH) -> dict[str, str]:
    """Parse '* ACRONYM: Full Name...' entries from Acronyms and Nicknames.txt."""
    if not path.exists():
        return {}

    mapping: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        match = ACRONYM_LINE_PATTERN.match(line)
        if not match:
            continue

        raw_keys, raw_desc = match.group(1).strip(), match.group(2).strip()
        # Extract the clean full name before the first sentence/clause separator
        full_name = re.split(r"[.,(]", raw_desc, maxsplit=1)[0].strip()
        if not (3 <= len(full_name) <= 60) or " is " in full_name.lower():
            continue

        for alias in raw_keys.split("/"):
            acronym = alias.strip()
            if len(acronym) < 2 or "*" in acronym:
                continue
            mapping.setdefault(acronym, full_name)

    return mapping


class AcronymPerturbation:
    """Expand GTNH acronyms to full names or collapse full names into acronyms."""

    name: str = "acronym"

    def __init__(
        self,
        *,
        mode: Literal["expand", "collapse", "auto"] = "auto",
        acronyms_path: Path = DEFAULT_ACRONYMS_PATH,
        acronyms: dict[str, str] | None = None,
    ) -> None:
        self.mode = mode
        self.acronym_to_full: dict[str, str] = (
            dict(acronyms) if acronyms is not None else load_acronyms_from_wiki(acronyms_path)
        )
        # Prefer the shortest clean acronym when multiple aliases map to the same full name
        self.full_to_acronym: dict[str, str] = {}
        for acr, full in self.acronym_to_full.items():
            key = full.lower()
            if key not in self.full_to_acronym or len(acr) < len(self.full_to_acronym[key]):
                self.full_to_acronym[key] = acr

        # Precompile longest-first patterns
        if self.acronym_to_full:
            ordered_acr = sorted(self.acronym_to_full.keys(), key=len, reverse=True)
            self._expand_pattern: re.Pattern[str] | None = re.compile(
                r"(?<!\w)(" + "|".join(re.escape(a) for a in ordered_acr) + r")(?!\w)"
            )
        else:
            self._expand_pattern = None

        if self.full_to_acronym:
            ordered_full = sorted(
                {full for full in self.acronym_to_full.values()},
                key=len,
                reverse=True,
            )
            self._collapse_pattern: re.Pattern[str] | None = re.compile(
                r"\b(" + "|".join(re.escape(f) for f in ordered_full) + r")\b",
                re.IGNORECASE,
            )
        else:
            self._collapse_pattern = None

    def expand(self, text: str) -> str:
        """Replace GTNH acronyms with their full names (case-sensitive to avoid common words like 'at')."""
        if self._expand_pattern is None:
            return text
        return self._expand_pattern.sub(lambda m: self.acronym_to_full[m.group(1)], text)

    def collapse(self, text: str) -> str:
        """Replace full GTNH names with their corresponding acronyms."""
        if self._collapse_pattern is None:
            return text
        return self._collapse_pattern.sub(lambda m: self.full_to_acronym[m.group(1).lower()], text)

    def apply(self, text: str) -> str:
        if self.mode == "expand":
            return self.expand(text)
        if self.mode == "collapse":
            return self.collapse(text)
        collapsed = self.collapse(text)
        return collapsed if collapsed != text else self.expand(text)


class TypoPerturbation:
    """Introduce deterministic realistic typos (adjacent char swap or drop) into alphabetic words."""

    name: str = "typo"

    def __init__(
        self,
        *,
        num_typos: int = 1,
        min_word_len: int = 4,
        seed: int = 42,
    ) -> None:
        self.num_typos = max(1, num_typos)
        self.min_word_len = max(4, min_word_len)
        self.seed = seed

    @staticmethod
    def _corrupt_word(word: str, rng: random.Random) -> str:
        if len(word) < 4:
            return word
        # Prefer swapping two adjacent inner characters (preserves word boundaries)
        pos = rng.randint(1, len(word) - 3)
        if word[pos] != word[pos + 1]:
            return word[:pos] + word[pos + 1] + word[pos] + word[pos + 2 :]
        # Fallback: drop one inner character
        return word[:pos] + word[pos + 1 :]

    def apply(self, text: str) -> str:
        matches = [m for m in WORD_PATTERN.finditer(text) if len(m.group(0)) >= self.min_word_len]
        if not matches:
            return text

        rng = random.Random(self.seed)
        chosen = rng.sample(matches, k=min(self.num_typos, len(matches)))
        result = text
        # Apply from right to left so character offsets stay valid
        for match in sorted(chosen, key=lambda m: m.start(), reverse=True):
            corrupted = self._corrupt_word(match.group(0), rng)
            result = result[: match.start()] + corrupted + result[match.end() :]
        return result


class QueryPerturber:
    """Extensible registry and runner for CheckList query perturbations."""

    def __init__(
        self,
        perturbations: Sequence[PerturbationProtocol] | None = None,
    ) -> None:
        self._perturbations: dict[str, PerturbationProtocol] = {}
        for p in perturbations or ():
            self.register(p)

    def register(self, perturbation: PerturbationProtocol) -> Self:
        """Register a new perturbation by its `name`."""
        self._perturbations[perturbation.name] = perturbation
        return self

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._perturbations.keys())

    def apply(
        self,
        text: str,
        *,
        names: Sequence[str] | None = None,
    ) -> str:
        """Apply selected (or all) registered perturbations sequentially."""
        selected = self._perturbations.keys() if names is None else names
        result = text
        for name in selected:
            result = self._perturbations[name].apply(result)
        return result

    def generate(self, text: str) -> dict[str, str]:
        """Generate one perturbed variant per registered perturbation."""
        return {name: p.apply(text) for name, p in self._perturbations.items()}
