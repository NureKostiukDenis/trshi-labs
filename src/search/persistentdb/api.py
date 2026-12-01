from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ItemDetails:
    """Normalized item metadata from the nesql 'item' table."""

    nesql_id: str
    localized_name: str
    mod_id: str
    internal_name: str
    item_damage: int
    tooltip: str
    aspects: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecipeSummary:
    """Compact recipe representation combining recipe, recipe_type, and greg_tech_recipe."""

    recipe_id: str
    recipe_type: str
    category: str
    output_name: str
    output_amount: int
    output_probability: float
    inputs: tuple[str, ...]
    fluid_inputs: tuple[str, ...] = ()
    voltage: int | None = None
    voltage_tier: str | None = None
    duration_ticks: int | None = None
    requires_cleanroom: bool = False
    requires_low_gravity: bool = False


@dataclass(frozen=True)
class MobDropInfo:
    """Mob drop entry from mob_info_drops + mob."""

    mob_name: str
    item_name: str
    probability: float
    stack_size: int
    player_only: bool
    drop_type: str


@runtime_checkable
class PersistentDBProtocol(Protocol):
    """Protocol for persistent relational database access (items, recipes, mob drops)."""

    def get_item_details(self, item_id_or_name: str) -> ItemDetails | None: ...

    def get_item_recipes(
        self,
        item_id_or_name: str,
        *,
        limit: int = 5,
        recipe_type: str | None = None,
    ) -> list[RecipeSummary]: ...

    def get_mob_drops(
        self,
        item_id_or_name: str,
        *,
        limit: int = 5,
    ) -> list[MobDropInfo]: ...
