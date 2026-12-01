from typing import Any

from src.config import DatabaseConfig, get_db_connection
from src.search.persistentdb.api import ItemDetails, MobDropInfo, RecipeSummary


class PostgresDB:
    """PostgreSQL implementation of PersistentDBProtocol for the GTNH nesql database."""

    def __init__(self, db_config: DatabaseConfig) -> None:
        self.db_config = db_config

    @staticmethod
    def _normalize_recipe_type(recipe_type: str | None) -> str | None:
        if not recipe_type:
            return None
        cleaned = recipe_type.strip().lower()
        if not cleaned:
            return None
        if any(tok in cleaned for tok in ("crafting table", "workbench", "верстак", "shaped", "shapeless")):
            return "crafting"
        return cleaned

    @staticmethod
    def _resolve_item_ids(
        cursor: Any,
        item_id_or_name: str,
        *,
        max_candidates: int = 5,
    ) -> list[str]:
        """Resolve an item ID or localized name to one or more candidate nesql item IDs (handles homonyms like Tank)."""
        key = item_id_or_name.strip()
        if not key:
            return []

        if key.startswith("i~"):
            cursor.execute("SELECT id FROM item WHERE id = %s LIMIT 1", (key,))
            row = cursor.fetchone()
            return [str(row[0])] if row else []

        candidates: list[str] = []
        cursor.execute(
            "SELECT id FROM item WHERE LOWER(localized_name) = LOWER(%s) ORDER BY LENGTH(id) LIMIT %s",
            (key, max_candidates),
        )
        for row in cursor.fetchall():
            cid = str(row[0])
            if cid not in candidates:
                candidates.append(cid)

        if len(candidates) < max_candidates:
            cursor.execute(
                "SELECT id FROM item WHERE localized_name ILIKE %s ORDER BY LENGTH(localized_name), LENGTH(id) LIMIT %s",
                (f"%{key}%", max_candidates),
            )
            for row in cursor.fetchall():
                cid = str(row[0])
                if cid not in candidates:
                    candidates.append(cid)
                if len(candidates) >= max_candidates:
                    break

        return candidates

    @classmethod
    def _resolve_item_id(cls, cursor: Any, item_id_or_name: str) -> str | None:
        ids = cls._resolve_item_ids(cursor, item_id_or_name, max_candidates=1)
        return ids[0] if ids else None

    def get_item_details(self, item_id_or_name: str) -> ItemDetails | None:
        """Fetch item tooltip, core metadata, and Thaumcraft aspects by nesql ID or localized name."""
        with get_db_connection(self.db_config) as conn:
            cursor = conn.cursor()
            item_id = self._resolve_item_id(cursor, item_id_or_name)
            if not item_id:
                return None

            cursor.execute(
                """
                SELECT id, localized_name, mod_id, internal_name, item_damage, tooltip
                FROM item
                WHERE id = %s
                LIMIT 1
                """,
                (item_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None

            cursor.execute(
                """
                SELECT a.name, ae.amount
                FROM aspect_entry ae
                JOIN aspect a ON a.id = ae.aspect_id
                WHERE ae.item_id = %s
                ORDER BY ae.amount DESC, a.name ASC
                """,
                (item_id,),
            )
            aspects = tuple(f"{a_name} x{int(amount or 1)}" for a_name, amount in cursor.fetchall() if a_name)

            return ItemDetails(
                nesql_id=str(row[0]),
                localized_name=str(row[1] or "").strip(),
                mod_id=str(row[2] or ""),
                internal_name=str(row[3] or ""),
                item_damage=int(row[4] or 0),
                tooltip=str(row[5] or "").strip(),
                aspects=aspects,
            )

    def get_item_recipes(
        self,
        item_id_or_name: str,
        *,
        limit: int = 5,
        recipe_type: str | None = None,
    ) -> list[RecipeSummary]:
        """Fetch up to `limit` crafting/machine recipes across candidate items, optionally filtered by recipe_type."""
        with get_db_connection(self.db_config) as conn:
            cursor = conn.cursor()
            candidate_ids = self._resolve_item_ids(cursor, item_id_or_name, max_candidates=5)
            if not candidate_ids:
                return []

            base_select = """
                SELECT r.id, rt.type, rt.category,
                       out_i.localized_name, rio.item_outputs_value_stack_size,
                       rio.item_outputs_value_probability,
                       gtr.voltage, gtr.voltage_tier, gtr.duration,
                       gtr.requires_cleanroom, gtr.requires_low_gravity
                FROM recipe r
                JOIN recipe_type rt ON rt.id = r.recipe_type_id
                JOIN recipe_item_outputs rio ON rio.recipe_id = r.id
                JOIN item out_i ON out_i.id = rio.item_outputs_value_item_id
                LEFT JOIN greg_tech_recipe gtr ON gtr.recipe_id = r.id
                WHERE out_i.id = ANY(%s)
            """
            order_limit = """
                ORDER BY array_position(%s::text[], out_i.id), (gtr.id IS NULL), COALESCE(gtr.voltage, 0) ASC
                LIMIT %s
            """

            norm_type = self._normalize_recipe_type(recipe_type)
            recipe_rows: list[Any] = []
            if norm_type:
                pattern = f"%{norm_type}%"
                cursor.execute(
                    base_select + " AND (rt.type ILIKE %s OR rt.category ILIKE %s) " + order_limit,
                    (candidate_ids, pattern, pattern, candidate_ids, limit),
                )
                recipe_rows = cursor.fetchall()

            if not recipe_rows:
                cursor.execute(
                    base_select + order_limit,
                    (candidate_ids, candidate_ids, limit),
                )
                recipe_rows = cursor.fetchall()

            if not recipe_rows:
                return []

            summaries: list[RecipeSummary] = []
            for row in recipe_rows:
                recipe_id = str(row[0])

                # Item inputs grouped by slot (item_inputs_key)
                cursor.execute(
                    """
                    SELECT rig.item_inputs_key, i.localized_name, igs.item_stacks_stack_size
                    FROM recipe_item_group rig
                    JOIN item_group_item_stacks igs ON igs.item_group_id = rig.item_inputs_id
                    JOIN item i ON i.id = igs.item_stacks_item_id
                    WHERE rig.recipe_id = %s
                    ORDER BY rig.item_inputs_key
                    """,
                    (recipe_id,),
                )
                slot_items: dict[int, list[str]] = {}
                for slot_key, in_name, stack_size in cursor.fetchall():
                    label = f"{in_name} x{int(stack_size or 1)}"
                    bucket = slot_items.setdefault(int(slot_key or 0), [])
                    if label not in bucket and len(bucket) < 2:
                        bucket.append(label)
                inputs = tuple(" / ".join(opts) for _, opts in sorted(slot_items.items()))

                # Fluid inputs
                cursor.execute(
                    """
                    SELECT f.localized_name, fgfs.fluid_stacks_amount
                    FROM recipe_fluid_group rfg
                    JOIN fluid_group_fluid_stacks fgfs ON fgfs.fluid_group_id = rfg.fluid_inputs_id
                    JOIN fluid f ON f.id = fgfs.fluid_stacks_fluid_id
                    WHERE rfg.recipe_id = %s
                    ORDER BY rfg.fluid_inputs_key
                    """,
                    (recipe_id,),
                )
                fluid_inputs = tuple(
                    dict.fromkeys(f"{f_name} {int(amount or 0)} L" for f_name, amount in cursor.fetchall() if f_name)
                )

                summaries.append(
                    RecipeSummary(
                        recipe_id=recipe_id,
                        recipe_type=str(row[1] or ""),
                        category=str(row[2] or ""),
                        output_name=str(row[3] or ""),
                        output_amount=int(row[4] or 1),
                        output_probability=float(row[5] if row[5] is not None else 1.0),
                        inputs=inputs,
                        fluid_inputs=fluid_inputs,
                        voltage=int(row[6]) if row[6] is not None else None,
                        voltage_tier=str(row[7]) if row[7] else None,
                        duration_ticks=int(row[8]) if row[8] is not None else None,
                        requires_cleanroom=bool(row[9]) if row[9] is not None else False,
                        requires_low_gravity=bool(row[10]) if row[10] is not None else False,
                    )
                )

            return summaries

    def get_mob_drops(
        self,
        item_id_or_name: str,
        *,
        limit: int = 5,
    ) -> list[MobDropInfo]:
        """Fetch mobs that drop the given item, ordered by drop probability."""
        with get_db_connection(self.db_config) as conn:
            cursor = conn.cursor()
            candidate_ids = self._resolve_item_ids(cursor, item_id_or_name, max_candidates=5)
            if not candidate_ids:
                return []

            cursor.execute(
                """
                SELECT m.localized_name, i.localized_name,
                       d.drops_probability, d.drops_stack_size,
                       d.drops_player_only, d.drops_type
                FROM mob_info_drops d
                JOIN mob_info mi ON mi.id = d.mob_info_id
                JOIN mob m ON m.id = mi.mob_id
                JOIN item i ON i.id = d.drops_item_id
                WHERE i.id = ANY(%s)
                ORDER BY d.drops_probability DESC
                LIMIT %s
                """,
                (candidate_ids, limit),
            )
            return [
                MobDropInfo(
                    mob_name=str(row[0] or ""),
                    item_name=str(row[1] or ""),
                    probability=float(row[2] or 0.0),
                    stack_size=int(row[3] or 1),
                    player_only=bool(row[4]),
                    drop_type=str(row[5] or ""),
                )
                for row in cursor.fetchall()
            ]
