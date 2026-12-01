import pytest

from src.config import get_db_connection, load_config
from src.llm.api import DbLookupPlan, LlmApi
from src.search.api import DbContextHit, GtnhRagApi
from src.search.persistentdb.postgress import PostgresDB


def _db_available() -> bool:
    cfg = load_config()
    try:
        with get_db_connection(cfg.db) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _db_available(),
    reason="PostgreSQL nesql database is not reachable in this environment",
)


@pytest.fixture(scope="module")
def postgres_db() -> PostgresDB:
    return PostgresDB(load_config().db)


def test_get_item_details_known_items(postgres_db: PostgresDB) -> None:
    for name in ("Tank", "Tallow Block"):
        details = postgres_db.get_item_details(name)
        assert details is not None, f"Expected item details in DB for {name!r}"
        assert details.localized_name


def test_get_item_details_unknown_item_returns_none(postgres_db: PostgresDB) -> None:
    assert postgres_db.get_item_details("Quantum Espresso Machine Nonexistent") is None


def test_get_item_recipes_tallow_block_compressor(postgres_db: PostgresDB) -> None:
    recipes = postgres_db.get_item_recipes("Tallow Block", limit=10)
    assert recipes, "Expected at least one recipe for Tallow Block"
    joined = " ".join(f"{r.recipe_type} {' '.join(r.inputs)}" for r in recipes).lower()
    assert "tallow" in joined


def test_get_item_recipes_tank(postgres_db: PostgresDB) -> None:
    recipes = postgres_db.get_item_recipes("Tank", limit=10)
    assert recipes, "Expected at least one recipe for Tank"


def test_get_item_recipes_tank_filtered_by_recipe_type(postgres_db: PostgresDB) -> None:
    assembler_recipes = postgres_db.get_item_recipes("Tank", limit=5, recipe_type="Assembler")
    assert assembler_recipes, "Expected Assembler recipe for Tank"
    assert all("assembler" in r.recipe_type.lower() for r in assembler_recipes)

    crafting_recipes = postgres_db.get_item_recipes("Tank", limit=5, recipe_type="Crafting Table")
    assert crafting_recipes, "Expected Crafting recipe for Tank"
    assert all("crafting" in r.recipe_type.lower() for r in crafting_recipes)


def test_search_persistent_db_with_formalized_plan(postgres_db: PostgresDB) -> None:
    class StubLlmApi(LlmApi):
        def formalize_query(self, question: str, *, context_hints=None) -> DbLookupPlan:
            return DbLookupPlan(
                item_details=["Tallow Block"],
                item_recipes=["Tallow Block"],
                mob_drops=[],
                tier="LV",
                recipe_type="Compressor",
                keywords=["Tallow Block", "Compressor"],
            )

    api = GtnhRagApi(
        vector_store=None,  # type: ignore[arg-type]
        persistent_db=postgres_db,
        embedding_model=None,  # type: ignore[arg-type]
        llm_api=StubLlmApi(),
    )
    hits = api.search_persistent_db("How to craft Tallow Block in Compressor?", limit=5, context_hints=["Tallow Block"])
    assert hits, "Expected DB context hits for Tallow Block"
    assert all(isinstance(h, DbContextHit) for h in hits)
    text = hits[0].payload["text"]
    assert "Tallow Block" in text
    assert "Total 600 EU" in text
