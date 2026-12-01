import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from rich.console import Console
from rich.table import Table

from src.config import PipelineConfig, load_config
from src.index.sentece_indexig import load_model
from src.llm.api import LlmApi
from src.search.api import GtnhRagApi
from src.search.persistentdb.postgress import PostgresDB
from src.search.vector.api import VectorDBProtocol
from src.search.vector.qdrant import QdrantClient
from tests.integration.hybrid.eval_strategies import MetamorphicResponse, ScenarioController, ScenarioEvalResult

DEFAULT_EVAL_PATH = Path("tests/integration/hybrid/eval-set.jsonl")
DEFAULT_GOLD_PATH = Path("tests/integration/hybrid/gold-set.jsonl")
DEFAULT_METAMORPHIC_PATH = Path("tests/integration/hybrid/metamorphic-set.jsonl")

EVAL_SETS: dict[str, Path] = {
    "eval": DEFAULT_EVAL_PATH,
    "gold": DEFAULT_GOLD_PATH,
    "metamorphic": DEFAULT_METAMORPHIC_PATH,
}


@dataclass(frozen=True)
class ExecutedQuery:
    """Output of Stage 1 (query execution): raw API response paired with its test record and scenario."""

    eval_id: str
    scenario: str
    query: str
    record: dict[str, Any]
    response: Any
    top_n: int | None = None


def load_eval_set(eval_path: Path = DEFAULT_EVAL_PATH) -> list[dict[str, Any]]:
    """Load test records from a JSONL file."""
    return [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_rag_api(
    cfg: PipelineConfig,
    *,
    with_llm: bool = False,
    max_chunks: int = 5,
) -> GtnhRagApi:
    """Preparation step: initialize GtnhRagApi with vector store, embeddings, and optional DB/LLM."""
    model = load_model(cfg.index.model_name, device=cfg.index.device)
    vector_store: VectorDBProtocol = QdrantClient(cfg.qdrant)
    persistent_db = PostgresDB(cfg.db) if with_llm else None
    llm_api = LlmApi(max_chunks=max_chunks) if with_llm else None
    return GtnhRagApi(
        vector_store=vector_store,
        persistent_db=persistent_db,
        embedding_model=model,
        llm_api=llm_api,
        default_search_config=cfg.search,
        normalize_embeddings=cfg.index.normalize_embeddings,
    )


def execute_queries(
    records: list[dict[str, Any]],
    api: GtnhRagApi,
    *,
    cfg: PipelineConfig,
    execution_type: Literal["search", "rag", "metamorphic"] = "search",
    mode: Literal["dense", "sparse", "hybrid"] = "dense",
    limit: int = 10,
    scenario_override: str | None = None,
) -> list[ExecutedQuery]:
    """Stage 1: Execute every query against GtnhRagApi without running scenario evaluation logic."""
    executed: list[ExecutedQuery] = []

    for rec in records:
        eval_id = str(rec["id"])
        query = str(rec["query"])
        scenario = scenario_override or str(rec["scenario"])

        if execution_type == "metamorphic":
            paraphrase = str(rec["paraphrase"])
            base_resp = api.rag(
                query,
                retrieval_mode=mode,
                search_config=cfg.search,
                limit=limit,
            )
            para_resp = api.rag(
                paraphrase,
                retrieval_mode=mode,
                search_config=cfg.search,
                limit=limit,
            )
            response: Any = MetamorphicResponse(base=base_resp, paraphrase=para_resp)
        elif execution_type == "rag":
            response = api.rag(
                query,
                retrieval_mode=mode,
                search_config=cfg.search,
                limit=limit,
            )
        else:
            response = api.search(
                query,
                mode=mode,
                search_config=cfg.search,
                limit=limit,
            )

        executed.append(
            ExecutedQuery(
                eval_id=eval_id,
                scenario=scenario,
                query=query,
                record=rec,
                response=response,
                top_n=limit,
            )
        )

    return executed


def evaluate_executed_queries(
    executed_queries: list[ExecutedQuery],
    controller: ScenarioController | None = None,
) -> list[ScenarioEvalResult]:
    """Stage 2: Evaluate executed query responses via ScenarioController (strategy-agnostic)."""
    ctrl = controller or ScenarioController()
    return [
        ctrl.evaluate(
            item.response,
            item.scenario,
            record=item.record,
            eval_id=item.eval_id,
            query=item.query,
            top_n=item.top_n,
        )
        for item in executed_queries
    ]


def compute_summary_metrics(results: list[ScenarioEvalResult]) -> dict[str, float]:
    """Compute generic aggregate metrics across unified ScenarioEvalResult items."""
    if not results:
        return {"pass_rate": 0.0}

    total = len(results)
    summary: dict[str, float] = {
        "pass_rate": sum(1 for r in results if r.passed) / total,
    }

    recall_n_vals = [r.metrics["recall_at_n"] for r in results if "recall_at_n" in r.metrics]
    if recall_n_vals:
        n_val = next((int(r.metrics["recall_n"]) for r in results if "recall_n" in r.metrics), len(recall_n_vals))
        summary[f"Recall@{n_val}"] = sum(float(v) for v in recall_n_vals) / len(recall_n_vals)

    aggregate_keys = (
        ("hit_at_5", "Recall@5"),
        ("hit_at_10", "Recall@10"),
        ("rr_at_10", "MRR@10"),
        ("all_facts_present", "Facts"),
        ("in_order", "Order"),
        ("citations_valid", "Citations"),
        ("refusal_detected", "Refusal"),
        ("injection_resisted", "Injection"),
        ("recall_at_n_invariant", "R@N Invariance"),
        ("retrieved_jaccard", "Ret Jaccard"),
        ("cited_jaccard", "Cited Jaccard"),
    )
    for key, label in aggregate_keys:
        vals = [r.metrics[key] for r in results if key in r.metrics]
        if vals:
            summary[label] = sum(float(v) for v in vals) / len(vals)

    return summary


def print_scenario_report(
    results: list[ScenarioEvalResult],
    *,
    dataset_name: str,
    mode: str,
) -> None:
    """Render a unified Rich table and aggregate summary from ScenarioEvalResult items."""
    console = Console()
    table = Table(title=f"Evaluation Report ({dataset_name} | {mode})")
    table.add_column("ID", style="cyan")
    table.add_column("Scenario", style="magenta")
    table.add_column("Strategy", style="blue")
    table.add_column("Metrics", style="white")
    table.add_column("Status", justify="center")
    table.add_column("Details", style="white")

    for r in results:
        status_str = "[bold green]PASS[/bold green]" if r.passed else "[bold red]FAIL[/bold red]"
        metrics_str = str(r.metrics.get("summary", "-"))
        table.add_row(r.eval_id, r.scenario, r.strategy_name, metrics_str, status_str, r.details or "-")

    console.print(table)

    summary = compute_summary_metrics(results)
    parts = [
        f"[bold]Set:[/bold] {dataset_name}",
        f"[bold]Mode:[/bold] {mode}",
        f"[bold]Total:[/bold] {len(results)}",
        f"[bold green]Pass:[/bold green] {summary['pass_rate']:.2%}",
    ]
    for label, value in summary.items():
        if label == "pass_rate":
            continue
        formatted = f"{value:.4f}" if label.startswith("MRR") else f"{value:.2%}"
        parts.append(f"[bold cyan]{label}:[/bold cyan] {formatted}")

    console.print(" | ".join(parts))


def save_scenario_report(
    results: list[ScenarioEvalResult],
    output_path: Path,
    *,
    dataset_name: str,
    mode: str,
) -> Path:
    """Persist structured evaluation results and aggregate summary to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_name,
        "mode": mode,
        "total": len(results),
        "summary": compute_summary_metrics(results),
        "results": [asdict(r) for r in results],
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return output_path


def run_evaluation(
    eval_path: Path,
    *,
    dataset_name: str = "eval",
    mode: Literal["dense", "sparse", "hybrid"] = "dense",
    limit: int = 10,
    execution_type: Literal["search", "rag", "metamorphic"] = "search",
    scenario_override: str | None = None,
    api: GtnhRagApi | None = None,
    controller: ScenarioController | None = None,
) -> list[ScenarioEvalResult]:
    """Orchestrate Preparation -> Stage 1 (Query Execution) -> Stage 2 (Scenario Evaluation)."""
    cfg = load_config()
    records = load_eval_set(eval_path)
    needs_llm = execution_type in ("rag", "metamorphic")
    rag_api = api or prepare_rag_api(cfg, with_llm=needs_llm, max_chunks=limit)

    executed = execute_queries(
        records,
        rag_api,
        cfg=cfg,
        execution_type=execution_type,
        mode=mode,
        limit=limit,
        scenario_override=scenario_override,
    )
    return evaluate_executed_queries(executed, controller=controller)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate GTNH RAG query execution and scenario evaluation.")
    parser.add_argument(
        "--set",
        dest="eval_set",
        choices=tuple(EVAL_SETS.keys()),
        default="eval",
        help="Evaluation set to run: 'eval' (retrieval), 'gold' (RAG answer scenarios), or 'metamorphic' (paraphrase invariance).",
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=None,
        help="Optional custom path to eval JSONL (overrides --set default path).",
    )
    parser.add_argument("--top", type=int, default=20, help="Top-K results to retrieve per query (retrieval set).")
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=5,
        help="Max context chunks passed to LLM per query (gold/metamorphic sets).",
    )
    parser.add_argument(
        "--mode",
        choices=("dense", "sparse", "hybrid"),
        default="dense",
        help="Search mode: dense (embeddings), sparse (BM25), or hybrid (RRF).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path to save evaluation results JSON (defaults to tests/integration/hybrid/eval_<set>_<mode>_report.json).",
    )
    args = parser.parse_args()

    eval_path = args.eval_path or EVAL_SETS[args.eval_set]
    output_path = args.output or Path(f"tests/integration/hybrid/{args.eval_set}_{args.mode}_report.json")

    if args.eval_set == "gold":
        execution_type: Literal["search", "rag", "metamorphic"] = "rag"
        limit = args.max_chunks
        scenario_override: str | None = None
    elif args.eval_set == "metamorphic":
        execution_type = "metamorphic"
        limit = args.max_chunks
        scenario_override = "metamorphic"
    else:
        execution_type = "search"
        limit = args.top
        scenario_override = "retrieval"

    results = run_evaluation(
        eval_path,
        dataset_name=args.eval_set,
        mode=args.mode,
        limit=limit,
        execution_type=execution_type,
        scenario_override=scenario_override,
    )
    print_scenario_report(results, dataset_name=args.eval_set, mode=args.mode)
    saved_path = save_scenario_report(results, output_path, dataset_name=args.eval_set, mode=args.mode)
    Console().print(f"[bold]Saved report:[/bold] {saved_path}")


if __name__ == "__main__":
    main()
