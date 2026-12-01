"""CheckList Behavioral Evaluation Orchestrator (MFT / INV / DIR).

Loads test cases from separate JSONL files (cases/mft.jsonl, cases/inv.jsonl, cases/dir.jsonl),
applies QueryPerturber for INV & DIR, saves results to JSONL (single source of truth),
and renders detailed + summary Rich tables (Pass Rate, Recall@5, MRR@10).
"""

import argparse
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from src.search.api import GtnhRagApi
from tests.behavioral.conftest import BehavioralTestResult, build_rag_api
from tests.behavioral.perturbations import (
    QueryPerturber,
    TierSwapPerturbation,
    TypoPerturbation,
    WordSwapPerturbation,
)
from tests.behavioral.test_dir import (
    run_dir_entity_swap,
    run_dir_remove_context_refusal,
    run_dir_source_filter,
    run_dir_tier_swap,
)
from tests.behavioral.test_inv import (
    run_inv_perturbation,
    run_inv_rag_refusal_or_correction,
)
from tests.behavioral.test_mft import (
    run_mft_direct_fact,
    run_mft_rag_factual,
    run_mft_rag_refusal,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_DIR = BASE_DIR / "cases"
DEFAULT_RESULTS_PATH = BASE_DIR / "behavioral_results.jsonl"


def load_cases_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load test case definitions from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Behavioral test cases file not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_all_behavioral_tests(
    api: GtnhRagApi,
    *,
    cases_dir: Path = DEFAULT_CASES_DIR,
    with_llm: bool = False,
) -> list[BehavioralTestResult]:
    """Load MFT/INV/DIR JSONL suites, apply perturbations, and execute all checks."""
    mft_cases = load_cases_jsonl(cases_dir / "mft.jsonl")
    inv_cases = load_cases_jsonl(cases_dir / "inv.jsonl")
    dir_cases = load_cases_jsonl(cases_dir / "dir.jsonl")

    results: list[BehavioralTestResult] = []

    # 1. MFT
    for case in mft_cases:
        ctype = str(case.get("type", "retrieval"))
        if ctype == "retrieval":
            results.append(
                run_mft_direct_fact(
                    api,
                    case_id=str(case["id"]),
                    query=str(case["query"]),
                    expected_title=str(case["expected_title"]),
                    expected_tier=str(case["expected_tier"]) if case.get("expected_tier") else None,
                )
            )
        elif ctype == "llm_factual" and with_llm:
            results.append(
                run_mft_rag_factual(
                    api,
                    case_id=str(case["id"]),
                    query=str(case["query"]),
                    expected_keywords=list(case["expected_keywords"]),
                )
            )
        elif ctype == "llm_refusal" and with_llm:
            results.append(
                run_mft_rag_refusal(
                    api,
                    case_id=str(case["id"]),
                    query=str(case["query"]),
                )
            )

    # 2. INV (perturb queries via QueryPerturber)
    for case in inv_cases:
        base_query = str(case["query"])
        if case.get("perturbation") == "typo":
            perturber = QueryPerturber(
                [
                    TypoPerturbation(
                        num_typos=int(case.get("num_typos", 1)),
                        seed=int(case.get("seed", 42)),
                    )
                ]
            )
            perturbed_query = perturber.apply(base_query, names=["typo"])
        else:
            perturbed_query = str(case["perturbed_query"])

        if case.get("type") == "llm_refusal_or_correction":
            if with_llm:
                results.append(
                    run_inv_rag_refusal_or_correction(
                        api,
                        case_id=str(case["id"]),
                        base_query=base_query,
                        perturbed_query=perturbed_query,
                        correction_keywords=list(case["correction_keywords"]),
                    )
                )
            continue

        results.append(
            run_inv_perturbation(
                api,
                case_id=str(case["id"]),
                base_query=base_query,
                perturbed_query=perturbed_query,
                expected_title=str(case["expected_title"]),
                expected_keywords=list(case["expected_keywords"]) if case.get("expected_keywords") else None,
            )
        )

    # 3. DIR (perturb tiers via QueryPerturber + entity/filter/empty-context checks)
    for case in dir_cases:
        ctype = str(case["type"])
        if ctype == "tier_swap":
            target_tier = str(case["target_tier"])
            perturber = QueryPerturber([TierSwapPerturbation(target_tier=target_tier)])
            swapped_query = perturber.apply(str(case["query"]), names=["tier_swap"])
            results.append(
                run_dir_tier_swap(
                    api,
                    case_id=str(case["id"]),
                    base_query=str(case["query"]),
                    swapped_query=swapped_query,
                    target_tier=target_tier,
                )
            )
        elif ctype == "entity_swap":
            target_a = str(case["target_a"])
            target_b = str(case["target_b"])
            swap_src = str(case.get("source", target_a))
            swap_dst = str(case.get("replacement", target_b))
            results.append(
                run_dir_entity_swap(
                    api,
                    case_id=str(case["id"]),
                    query=str(case["query"]),
                    target_a=target_a,
                    target_b=target_b,
                    perturbation=WordSwapPerturbation(swap_src, swap_dst),
                )
            )
        elif ctype == "source_filter":
            results.append(
                run_dir_source_filter(
                    api,
                    case_id=str(case["id"]),
                    query=str(case["query"]),
                    source=str(case["source"]),
                )
            )
        elif ctype == "empty_context":
            results.append(
                run_dir_remove_context_refusal(
                    api,
                    case_id=str(case["id"]),
                    query=str(case["query"]),
                )
            )

    return results


# ---------------------------------------------------------------------------
# Persistence & Reporting
# ---------------------------------------------------------------------------


def save_results_jsonl(
    results: list[BehavioralTestResult],
    output_path: Path = DEFAULT_RESULTS_PATH,
) -> Path:
    """Persist all behavioral test results to JSONL (single source of truth)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for res in results:
            fh.write(json.dumps(res.to_record(), ensure_ascii=False) + "\n")
    return output_path


def load_results_jsonl(
    input_path: Path = DEFAULT_RESULTS_PATH,
) -> list[BehavioralTestResult]:
    """Load behavioral test results strictly from the JSONL source of truth."""
    return [
        BehavioralTestResult.from_record(json.loads(line))
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _compute_metrics(items: list[BehavioralTestResult]) -> tuple[float, float | None, float | None]:
    pass_rate = sum(1 for r in items if r.passed) / len(items) if items else 0.0
    ranked = [r for r in items if r.has_rank_metric]
    if not ranked:
        return pass_rate, None, None
    recall_at_5 = sum(1 for r in ranked if r.hit_at_5) / len(ranked)
    mrr_at_10 = sum(1.0 / r.rank for r in ranked if r.rank is not None and r.rank <= 10) / len(ranked)
    return pass_rate, recall_at_5, mrr_at_10


def print_behavioral_report(results_path: Path = DEFAULT_RESULTS_PATH) -> None:
    """Render detail and summary tables strictly from the saved JSONL file."""
    results = load_results_jsonl(results_path)
    console = Console()

    detail_table = Table(title=f"CheckList Behavioral Evaluation ({results_path.name})")
    detail_table.add_column("Cat", style="magenta", width=4)
    detail_table.add_column("ID", style="cyan", width=10)
    detail_table.add_column("Query", style="white", max_width=40)
    detail_table.add_column("Perturbed Query", style="yellow", max_width=40)
    detail_table.add_column("Expected", style="dim", max_width=22)
    detail_table.add_column("Rank", justify="right", width=5)
    detail_table.add_column("R@5", justify="center", width=5)
    detail_table.add_column("Status", justify="center", width=6)
    detail_table.add_column("Details", style="dim")

    for r in results:
        rank_str = str(r.rank) if r.rank is not None else "-"
        if r.has_rank_metric:
            r5_str = "[green]OK[/green]" if r.hit_at_5 else "[red]MISS[/red]"
        else:
            r5_str = "[dim]-[/dim]"
        status_str = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        short_q = r.query if len(r.query) <= 40 else r.query[:37] + "..."
        pert_q = r.perturbed_query or "-"
        short_pert = pert_q if len(pert_q) <= 40 else pert_q[:37] + "..."
        detail_table.add_row(
            r.category,
            r.case_id,
            short_q,
            short_pert,
            r.expected,
            rank_str,
            r5_str,
            status_str,
            r.details,
        )

    console.print(detail_table)

    summary_table = Table(title="Summary by CheckList Category")
    summary_table.add_column("Category", style="magenta")
    summary_table.add_column("Cases", justify="right")
    summary_table.add_column("Passed", justify="right")
    summary_table.add_column("Pass Rate", justify="right")
    summary_table.add_column("Recall@5", justify="right")
    summary_table.add_column("MRR@10", justify="right")

    for cat in ("MFT", "INV", "DIR"):
        cat_items = [r for r in results if r.category == cat]
        if not cat_items:
            continue
        pr, r5, mrr = _compute_metrics(cat_items)
        summary_table.add_row(
            cat,
            str(len(cat_items)),
            str(sum(1 for r in cat_items if r.passed)),
            f"{pr:.2%}",
            f"{r5:.2%}" if r5 is not None else "-",
            f"{mrr:.4f}" if mrr is not None else "-",
        )

    total_pr, total_r5, total_mrr = _compute_metrics(results)
    summary_table.add_row(
        "[bold]TOTAL[/bold]",
        f"[bold]{len(results)}[/bold]",
        f"[bold]{sum(1 for r in results if r.passed)}[/bold]",
        f"[bold green]{total_pr:.2%}[/bold green]",
        f"[bold green]{total_r5:.2%}[/bold green]" if total_r5 is not None else "-",
        f"[bold cyan]{total_mrr:.4f}[/bold cyan]" if total_mrr is not None else "-",
    )

    console.print(summary_table)
    console.print(f"[dim]Results saved to: {results_path}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CheckList behavioral evaluation (MFT / INV / DIR).")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also run LLM generation MFT checks (requires running Ollama).",
    )
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=DEFAULT_CASES_DIR,
        help=f"Directory containing mft.jsonl, inv.jsonl, dir.jsonl (default: {DEFAULT_CASES_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help=f"JSONL results file path (default: {DEFAULT_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Render tables directly from existing JSONL file without running tests.",
    )
    args = parser.parse_args()

    if not args.render_only:
        api = build_rag_api()
        results = run_all_behavioral_tests(api, cases_dir=args.cases_dir, with_llm=args.with_llm)
        save_results_jsonl(results, args.output)

    print_behavioral_report(args.output)


if __name__ == "__main__":
    main()
