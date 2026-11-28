"""Full 100-problem benchmark & hyperparameter sensitivity runner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ga_sand_tower.evaluation import run_100_problem_benchmark, run_hyperparameter_study
from ga_sand_tower.solvers import GAConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 100-problem GA vs A*/UCS benchmark and hyperparameter study.")
    parser.add_argument("--pop", type=int, default=80, help="GA population size (even integer).")
    parser.add_argument("--gens", type=int, default=220, help="Number of GA generations.")
    parser.add_argument("--length", type=int, default=30, help="Fixed chromosome length N.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--skip-hyperparams", action="store_true", help="Skip hyperparameter sensitivity sweep.")
    args = parser.parse_args()

    results_dir = Path(__file__).resolve().parent / "results"
    cfg = GAConfig(
        population_size=args.pop,
        generations=args.gens,
        crossover_rate=0.85,
        mutation_rate=0.08,
        crossover_mode="random",
        selection_method="tournament",
        tournament_k=4,
        elitism_count=4,
        seed=args.seed,
    )

    print("Running 100-problem benchmark (GA vs A* / UCS)...")
    _rows, summary = run_100_problem_benchmark(
        output_dir=results_dir,
        chromosome_length=args.length,
        large_number=10_000.0,
        ga_config=cfg,
        seed=args.seed,
        ucs_verify_count=20,
    )

    print("\n" + "=" * 72)
    print("  100-PROBLEM BENCHMARK SUMMARY")
    print("=" * 72)
    print(f"Total Random Problems                 : {summary.total_problems}")
    print(f"GA Goal Successes                     : {summary.ga_goal_success_count} / {summary.total_problems} ({summary.ga_goal_success_pct:.2f}%)")
    print(f"GA Optimal Count (cost == A*/UCS)     : {summary.ga_optimal_count}")
    print(f"Optimal % among GA Goal Successes     : {summary.ga_optimal_pct_of_successes:.2f}%")
    print(f"Optimal % among All 100 Problems      : {summary.ga_optimal_pct_of_total:.2f}%")
    print(f"Mean (GA_Path_cost / opt_cost) [All]  : {summary.mean_ratio_all_100:.4f} (std={summary.std_ratio_all_100:.4f})")
    print(f"Mean (GA_Path_cost / opt_cost) [Goal] : {summary.mean_ratio_successful_only:.4f} (std={summary.std_ratio_successful_only:.4f})")
    print(f"Mean Optimum Path Cost (A*/UCS)       : {summary.mean_optimum_cost:.2f}")
    print(f"Mean GA Path Cost (Successful)        : {summary.mean_ga_cost_successful:.2f}")
    print(f"Mean Runtime (A* vs GA)               : {summary.mean_astar_runtime_sec:.4f}s vs {summary.mean_ga_runtime_sec:.4f}s")
    print(f"UCS Verification Matches              : {summary.ucs_verification_matches} / {summary.ucs_verification_count}")
    print(f"Saved CSV, JSON & Charts to           : {results_dir}")

    if not args.skip_hyperparams:
        print("\nRunning hyperparameter sensitivity study (20 problems per configuration)...")
        hp_rows = run_hyperparameter_study(output_dir=results_dir, sample_count=20, seed=99)
        print("\nHyperparameter Study Results:")
        for row in hp_rows:
            print(
                f"  {row['experiment']:24s} | solved={row['solved_pct']:6.1f}% | "
                f"optimal={row['optimal_pct']:5.1f}% | mean_ratio={row['mean_cost_ratio']:.4f}"
            )


if __name__ == "__main__":
    main()
