"""100-Problem Benchmark & Hyperparameter Study: Genetic Algorithm vs A* / UCS."""

from __future__ import annotations

import csv
import json
import os
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..environment import PRESET_SCENARIOS, SandboxEnvironment
from ..models import DISCRETE_LEVELS, EPS, SandboxState
from ..problem import ActionSequenceProblem, ScaleTransform
from ..solvers import (
    GAConfig,
    GeneticAlgorithm,
    SelectionMethod,
    a_star_search,
    uniform_cost_search,
)


@dataclass(frozen=True)
class ProblemBenchmarkRow:
    """Single problem evaluation comparing GA against optimal state-space search."""

    problem_id: int
    initial_sand: float
    initial_conflict: int
    optimum_path_cost: float
    optimum_steps: int
    astar_nodes_expanded: int
    astar_runtime_sec: float
    ucs_verified_cost: Optional[float]
    ga_reached_goal: bool
    ga_path_cost: float
    ga_effective_cost: float
    ga_invalid_count: int
    ga_goal_step: Optional[int]
    ga_first_goal_gen: Optional[int]
    ga_min_conflict: int
    ga_runtime_sec: float
    is_optimal: bool
    cost_ratio: float


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated performance report over 100 random problems."""

    total_problems: int
    ga_goal_success_count: int
    ga_goal_success_pct: float
    ga_optimal_count: int
    ga_optimal_pct_of_successes: float
    ga_optimal_pct_of_total: float
    mean_ratio_all_100: float
    std_ratio_all_100: float
    mean_ratio_successful_only: float
    std_ratio_successful_only: float
    mean_optimum_cost: float
    mean_ga_cost_successful: float
    mean_astar_runtime_sec: float
    mean_ga_runtime_sec: float
    ucs_verification_matches: int
    ucs_verification_count: int


def generate_random_problems(
    count: int = 100,
    floors: int = 5,
    cols: int = 2,
    seed: int = 42,
) -> List[SandboxState]:
    """Generates `count` unique, non-empty random initial states in discrete {0, 0.5, 1} mode."""
    rng = random.Random(seed)
    seen = set()
    states: List[SandboxState] = []

    while len(states) < count:
        grid = tuple(
            tuple(rng.choice(DISCRETE_LEVELS) for _ in range(cols))
            for _ in range(floors)
        )
        if all(v <= EPS for row in grid for v in row):
            continue
        if grid in seen:
            continue
        seen.add(grid)
        states.append(SandboxState.from_lists(grid))

    return states


def _evaluate_single_problem(args: Tuple[int, SandboxState, int, GAConfig, float, bool]) -> ProblemBenchmarkRow:
    pid, state, chrom_len, ga_cfg, large_number, verify_ucs = args
    env = SandboxEnvironment(floors=state.floors, cols=state.cols, capacity=state.capacity)

    astar = a_star_search(state, env=env)
    ucs_cost: Optional[float] = None
    if verify_ucs:
        ucs = uniform_cost_search(state, env=env)
        ucs_cost = ucs.cost if ucs.success else None

    prob = ActionSequenceProblem(
        initial_state=state,
        env=env,
        chromosome_length=chrom_len,
        large_number=large_number,
    )
    per_cfg = GAConfig(
        population_size=ga_cfg.population_size,
        generations=ga_cfg.generations,
        crossover_rate=ga_cfg.crossover_rate,
        mutation_rate=ga_cfg.mutation_rate,
        crossover_mode=ga_cfg.crossover_mode,
        selection_method=ga_cfg.selection_method,
        tournament_k=ga_cfg.tournament_k,
        elitism_count=ga_cfg.elitism_count,
        temperature_init=ga_cfg.temperature_init,
        temperature_decay=ga_cfg.temperature_decay,
        lethal_resample_attempts=ga_cfg.lethal_resample_attempts,
        seed=(ga_cfg.seed + pid) if ga_cfg.seed is not None else (1000 + pid),
    )
    ga_res = GeneticAlgorithm(prob, config=per_cfg).run()
    sim = ga_res.best_simulation

    opt_cost = astar.cost
    ga_cost = sim.total_cost
    ratio = (ga_cost / opt_cost) if opt_cost > EPS else 1.0
    is_opt = bool(sim.reached_goal and abs(ga_cost - opt_cost) <= 1e-4)

    return ProblemBenchmarkRow(
        problem_id=pid,
        initial_sand=state.total_sand(),
        initial_conflict=state.non_empty_boxes(),
        optimum_path_cost=opt_cost,
        optimum_steps=len(astar.actions),
        astar_nodes_expanded=astar.nodes_expanded,
        astar_runtime_sec=astar.runtime_seconds,
        ucs_verified_cost=ucs_cost,
        ga_reached_goal=sim.reached_goal,
        ga_path_cost=ga_cost,
        ga_effective_cost=sim.effective_cost,
        ga_invalid_count=sim.invalid_count,
        ga_goal_step=sim.goal_step,
        ga_first_goal_gen=ga_res.first_goal_generation,
        ga_min_conflict=sim.min_conflict_number,
        ga_runtime_sec=ga_res.runtime_seconds,
        is_optimal=is_opt,
        cost_ratio=ratio,
    )


def summarize_rows(rows: Sequence[ProblemBenchmarkRow]) -> BenchmarkSummary:
    total = len(rows)
    success_rows = [r for r in rows if r.ga_reached_goal]
    success_count = len(success_rows)
    optimal_count = sum(1 for r in success_rows if r.is_optimal)

    ratios_all = [r.cost_ratio for r in rows]
    ratios_succ = [r.cost_ratio for r in success_rows]

    ucs_checked = [r for r in rows if r.ucs_verified_cost is not None]
    ucs_matches = sum(1 for r in ucs_checked if abs(r.optimum_path_cost - (r.ucs_verified_cost or 0.0)) <= 1e-4)

    return BenchmarkSummary(
        total_problems=total,
        ga_goal_success_count=success_count,
        ga_goal_success_pct=(100.0 * success_count / total) if total else 0.0,
        ga_optimal_count=optimal_count,
        ga_optimal_pct_of_successes=(100.0 * optimal_count / success_count) if success_count else 0.0,
        ga_optimal_pct_of_total=(100.0 * optimal_count / total) if total else 0.0,
        mean_ratio_all_100=statistics.mean(ratios_all) if ratios_all else 0.0,
        std_ratio_all_100=statistics.stdev(ratios_all) if len(ratios_all) > 1 else 0.0,
        mean_ratio_successful_only=statistics.mean(ratios_succ) if ratios_succ else 0.0,
        std_ratio_successful_only=statistics.stdev(ratios_succ) if len(ratios_succ) > 1 else 0.0,
        mean_optimum_cost=statistics.mean(r.optimum_path_cost for r in rows) if rows else 0.0,
        mean_ga_cost_successful=statistics.mean(r.ga_path_cost for r in success_rows) if success_rows else 0.0,
        mean_astar_runtime_sec=statistics.mean(r.astar_runtime_sec for r in rows) if rows else 0.0,
        mean_ga_runtime_sec=statistics.mean(r.ga_runtime_sec for r in rows) if rows else 0.0,
        ucs_verification_matches=ucs_matches,
        ucs_verification_count=len(ucs_checked),
    )


def _save_benchmark_csv(rows: Sequence[ProblemBenchmarkRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(rows[0]).keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))


def _plot_benchmark_charts(rows: Sequence[ProblemBenchmarkRow], charts_dir: Path, ga_config: GAConfig) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Scatter: GA Path Cost vs Optimum Path Cost (A*/UCS)
    opt_costs = [r.optimum_path_cost for r in rows]
    ga_costs = [r.ga_path_cost for r in rows]
    colors = ["#16a34a" if r.is_optimal else ("#2563eb" if r.ga_reached_goal else "#dc2626") for r in rows]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(opt_costs, ga_costs, c=colors, alpha=0.82, edgecolors="white", linewidth=0.6, s=55)
    max_val = max(max(opt_costs), max(ga_costs)) * 1.05
    min_val = min(min(opt_costs), min(ga_costs)) * 0.9
    ax.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.3, label="Optimum (y = x)")
    ax.set_xlabel("Optimum Path Cost (A* / UCS)")
    ax.set_ylabel("GA Path Cost")
    ax.set_title("GA Path Cost vs Optimum Path Cost across 100 Random Problems")
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts_dir / "cost_comparison_ga_vs_optimum.png")
    plt.close(fig)

    # 2. Histogram of GA_Path_cost / optimum_path_cost
    ratios = [r.cost_ratio for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.hist(ratios, bins=20, color="#2563eb", edgecolor="white", alpha=0.88)
    mean_r = statistics.mean(ratios)
    ax.axvline(1.0, color="#16a34a", linestyle="--", linewidth=1.6, label="Optimal Ratio = 1.00")
    ax.axvline(mean_r, color="#dc2626", linestyle="-.", linewidth=1.6, label=f"Mean Ratio = {mean_r:.4f}")
    ax.set_xlabel("GA_Path_cost / optimum_path_cost")
    ax.set_ylabel("Problem Count")
    ax.set_title("Distribution of GA / Optimum Cost Ratio (100 Random Problems)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts_dir / "cost_ratio_histogram.png")
    plt.close(fig)

    # 3. Convergence curve on preset challenging scenarios (prof_example_5x2 & zigzag_dense)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for pname, color in [("prof_example_5x2", "#2563eb"), ("zigzag_dense", "#9333ea")]:
        st = PRESET_SCENARIOS[pname]
        opt = a_star_search(st).cost
        prob = ActionSequenceProblem(st, chromosome_length=30)
        res = GeneticAlgorithm(prob, config=GAConfig(
            population_size=ga_config.population_size,
            generations=ga_config.generations,
            crossover_rate=ga_config.crossover_rate,
            mutation_rate=ga_config.mutation_rate,
            selection_method=ga_config.selection_method,
            tournament_k=ga_config.tournament_k,
            elitism_count=ga_config.elitism_count,
            seed=42,
        )).run()
        gens = [h.generation for h in res.history]
        best_fits = [h.best_fitness for h in res.history]
        best_costs = [h.best_total_cost for h in res.history]
        ax1.plot(gens, best_fits, label=pname, color=color, linewidth=1.8)
        ax2.plot(gens, best_costs, label=f"{pname} (GA)", color=color, linewidth=1.8)
        ax2.axhline(opt, color=color, linestyle="--", alpha=0.65, label=f"{pname} Opt={opt:.1f}")

    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Best Fitness")
    ax1.set_title("GA Fitness Convergence")
    ax1.legend()
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Best Path Cost")
    ax2.set_title("Path Cost Minimization Over Generations")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(charts_dir / "ga_convergence_presets.png")
    plt.close(fig)


def run_100_problem_benchmark(
    output_dir: Path,
    chromosome_length: int = 30,
    large_number: float = 10_000.0,
    ga_config: Optional[GAConfig] = None,
    seed: int = 42,
    ucs_verify_count: int = 20,
    max_workers: Optional[int] = None,
) -> Tuple[List[ProblemBenchmarkRow], BenchmarkSummary]:
    """Runs GA vs A*/UCS on 100 distinct random problems and saves CSV/JSON/charts."""
    cfg = ga_config or GAConfig(
        population_size=80,
        generations=220,
        crossover_rate=0.85,
        mutation_rate=0.08,
        crossover_mode="random",
        selection_method="tournament",
        tournament_k=4,
        elitism_count=4,
        seed=seed,
    )
    problems = generate_random_problems(count=100, seed=seed)
    tasks = [
        (idx, state, chromosome_length, cfg, large_number, idx < ucs_verify_count)
        for idx, state in enumerate(problems)
    ]

    workers = max_workers or max(1, (os.cpu_count() or 4) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_evaluate_single_problem, tasks))

    rows.sort(key=lambda r: r.problem_id)
    summary = summarize_rows(rows)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    _save_benchmark_csv(rows, out_path / "benchmark_100.csv")
    with (out_path / "benchmark_summary.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2, ensure_ascii=False)
    _plot_benchmark_charts(rows, out_path / "charts", cfg)

    return rows, summary


def _eval_hyperparam_setting(
    args: Tuple[
        str,
        List[SandboxState],
        List[float],
        float,
        SelectionMethod,
        ScaleTransform,
        ScaleTransform,
        int,
        int,
        int,
    ]
) -> Dict[str, Any]:
    (
        label,
        states,
        opt_costs,
        large_number,
        sel_method,
        c_trans,
        g_trans,
        pop_size,
        gens,
        chrom_len,
    ) = args

    solved = 0
    optimal = 0
    ratios: List[float] = []
    for idx, (st, opt) in enumerate(zip(states, opt_costs)):
        prob = ActionSequenceProblem(
            st,
            chromosome_length=chrom_len,
            large_number=large_number,
            conflict_transform=c_trans,
            cost_transform=g_trans,
        )
        cfg = GAConfig(
            population_size=pop_size,
            generations=gens,
            selection_method=sel_method,
            tournament_k=4,
            mutation_rate=0.08,
            elitism_count=4,
            seed=500 + idx,
        )
        res = GeneticAlgorithm(prob, config=cfg).run()
        if res.solved:
            solved += 1
            if abs(res.best_simulation.total_cost - opt) <= 1e-4:
                optimal += 1
        ratios.append(res.best_simulation.total_cost / opt)

    return {
        "experiment": label,
        "large_number": large_number,
        "selection_method": sel_method,
        "conflict_transform": c_trans,
        "cost_transform": g_trans,
        "population_size": pop_size,
        "generations": gens,
        "chromosome_length": chrom_len,
        "problems": len(states),
        "solved_count": solved,
        "solved_pct": round(100.0 * solved / len(states), 2),
        "optimal_count": optimal,
        "optimal_pct": round(100.0 * optimal / len(states), 2),
        "mean_cost_ratio": round(statistics.mean(ratios), 4),
    }


def run_hyperparameter_study(
    output_dir: Path,
    sample_count: int = 20,
    seed: int = 99,
    max_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Evaluates key hyperparameters discussed in the specification (Large_constant, Selection, f/g, N, Pop)."""
    states = generate_random_problems(count=sample_count, seed=seed)
    opt_costs = [a_star_search(st).cost for st in states]

    experiments: List[
        Tuple[str, float, SelectionMethod, ScaleTransform, ScaleTransform, int, int, int]
    ] = [
        # 1. Selection & Large_constant interaction
        ("Tournament + M=10000", 10_000.0, "tournament", "linear", "log", 60, 140, 30),
        ("Tournament + M=1000", 1_000.0, "tournament", "linear", "log", 60, 140, 30),
        ("Tournament + M=500", 500.0, "tournament", "linear", "log", 60, 140, 30),
        ("Roulette + M=10000", 10_000.0, "roulette", "linear", "log", 60, 140, 30),
        ("Roulette + M=1000", 1_000.0, "roulette", "linear", "log", 60, 140, 30),
        ("Boltzmann + M=1000", 1_000.0, "boltzmann", "linear", "log", 60, 140, 30),
        # 2. Fitness transforms f(Conflict), g(Path_cost)
        ("f=sqrt, g=sqrt", 10_000.0, "tournament", "sqrt", "sqrt", 60, 140, 30),
        ("f=log, g=log", 10_000.0, "tournament", "log", "log", 60, 140, 30),
        ("f=linear, g=linear", 10_000.0, "tournament", "linear", "linear", 60, 140, 30),
        # 3. Population size & Chromosome length N
        ("Pop=40, N=30", 10_000.0, "tournament", "linear", "log", 40, 140, 30),
        ("Pop=100, N=30", 10_000.0, "tournament", "linear", "log", 100, 140, 30),
        ("Pop=60, N=40", 10_000.0, "tournament", "linear", "log", 60, 140, 40),
        ("Pop=60, N=50", 10_000.0, "tournament", "linear", "log", 60, 140, 50),
    ]

    tasks = [
        (lbl, states, opt_costs, m, sel, cf, gf, pop, gen, clen)
        for (lbl, m, sel, cf, gf, pop, gen, clen) in experiments
    ]
    workers = max_workers or max(1, (os.cpu_count() or 4) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_eval_hyperparam_setting, tasks))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "hyperparameter_study.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Plot hyperparameter comparison chart
    charts_dir = out_path / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    labels = [r["experiment"] for r in results]
    ratios = [r["mean_cost_ratio"] for r in results]
    opt_pcts = [r["optimal_pct"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))
    y_pos = range(len(labels))
    ax1.barh(y_pos, ratios, color="#2563eb", alpha=0.88)
    ax1.axvline(1.0, color="#16a34a", linestyle="--", linewidth=1.3)
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean GA_Path_cost / optimum_path_cost (Lower is Better)")
    ax1.set_title("Cost Ratio Across Hyperparameter Configurations")

    ax2.barh(y_pos, opt_pcts, color="#16a34a", alpha=0.88)
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(["" for _ in labels])
    ax2.invert_yaxis()
    ax2.set_xlabel("Exact Optimal Rate (%) (Higher is Better)")
    ax2.set_title("Optimal Path Rate (%) Across Configurations")

    fig.tight_layout()
    fig.savefig(charts_dir / "hyperparameter_comparison.png")
    plt.close(fig)

    return results
