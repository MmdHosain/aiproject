"""Quick demonstration script comparing Genetic Algorithm vs A* and UCS on preset scenarios."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python ga_sand_tower/run_demo.py` or `python -m ga_sand_tower.run_demo`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ga_sand_tower import (
    PRESET_SCENARIOS,
    ActionSequenceAgent,
    ActionSequenceProblem,
    GAConfig,
    Path_Goal_Test,
    a_star_search,
    fitness_function,
    make_ga_solver,
    sequence_conflict_number,
    uniform_cost_search,
)


def main() -> None:
    print("=" * 78)
    print("  Action-Sequence Genetic Algorithm Demo (5x2 Discrete Sand Tower)")
    print("=" * 78)

    ga_cfg = GAConfig(
        population_size=80,
        generations=200,
        crossover_rate=0.85,
        mutation_rate=0.08,
        selection_method="tournament",
        tournament_k=4,
        elitism_count=4,
        seed=42,
    )

    for name, initial_state in PRESET_SCENARIOS.items():
        astar_res = a_star_search(initial_state)
        ucs_res = uniform_cost_search(initial_state)
        problem = ActionSequenceProblem(initial_state, chromosome_length=30, large_number=10_000.0)
        agent = ActionSequenceAgent(solver=make_ga_solver(ga_cfg))
        report = agent.solve(problem)
        sim = report.simulation

        print(f"\nScenario: {name}")
        print(f"  Initial Sand: {initial_state.total_sand():.1f} | Initial Conflict: {initial_state.non_empty_boxes()}")
        print(f"  A*  Optimum : cost={astar_res.cost:5.1f} | steps={len(astar_res.actions):2d} | expanded={astar_res.nodes_expanded:4d}")
        print(f"  UCS Optimum : cost={ucs_res.cost:5.1f} | steps={len(ucs_res.actions):2d} | expanded={ucs_res.nodes_expanded:5d}")
        print(
            f"  GA  Solution: cost={sim.total_cost:5.1f} | goal={Path_Goal_Test(report.best_chromosome, problem)} "
            f"| effective={len(sim.effective_actions):2d} | invalid={sim.invalid_count} "
            f"| min_conflict={sequence_conflict_number(report.best_chromosome, problem)} "
            f"| fitness={fitness_function(report.best_chromosome, problem):.1f}"
        )
        print("  GA Effective Action Sequence:", " -> ".join(str(a) for a in sim.effective_actions))


if __name__ == "__main__":
    main()
