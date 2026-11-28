"""Unit tests for the Action-Sequence Sand Tower package (Steps 1-7 & Optimal Search)."""

from __future__ import annotations

import random

from ga_sand_tower import (
    Action,
    ActionSequenceAgent,
    ActionSequenceProblem,
    ActionType,
    PRESET_SCENARIOS,
    SandboxEnvironment,
    SandboxState,
    Path_Goal_Test,
    Successful_Path_Test,
    conflict_number,
    crossover,
    fitness_function,
    mutation,
    sequence_conflict_number,
    successful_path,
)
from ga_sand_tower.solvers import (
    GAConfig,
    GeneticAlgorithm,
    Select,
    a_star_search,
    admissible_sand_heuristic,
    initialize_population,
    make_ga_solver,
    mutate_non_lethal,
    select,
    uniform_cost_search,
)


def test_environment_physics_and_revised_costs():
    env = SandboxEnvironment(drain_mode="discrete")

    # Test H cost: 1 + 4*(s + s')
    state = SandboxState.from_lists([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
    res = env.step(state, Action(ActionType.H, floor=3, col=0))
    assert res.applied
    assert res.cost == 1.0 + 4.0 * (1.0 + 0.5)  # 7.0
    assert res.next_state.grid[3][0] == 0.5
    assert res.next_state.grid[4][0] == 1.0
    assert res.next_state.h_valves[3][0] is True

    # Test V rule in discrete mode: only (1, 0) or (0, 1)
    res_v_bad = env.step(res.next_state, Action(ActionType.V, floor=3, col=0))
    assert not res_v_bad.applied

    res_v_good = env.step(state, Action(ActionType.V, floor=3, col=0))
    assert res_v_good.applied
    assert res_v_good.cost == 1.0
    assert res_v_good.next_state.grid[3] == (0.5, 0.5)


def test_steps_2_to_5_functions_and_early_termination():
    initial = SandboxState.from_lists([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    problem = ActionSequenceProblem(initial, chromosome_length=10, large_number=1000.0)

    # First gene empties tower; trailing 9 genes must be ignored
    seq = [Action(ActionType.H, floor=4, col=0)] + [Action(ActionType.H, floor=0, col=0)] * 9
    sim = problem.simulate(seq)
    assert sim.reached_goal is True
    assert sim.goal_step == 1
    assert sim.steps_executed == 1
    assert sim.invalid_count == 0
    assert sim.total_cost == 5.0
    assert sim.min_conflict_number == 0

    assert Path_Goal_Test(seq, problem) is True
    assert Successful_Path_Test(seq, problem) is True
    assert successful_path(seq, problem) is True
    assert sequence_conflict_number(seq, problem) == 0
    assert fitness_function(seq, problem) == 1000.0 - 5.0

    # Non-goal sequence should have lower fitness than goal sequence and track min conflict
    bad_seq = [Action(ActionType.V, floor=4, col=0)] + [Action(ActionType.H, floor=0, col=0)] * 9
    assert Path_Goal_Test(bad_seq, problem) is False
    assert conflict_number(initial) == 1
    assert sequence_conflict_number(bad_seq, problem) == 1
    assert fitness_function(bad_seq, problem) < fitness_function(seq, problem)


def test_min_conflict_tracks_best_intermediate_state():
    # Row 4 has (1.0, 0.0) -> conflict = 1. If we apply V at floor 4, conflict becomes 2!
    # So min_conflict_number over the sequence must remain 1 (and cost_at_min_conflict = 0.0).
    initial = SandboxState.from_lists([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    problem = ActionSequenceProblem(initial, chromosome_length=5)
    seq = [Action(ActionType.V, floor=4, col=0)] + [Action(ActionType.H, floor=0, col=0)] * 4
    sim = problem.simulate(seq)
    assert not sim.reached_goal
    assert sim.final_state.non_empty_boxes() == 2
    assert sim.min_conflict_number == 1
    assert sim.step_at_min_conflict == 0
    assert sim.cost_at_min_conflict == 0.0


def test_astar_matches_ucs_on_presets():
    for name, state in PRESET_SCENARIOS.items():
        ucs = uniform_cost_search(state)
        astar = a_star_search(state)
        assert ucs.success, f"UCS failed on {name}"
        assert astar.success, f"A* failed on {name}"
        assert abs(astar.cost - ucs.cost) <= 1e-4, f"Cost mismatch on {name}: A*={astar.cost}, UCS={ucs.cost}"
        assert astar.nodes_expanded <= ucs.nodes_expanded
        assert admissible_sand_heuristic(state) <= ucs.cost + 1e-4


def test_ga_operators_and_agent_execution():
    state = PRESET_SCENARIOS["prof_example_5x2"]
    problem = ActionSequenceProblem(state, chromosome_length=30, large_number=10_000.0)
    rng = random.Random(123)

    pop = initialize_population(problem, population_size=20, rng=rng)
    assert len(pop) == 20
    assert all(len(c) == 30 for c in pop)

    pool_t = Select(pop, problem.fitness, method="tournament", tournament_size=4, rng=rng)
    pool_r = select(pop, problem.fitness, method="roulette", rng=rng)
    pool_b = select(pop, problem.fitness, method="boltzmann", temperature=20.0, rng=rng)
    assert len(pool_t) == len(pool_r) == len(pool_b) == 20

    c1, c2 = crossover(pop[0], pop[1], mode="single", rng=rng)
    assert len(c1) == len(c2) == 30
    m1 = mutation(c1, problem.action_space, mutation_rate=0.1, rng=rng)
    assert len(m1) == 30 and m1 != c1
    m2 = mutate_non_lethal(c2, problem, mutation_rate=0.1, rng=rng)
    assert len(m2) == 30

    solver = make_ga_solver(GAConfig(population_size=60, generations=100, seed=42))
    agent = ActionSequenceAgent(solver=solver)
    report = agent.solve(problem)
    assert report.solved is True
    assert report.simulation.final_state.is_empty()
    final_executed = agent.execute_plan(problem, report.best_chromosome)
    assert final_executed.is_empty()


def test_lethal_invalid_mode_returns_zero_and_resamples():
    initial = SandboxState.from_lists([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    lethal_problem = ActionSequenceProblem(initial, chromosome_length=1, lethal_invalid=True)
    # Invalid move on empty (0, 0) must return 0.0 fitness
    bad = (Action(ActionType.H, floor=0, col=0),)
    assert fitness_function(bad, lethal_problem) == 0.0
    # Valid move on (4, 0) empties tower and gets positive goal fitness
    good = (Action(ActionType.H, floor=4, col=0),)
    assert fitness_function(good, lethal_problem) > 9000.0
    # mutate_non_lethal searches for a non-lethal replacement when lethal_invalid=True
    rng = random.Random(7)
    res = mutate_non_lethal(bad, lethal_problem, mutation_rate=1.0, lethal_resample_attempts=30, rng=rng)
    assert len(res) == 1

