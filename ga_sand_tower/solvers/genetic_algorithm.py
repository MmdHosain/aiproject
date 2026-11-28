"""Genetic Algorithm solver (Steps 6 & 7) for ActionSequenceProblem."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

from ..models import Action, Chromosome, SimulationResult
from ..problem import ActionSequenceProblem, CrossoverMode, crossover, mutation

SelectionMethod = Literal["tournament", "roulette", "boltzmann", "deterministic"]
FitnessFn = Callable[[Chromosome], float]


def initialize_population(
    problem: ActionSequenceProblem,
    population_size: int,
    rng: Optional[random.Random] = None,
) -> List[Chromosome]:
    """Step 6-1: Standalone initial population generator of fixed-length chromosomes."""
    local_rng = rng or random.Random(time.time_ns())
    return [problem.random_chromosome(rng=local_rng) for _ in range(population_size)]


def mutate_non_lethal(
    sequence: Sequence[Action],
    problem: ActionSequenceProblem,
    mutation_rate: float = 0.08,
    ensure_change: bool = True,
    lethal_resample_attempts: int = 10,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """Step 6-2-a: Mutation with lethal-mutation guard (resamples if fitness == 0)."""
    local_rng = rng or random.Random(time.time_ns())
    chrom = tuple(sequence)
    mutated = tuple(
        mutation(
            chrom,
            action_space=problem.action_space,
            mutation_rate=mutation_rate,
            ensure_change=ensure_change,
            rng=local_rng,
        )
    )
    if not problem.lethal_invalid or lethal_resample_attempts <= 0:
        return mutated
    for _ in range(lethal_resample_attempts):
        if problem.value(mutated) > 0.0:
            return mutated
        mutated = tuple(
            mutation(
                chrom,
                action_space=problem.action_space,
                mutation_rate=mutation_rate,
                ensure_change=ensure_change,
                rng=local_rng,
            )
        )
    return mutated


def select(
    population: Sequence[Chromosome],
    fitness_fn: FitnessFn,
    method: SelectionMethod = "tournament",
    tournament_k: int = 4,
    tournament_size: Optional[int] = None,
    temperature: float = 50.0,
    fitnesses: Optional[Sequence[float]] = None,
    rng: Optional[random.Random] = None,
) -> List[Chromosome]:
    """Step 7: Builds a Mating Pool of the same size as `population`.

    - Input `population` is a list/sequence of `P` chromosomes (e.g. P=50 or 100).
    - Calls `fitness_fn` on every individual (unless precomputed `fitnesses` are passed).
    - Returns a Mating Pool list of length `P` (duplicates allowed) ordered as
      consecutive parent pairs `(i, i+1)` ready for Crossover.
    """
    pop_size = len(population)
    if pop_size == 0:
        return []

    local_rng = rng or random.Random(time.time_ns())
    scores = [float(f) for f in fitnesses] if fitnesses is not None else [float(fitness_fn(c)) for c in population]

    if method == "tournament":
        k_val = tournament_size if tournament_size is not None else tournament_k
        k = max(1, min(k_val, pop_size))
        mating_pool: List[Chromosome] = []
        for _ in range(pop_size):
            contenders = local_rng.sample(range(pop_size), k)
            winner_idx = max(contenders, key=lambda idx: scores[idx])
            mating_pool.append(tuple(population[winner_idx]))
        return mating_pool

    if method == "roulette":
        min_score = min(scores)
        shifted = [s - min_score + 1e-6 for s in scores] if min_score <= 0.0 else [max(s, 1e-6) for s in scores]
        total = sum(shifted)
        if total <= 0.0:
            return [tuple(local_rng.choice(population)) for _ in range(pop_size)]
        weights = [v / total for v in shifted]
        chosen = local_rng.choices(population, weights=weights, k=pop_size)
        return [tuple(c) for c in chosen]

    if method == "boltzmann":
        temp = max(1e-3, float(temperature))
        max_s = max(scores)
        exps = [math.exp(max(-50.0, min(0.0, (s - max_s) / temp))) for s in scores]
        total = sum(exps)
        weights = [e / total for e in exps] if total > 0.0 else None
        chosen = local_rng.choices(population, weights=weights, k=pop_size)
        return [tuple(c) for c in chosen]

    if method == "deterministic":
        # Deterministic rank/truncation selection: top individuals fill the mating pool
        ranked_indices = sorted(range(pop_size), key=lambda i: scores[i], reverse=True)
        elite_half = max(1, pop_size // 2)
        mating_pool = []
        for i in range(pop_size):
            idx = ranked_indices[i % elite_half]
            mating_pool.append(tuple(population[idx]))
        return mating_pool

    raise ValueError(f"Unsupported selection method: {method}")


# Specification-friendly alias (Step 7)
Select = select


@dataclass(frozen=True)
class GAConfig:
    """Hyperparameters for the Genetic Algorithm (Step 6 & Step 7)."""

    population_size: int = 80
    generations: int = 250
    crossover_rate: float = 0.85
    mutation_rate: float = 0.08
    crossover_mode: CrossoverMode = "random"
    selection_method: SelectionMethod = "tournament"
    tournament_k: int = 4
    elitism_count: int = 4
    temperature_init: float = 100.0
    temperature_decay: float = 0.98
    lethal_resample_attempts: int = 0  # >0 resamples if mutation yields 0 fitness
    seed: Optional[int] = None


@dataclass(frozen=True)
class GenerationStats:
    """Per-generation telemetry recorded during GA evolution."""

    generation: int
    best_fitness: float
    current_max_fitness: float
    avg_fitness: float
    best_reached_goal: bool
    best_total_cost: float
    best_effective_cost: float
    best_min_conflict: int
    goal_count_in_pop: int


@dataclass(frozen=True)
class GAResult:
    """Complete result of running GeneticAlgorithm on an ActionSequenceProblem."""

    best_chromosome: Chromosome
    best_simulation: SimulationResult
    best_fitness: float
    solved: bool
    generations_run: int
    first_goal_generation: Optional[int]
    runtime_seconds: float
    history: Tuple[GenerationStats, ...] = field(default_factory=tuple)


class GeneticAlgorithm:
    """Population-based Genetic Algorithm operating over fixed-length action sequences."""

    def __init__(self, problem: ActionSequenceProblem, config: Optional[GAConfig] = None) -> None:
        self.problem = problem
        self.config = config or GAConfig()
        if self.config.population_size < 2:
            raise ValueError("population_size must be at least 2.")
        self.rng = (
            random.Random(self.config.seed)
            if self.config.seed is not None
            else random.Random(time.time_ns())
        )
        self._eval_cache: Dict[Chromosome, Tuple[float, SimulationResult]] = {}

    def _evaluate(self, chrom: Chromosome) -> Tuple[float, SimulationResult]:
        cached = self._eval_cache.get(chrom)
        if cached is not None:
            return cached
        sim = self.problem.simulate(chrom, record_trace=False)
        fit = self.problem.value_from_simulation(sim)
        self._eval_cache[chrom] = (fit, sim)
        return fit, sim

    def initialize_population(self) -> List[Chromosome]:
        """Step 6-1: Creates an initial random population of fixed-length chromosomes."""
        return [
            self.problem.random_chromosome(rng=self.rng)
            for _ in range(self.config.population_size)
        ]

    def _mutate_with_lethal_guard(self, chrom: Chromosome) -> Chromosome:
        """Applies mutation; if `lethal_resample_attempts > 0` and fitness is 0, resamples."""
        mutated = mutation(
            chrom,
            action_space=self.problem.action_space,
            mutation_rate=self.config.mutation_rate,
            ensure_change=False,
            rng=self.rng,
        )
        attempts = self.config.lethal_resample_attempts
        if attempts <= 0:
            return tuple(mutated)

        fit, _ = self._evaluate(tuple(mutated))
        for _ in range(attempts):
            if fit > 0.0:
                return tuple(mutated)
            mutated = mutation(
                chrom,
                action_space=self.problem.action_space,
                mutation_rate=self.config.mutation_rate,
                ensure_change=True,
                rng=self.rng,
            )
            fit, _ = self._evaluate(tuple(mutated))
        return tuple(mutated)

    def run(self) -> GAResult:
        """Executes the full GA loop for `config.generations` generations without stopping early at first goal."""
        t0 = time.perf_counter()
        self._eval_cache.clear()
        cfg = self.config

        population = self.initialize_population()
        best_chrom: Optional[Chromosome] = None
        best_sim: Optional[SimulationResult] = None
        best_fitness = -float("inf")
        first_goal_gen: Optional[int] = None
        history: List[GenerationStats] = []
        temperature = cfg.temperature_init

        for gen in range(cfg.generations):
            evals = [self._evaluate(c) for c in population]
            fitnesses = [e[0] for e in evals]
            sims = [e[1] for e in evals]

            cur_max_idx = max(range(len(fitnesses)), key=lambda i: fitnesses[i])
            cur_max_fit = fitnesses[cur_max_idx]
            avg_fit = sum(fitnesses) / len(fitnesses)
            goal_count = sum(1 for s in sims if s.reached_goal)

            if cur_max_fit > best_fitness or best_chrom is None:
                best_fitness = cur_max_fit
                best_chrom = population[cur_max_idx]
                best_sim = sims[cur_max_idx]

            assert best_sim is not None
            if first_goal_gen is None and best_sim.reached_goal:
                first_goal_gen = gen

            history.append(
                GenerationStats(
                    generation=gen,
                    best_fitness=best_fitness,
                    current_max_fitness=cur_max_fit,
                    avg_fitness=avg_fit,
                    best_reached_goal=best_sim.reached_goal,
                    best_total_cost=best_sim.total_cost,
                    best_effective_cost=best_sim.effective_cost,
                    best_min_conflict=best_sim.min_conflict_number,
                    goal_count_in_pop=goal_count,
                )
            )

            # Elitism: preserve top unique/elite chromosomes directly
            ranked_indices = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
            next_population: List[Chromosome] = []
            seen_elites = set()
            for idx in ranked_indices:
                if len(next_population) >= min(cfg.elitism_count, cfg.population_size):
                    break
                cand = population[idx]
                if cand not in seen_elites:
                    next_population.append(cand)
                    seen_elites.add(cand)

            # Step 7: Selection -> Mating Pool
            mating_pool = select(
                population=population,
                fitness_fn=lambda c: self._evaluate(c)[0],
                method=cfg.selection_method,
                tournament_k=cfg.tournament_k,
                temperature=temperature,
                fitnesses=fitnesses,
                rng=self.rng,
            )

            # Step 6-2: Pairwise Crossover + Mutation until population_size is filled
            pair_idx = 0
            pool_len = len(mating_pool)
            while len(next_population) < cfg.population_size:
                p1 = mating_pool[pair_idx % pool_len]
                p2 = mating_pool[(pair_idx + 1) % pool_len]
                pair_idx += 2

                if self.rng.random() < cfg.crossover_rate:
                    c1, c2 = crossover(p1, p2, mode=cfg.crossover_mode, rng=self.rng)
                else:
                    c1, c2 = p1, p2

                c1 = self._mutate_with_lethal_guard(tuple(c1))
                next_population.append(c1)
                if len(next_population) < cfg.population_size:
                    c2 = self._mutate_with_lethal_guard(tuple(c2))
                    next_population.append(c2)

            population = next_population
            temperature *= cfg.temperature_decay

        assert best_chrom is not None
        final_trace_sim = self.problem.simulate(best_chrom, record_trace=True)

        return GAResult(
            best_chromosome=best_chrom,
            best_simulation=final_trace_sim,
            best_fitness=best_fitness,
            solved=final_trace_sim.reached_goal,
            generations_run=cfg.generations,
            first_goal_generation=first_goal_gen,
            runtime_seconds=time.perf_counter() - t0,
            history=tuple(history),
        )


def solve_with_ga(
    problem: ActionSequenceProblem,
    config: Optional[GAConfig] = None,
) -> GAResult:
    """Convenience helper running `GeneticAlgorithm` and returning full `GAResult`."""
    return GeneticAlgorithm(problem, config=config).run()


def make_ga_solver(config: Optional[GAConfig] = None) -> Callable[[ActionSequenceProblem], Chromosome]:
    """Creates a `SolverFn` compatible with `ActionSequenceAgent`."""

    def _solver(problem: ActionSequenceProblem) -> Chromosome:
        return GeneticAlgorithm(problem, config=config).run().best_chromosome

    return _solver
