"""AIMA-style Problem abstraction and Action-Sequence Problem implementation.

In ActionSequenceProblem:
- Each candidate solution is a fixed-length action sequence (chromosome) of length N.
- `goal_test(sequence)` returns bool: whether executing the sequence from initial_state
  reaches the sandbox goal at or before step N.
- `path_cost(sequence)` returns float: total cost accumulated until goal is reached
  (or until step N if goal is not reached).
- `value(sequence)` / `fitness(sequence)` returns float:
    * If goal_test(sequence) is True:  LARGE_NUMBER - path_cost(sequence)
    * If goal_test(sequence) is False: continuous partial-progress score in [0, 1000)
"""

from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from typing import Callable, Generic, List, Literal, Optional, Sequence, Tuple, TypeVar, overload

from .environment import SandboxEnvironment
from .models import Action, Chromosome, SandboxState, SimulationResult

TState = TypeVar("TState")
TActionSeq = TypeVar("TActionSeq", List[Action], Chromosome)
CrossoverMode = Literal["single", "two", "uniform", "random"]
ScaleTransform = Literal["linear", "log", "sqrt", "exp"]


def _apply_scale(value: float, mode: ScaleTransform) -> float:
    """Applies a monotonic non-decreasing transform f or g to a non-negative scalar."""
    v = max(0.0, float(value))
    if mode == "linear":
        return v
    if mode == "log":
        return math.log1p(v)
    if mode == "sqrt":
        return math.sqrt(v)
    if mode == "exp":
        return math.expm1(min(v, 20.0))
    raise ValueError(f"Unsupported scale transform: {mode}")


@overload
def mutation(
    sequence: List[Action],
    action_space: Sequence[Action],
    mutation_rate: float = 0.15,
    ensure_change: bool = True,
) -> List[Action]: ...


@overload
def mutation(
    sequence: Chromosome,
    action_space: Sequence[Action],
    mutation_rate: float = 0.15,
    ensure_change: bool = True,
) -> Chromosome: ...


def mutation(
    sequence: Sequence[Action],
    action_space: Sequence[Action],
    mutation_rate: float = 0.15,
    ensure_change: bool = True,
    rng: Optional[random.Random] = None,
) -> Sequence[Action]:
    """Applies random mutations to an action sequence and returns the same type.

    Supports the three mutation operators from Step 6-2-a:
    1. Action replacement at random position(s)
    2. Swap between two random positions
    3. Segment reversal between two random positions

    Defaults to `time.time_ns()` seeding when `rng` is omitted.
    """
    if not sequence or not action_space:
        return list(sequence) if isinstance(sequence, list) else tuple(sequence)

    local_rng = rng or random.Random(time.time_ns())
    genes: List[Action] = list(sequence)
    n = len(genes)
    mutated = False

    def _mutate_at(idx: int) -> None:
        roll = local_rng.random()
        if n >= 2 and roll < 0.25:
            # Swap mutation between two positions
            j = local_rng.randrange(n)
            while j == idx:
                j = local_rng.randrange(n)
            genes[idx], genes[j] = genes[j], genes[idx]
        elif n >= 3 and roll < 0.35:
            # Segment inversion mutation
            j = local_rng.randrange(n)
            left, right = (idx, j) if idx < j else (j, idx)
            if left < right:
                genes[left : right + 1] = reversed(genes[left : right + 1])
            else:
                candidates = [a for a in action_space if a != genes[idx]]
                if candidates:
                    genes[idx] = local_rng.choice(candidates)
        else:
            # Point mutation: replace gene with a different action from action_space
            candidates = [a for a in action_space if a != genes[idx]]
            genes[idx] = local_rng.choice(candidates) if candidates else local_rng.choice(action_space)

    for i in range(n):
        if local_rng.random() < mutation_rate:
            _mutate_at(i)
            mutated = True

    if ensure_change and not mutated:
        _mutate_at(local_rng.randrange(n))

    if isinstance(sequence, list):
        return genes
    return tuple(genes)


@overload
def crossover(
    parent1: List[Action],
    parent2: List[Action],
    mode: CrossoverMode = "random",
) -> Tuple[List[Action], List[Action]]: ...


@overload
def crossover(
    parent1: Chromosome,
    parent2: Chromosome,
    mode: CrossoverMode = "random",
) -> Tuple[Chromosome, Chromosome]: ...


def crossover(
    parent1: Sequence[Action],
    parent2: Sequence[Action],
    mode: CrossoverMode = "random",
    rng: Optional[random.Random] = None,
) -> Tuple[Sequence[Action], Sequence[Action]]:
    """Combines two action sequences using crossover and returns two children
    of the same sequence types without mutating the parents.
    """
    p1 = list(parent1)
    p2 = list(parent2)
    n = min(len(p1), len(p2))

    if n <= 1:
        out1: Sequence[Action] = p1 if isinstance(parent1, list) else tuple(p1)
        out2: Sequence[Action] = p2 if isinstance(parent2, list) else tuple(p2)
        return out1, out2

    local_rng = rng or random.Random(time.time_ns())

    chosen_mode = mode
    if chosen_mode == "random":
        chosen_mode = "two" if (n >= 3 and local_rng.random() < 0.5) else "single"
    elif chosen_mode == "two" and n < 3:
        chosen_mode = "single"

    if chosen_mode == "single":
        point = local_rng.randint(1, n - 1)
        c1 = p1[:point] + p2[point:]
        c2 = p2[:point] + p1[point:]
    elif chosen_mode == "two":
        pt1 = local_rng.randint(1, n - 2)
        pt2 = local_rng.randint(pt1 + 1, n - 1)
        c1 = p1[:pt1] + p2[pt1:pt2] + p1[pt2:]
        c2 = p2[:pt1] + p1[pt1:pt2] + p2[pt2:]
    elif chosen_mode == "uniform":
        c1 = []
        c2 = []
        for i in range(n):
            if local_rng.random() < 0.5:
                c1.append(p1[i])
                c2.append(p2[i])
            else:
                c1.append(p2[i])
                c2.append(p1[i])
        c1.extend(p1[n:])
        c2.extend(p2[n:])
    else:
        raise ValueError(f"Unsupported crossover mode: {mode}")

    child1: Sequence[Action] = c1 if isinstance(parent1, list) else tuple(c1)
    child2: Sequence[Action] = c2 if isinstance(parent2, list) else tuple(c2)
    return child1, child2


class BaseProblem(ABC, Generic[TState]):
    """Abstract base class for optimization / local-search problems."""

    @abstractmethod
    def goal_test(self, candidate: TState) -> bool:
        """Returns True if `candidate` satisfies the problem goal."""

    @abstractmethod
    def path_cost(self, candidate: TState) -> float:
        """Returns the path cost of `candidate`."""

    @abstractmethod
    def value(self, candidate: TState) -> float:
        """Objective / fitness function to MAXIMIZE."""

    def fitness(self, candidate: TState) -> float:
        """Alias for `value(candidate)` used by Genetic Algorithms."""
        return self.value(candidate)


class ActionSequenceProblem(BaseProblem[Sequence[Action]]):
    """Sand Tower problem formulated over fixed-length action sequences (chromosomes)."""

    def __init__(
        self,
        initial_state: SandboxState,
        env: Optional[SandboxEnvironment] = None,
        chromosome_length: int = 30,
        large_number: float = 10_000.0,
        invalid_action_penalty: float = 1.0,
        include_noop: bool = False,
        w1: float = 35.0,
        w2: float = 2.0,
        conflict_transform: ScaleTransform = "linear",
        cost_transform: ScaleTransform = "log",
        non_goal_base: Optional[float] = None,
        lethal_invalid: bool = False,
    ) -> None:
        if chromosome_length <= 0:
            raise ValueError("chromosome_length must be a positive integer.")
        self.initial_state = initial_state
        self.env = env or SandboxEnvironment(
            floors=initial_state.floors,
            cols=initial_state.cols,
            capacity=initial_state.capacity,
        )
        self.chromosome_length = chromosome_length
        self.large_number = large_number
        self.invalid_action_penalty = invalid_action_penalty
        self.w1 = w1
        self.w2 = w2
        self.conflict_transform: ScaleTransform = conflict_transform
        self.cost_transform: ScaleTransform = cost_transform
        self.non_goal_base = (
            non_goal_base
            if non_goal_base is not None
            else min(500.0, max(50.0, 0.45 * large_number))
        )
        self.lethal_invalid = lethal_invalid
        self.action_space = self.env.all_actions(include_noop=include_noop)

        self._initial_sand = initial_state.total_sand()
        self._initial_weighted_dist = initial_state.weighted_vertical_distance()

    def simulate(
        self,
        sequence: Sequence[Action],
        record_trace: bool = False,
    ) -> SimulationResult:
        """Simulates `sequence` from `initial_state` with early stopping upon reaching goal.

        Also tracks the minimum `conflict_number` observed along the trajectory
        and the path cost accumulated up to the first step achieving that minimum.
        """
        chrom: Chromosome = tuple(sequence[: self.chromosome_length])
        current = self.initial_state
        trace: List[SandboxState] = [current] if record_trace else []
        init_conflict = current.non_empty_boxes()

        if current.is_empty():
            return SimulationResult(
                sequence=chrom,
                final_state=current,
                reached_goal=True,
                goal_step=0,
                steps_executed=0,
                effective_actions=(),
                effective_cost=0.0,
                invalid_count=0,
                total_cost=0.0,
                min_conflict_number=0,
                step_at_min_conflict=0,
                cost_at_min_conflict=0.0,
                min_conflict_state=current,
                states_trace=tuple(trace),
            )

        effective_actions: List[Action] = []
        effective_cost = 0.0
        invalid_count = 0
        reached_goal = False
        goal_step: Optional[int] = None
        steps_executed = 0

        min_conflict = init_conflict
        step_at_min_conflict = 0
        cost_at_min_conflict = 0.0
        min_conflict_state = current

        for idx, action in enumerate(chrom):
            steps_executed = idx + 1
            res = self.env.step(current, action)
            if res.applied:
                current = res.next_state
                effective_actions.append(action)
                effective_cost += res.cost
                if record_trace:
                    trace.append(current)
            else:
                invalid_count += 1

            running_cost = effective_cost + (invalid_count * self.invalid_action_penalty)
            cur_conflict = current.non_empty_boxes()
            if cur_conflict < min_conflict:
                min_conflict = cur_conflict
                step_at_min_conflict = steps_executed
                cost_at_min_conflict = running_cost
                min_conflict_state = current

            if current.is_empty():
                reached_goal = True
                goal_step = steps_executed
                break  # Early goal termination before reaching N

        total_cost = effective_cost + (invalid_count * self.invalid_action_penalty)

        return SimulationResult(
            sequence=chrom,
            final_state=current,
            reached_goal=reached_goal,
            goal_step=goal_step,
            steps_executed=steps_executed,
            effective_actions=tuple(effective_actions),
            effective_cost=effective_cost,
            invalid_count=invalid_count,
            total_cost=total_cost,
            min_conflict_number=min_conflict,
            step_at_min_conflict=step_at_min_conflict,
            cost_at_min_conflict=cost_at_min_conflict,
            min_conflict_state=min_conflict_state,
            states_trace=tuple(trace),
        )

    def goal_test(self, candidate: Sequence[Action]) -> bool:
        """Returns True iff the action sequence empties the tower within N steps."""
        return self.simulate(candidate, record_trace=False).reached_goal

    def path_cost(self, candidate: Sequence[Action]) -> float:
        """Returns the path cost accumulated up to goal (or end of sequence)."""
        return self.simulate(candidate, record_trace=False).total_cost

    def value_from_simulation(self, sim: SimulationResult) -> float:
        """Computes fitness directly from an existing SimulationResult (avoids re-simulating)."""
        if self.lethal_invalid and sim.invalid_count > 0:
            return 0.0

        if sim.reached_goal:
            return max(1e-6, self.large_number - sim.total_cost)

        # Non-goal evaluation using min_conflict_number and cost_at_min_conflict (Steps 4 & 5)
        conflict_penalty = self.w1 * _apply_scale(sim.min_conflict_number, self.conflict_transform)
        cost_penalty = self.w2 * _apply_scale(sim.cost_at_min_conflict, self.cost_transform)

        ref_state = sim.min_conflict_state or sim.final_state
        rem_sand = ref_state.total_sand()
        emptied_ratio = (
            (self._initial_sand - rem_sand) / self._initial_sand
            if self._initial_sand > 0
            else 0.0
        )
        sand_tie_breaker = 25.0 * max(0.0, emptied_ratio)

        raw = self.non_goal_base - conflict_penalty - cost_penalty + sand_tie_breaker
        non_goal_cap = max(1.0, self.non_goal_base + 25.0)
        return max(0.0, min(non_goal_cap, raw))

    def value(self, candidate: Sequence[Action]) -> float:
        """Evaluates the quality (fitness) of an action sequence (Step 5).

        - If lethal_invalid is True and any invalid action occurred: returns 0.0.
        - If goal_test is True:  large_number - path_cost (kept positive).
        - If goal_test is False: non_goal_base - w1 * f(min_conflict) - w2 * g(cost_at_min_conflict)
          plus a bounded partial sand-progress tie-breaker, strictly below goal fitness.
        """
        sim = self.simulate(candidate, record_trace=False)
        return self.value_from_simulation(sim)

    # ---- Helper methods for Local Search & Genetic Algorithms ----

    def random_chromosome(self, rng: Optional[random.Random] = None) -> Chromosome:
        """Generates a random action sequence of length `chromosome_length`."""
        r = rng or random.Random(time.time_ns())
        return tuple(r.choice(self.action_space) for _ in range(self.chromosome_length))

    def mutation(
        self,
        sequence: TActionSeq,
        mutation_rate: float = 0.15,
        ensure_change: bool = True,
        rng: Optional[random.Random] = None,
    ) -> TActionSeq:
        """Mutation operator taking a sequence of actions and returning the same type."""
        return mutation(
            sequence,
            action_space=self.action_space,
            mutation_rate=mutation_rate,
            ensure_change=ensure_change,
            rng=rng,
        )

    def crossover(
        self,
        parent1: TActionSeq,
        parent2: TActionSeq,
        mode: CrossoverMode = "random",
        rng: Optional[random.Random] = None,
    ) -> Tuple[TActionSeq, TActionSeq]:
        """Crossover operator taking two action sequences and returning two children."""
        return crossover(parent1, parent2, mode=mode, rng=rng)

    def random_neighbor(
        self,
        chromosome: Sequence[Action],
        rng: Optional[random.Random] = None,
    ) -> Chromosome:
        """Generates one random neighbor by mutating a single gene or swapping two genes."""
        r = rng or random.Random(time.time_ns())
        genes = list(chromosome[: self.chromosome_length])
        if len(genes) < 2 or r.random() < 0.75:
            idx = r.randrange(len(genes))
            current_gene = genes[idx]
            candidates = [a for a in self.action_space if a != current_gene]
            genes[idx] = r.choice(candidates)
        else:
            i, j = r.sample(range(len(genes)), 2)
            genes[i], genes[j] = genes[j], genes[i]
        return tuple(genes)

    def sample_neighbors(
        self,
        chromosome: Sequence[Action],
        count: int = 20,
        rng: Optional[random.Random] = None,
    ) -> List[Chromosome]:
        """Samples `count` neighboring chromosomes for Local Search (e.g., Hill Climbing)."""
        return [self.random_neighbor(chromosome, rng=rng) for _ in range(count)]


# ---- Standalone functions corresponding to Steps 3, 4, and 5 ----


def Path_Goal_Test(sequence: Sequence[Action], problem: ActionSequenceProblem) -> bool:
    """Step 3: Standalone Goal_test taking an action sequence and returning bool."""
    return problem.goal_test(sequence)


def Successful_Path_Test(sequence: Sequence[Action], problem: ActionSequenceProblem) -> bool:
    """Step 3: Alias for `Path_Goal_Test` matching project specification naming."""
    return problem.goal_test(sequence)


def successful_path(sequence: Sequence[Action], problem: ActionSequenceProblem) -> bool:
    """Step 3: Alias for `Path_Goal_Test` matching lecture naming."""
    return problem.goal_test(sequence)


def conflict_number(state: SandboxState) -> int:
    """Step 4: Heuristic conflict metric — number of boxes still containing sand (0 at goal)."""
    return state.non_empty_boxes()


def sequence_conflict_number(sequence: Sequence[Action], problem: ActionSequenceProblem) -> int:
    """Step 4: Minimum conflict_number observed across executing `sequence` from initial_state."""
    return problem.simulate(sequence, record_trace=False).min_conflict_number


def fitness_function(sequence: Sequence[Action], problem: ActionSequenceProblem) -> float:
    """Step 5: Standalone Fitness / Value Function returning a scalar to maximize."""
    return problem.value(sequence)
