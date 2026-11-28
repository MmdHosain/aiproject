"""Agent abstraction that solves an ActionSequenceProblem and executes the winning plan."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .models import Action, Chromosome, SandboxState, SimulationResult
from .problem import ActionSequenceProblem

# A solver takes an ActionSequenceProblem and returns the best Chromosome found.
SolverFn = Callable[[ActionSequenceProblem], Chromosome]


@dataclass(frozen=True)
class AgentRunReport:
    """Structured report produced when an agent solves and executes a problem."""

    best_chromosome: Chromosome
    simulation: SimulationResult
    fitness: float
    solved: bool


class BaseAgent(ABC):
    """Abstract base class for problem-solving agents."""

    @abstractmethod
    def solve(self, problem: ActionSequenceProblem) -> AgentRunReport:
        """Finds an action sequence for `problem` and evaluates it."""


class ActionSequenceAgent(BaseAgent):
    """Problem-solving agent operating over action-sequence chromosomes.

    Decouples the search/optimization strategy (`solver`) from problem formulation
    and step-by-step execution on the sandbox environment.
    """

    def __init__(self, solver: Optional[SolverFn] = None) -> None:
        self._solver: SolverFn = solver or self._default_random_baseline

    @staticmethod
    def _default_random_baseline(problem: ActionSequenceProblem) -> Chromosome:
        """Simple baseline that samples random chromosomes and picks the highest value."""
        best_chrom = problem.random_chromosome()
        best_val = problem.value(best_chrom)
        for _ in range(100):
            cand = problem.random_chromosome()
            val = problem.value(cand)
            if val > best_val:
                best_val = val
                best_chrom = cand
        return best_chrom

    def solve(self, problem: ActionSequenceProblem) -> AgentRunReport:
        """Runs the configured solver and verifies the resulting sequence."""
        best_chrom = tuple(self._solver(problem))
        sim = problem.simulate(best_chrom, record_trace=True)
        fit = problem.value(best_chrom)
        return AgentRunReport(
            best_chromosome=best_chrom,
            simulation=sim,
            fitness=fit,
            solved=sim.reached_goal,
        )

    def execute_plan(
        self,
        problem: ActionSequenceProblem,
        sequence: Sequence[Action],
    ) -> SandboxState:
        """Executes the effective prefix of `sequence` on the environment and returns the final state."""
        sim = problem.simulate(sequence, record_trace=False)
        return sim.final_state
