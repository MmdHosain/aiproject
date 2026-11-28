"""Core immutable data models for the Action-Sequence Sand Tower formulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Tuple

EPS: float = 1e-4
DISCRETE_LEVELS: Tuple[float, ...] = (0.0, 0.5, 1.0)


class ActionType(str, Enum):
    """Types of gate actions in the Sand Tower sandbox.

    - H (Action a): top-down gate at (floor, col), cost = 1 + 4 * (s + s')
    - V (Action b): side gate between col 0 and col 1 at floor, cost = 1
    """

    H = "H"  # Action a: top-down gate
    V = "V"  # Action b: side gate
    NOOP = "NOOP"  # Optional explicit no-operation gene


@dataclass(frozen=True)
class Action:
    """A single gene in an action-sequence chromosome."""

    action_type: ActionType
    floor: int
    col: int = 0

    def __str__(self) -> str:
        if self.action_type == ActionType.H:
            return f"a:H(F{self.floor + 1},C{self.col})"
        if self.action_type == ActionType.V:
            return f"b:V(F{self.floor + 1})"
        return "NOOP"


Chromosome = Tuple[Action, ...]


@dataclass(frozen=True)
class SandboxState:
    """Immutable snapshot of the Sand Tower physical environment.

    In discrete mode, each box holds a value in {0.0, 0.5, 1.0} with capacity = 1.0.
    """

    grid: Tuple[Tuple[float, ...], ...]
    h_valves: Tuple[Tuple[bool, ...], ...]
    capacity: float = 1.0

    @property
    def floors(self) -> int:
        return len(self.grid)

    @property
    def cols(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    @classmethod
    def from_lists(
        cls,
        grid: Sequence[Sequence[float]],
        h_valves: Optional[Sequence[Sequence[bool]]] = None,
        capacity: float = 1.0,
    ) -> "SandboxState":
        floors = len(grid)
        cols = len(grid[0]) if floors > 0 else 0
        norm_grid = tuple(tuple(float(v) for v in row) for row in grid)
        if h_valves is None:
            norm_valves = tuple(tuple(False for _ in range(cols)) for _ in range(floors))
        else:
            norm_valves = tuple(tuple(bool(v) for v in row) for row in h_valves)
        return cls(grid=norm_grid, h_valves=norm_valves, capacity=capacity)

    def total_sand(self) -> float:
        """Total amount of sand remaining in all boxes."""
        return sum(val for row in self.grid for val in row)

    def non_empty_boxes(self) -> int:
        """Number of boxes that still contain sand (> EPS); serves as Conflict Number."""
        return sum(1 for row in self.grid for val in row if val > EPS)

    def is_empty(self) -> bool:
        """True iff all boxes are effectively empty (sandbox goal condition)."""
        return self.total_sand() <= EPS

    def weighted_vertical_distance(self) -> float:
        """Sum of (floors - r) * sand_amount; measures remaining vertical work to exit."""
        floors = self.floors
        return sum(
            (floors - r) * self.grid[r][c]
            for r in range(floors)
            for c in range(self.cols)
        )


@dataclass(frozen=True)
class TransitionResult:
    """Outcome of applying a single action to a SandboxState."""

    next_state: SandboxState
    applied: bool
    cost: float
    reason: str = ""


@dataclass(frozen=True)
class SimulationResult:
    """Complete evaluation trace of executing an action sequence from initial_state."""

    sequence: Chromosome
    final_state: SandboxState
    reached_goal: bool
    goal_step: Optional[int]  # 0..N if reached_goal, else None
    steps_executed: int  # Number of genes inspected before stopping
    effective_actions: Tuple[Action, ...]
    effective_cost: float
    invalid_count: int
    total_cost: float
    min_conflict_number: int = 0
    step_at_min_conflict: int = 0
    cost_at_min_conflict: float = 0.0
    min_conflict_state: Optional[SandboxState] = None
    states_trace: Tuple[SandboxState, ...] = field(default_factory=tuple)

    def effective_prefix(self) -> List[Action]:
        """Returns only the valid actions that moved the state toward the result."""
        return list(self.effective_actions)
