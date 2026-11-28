"""Deterministic physics engine and preset scenarios for the 5x2 Sand Tower sandbox.

Discrete Rules & Revised Cost Function:
- Tower dimensions: 5 floors x 2 columns (default).
- Each box takes discrete values in {0, 0.5, 1} (capacity = 1.0).
- Action a (H, top-down gate): cost = 1 + 4 * (s + s')
    where s is the upper box state BEFORE flushing and s' is its state AFTER flushing.
- Action b (V, side gate): cost = 1
    In discrete mode, ONLY valid when one box is 1 and the adjacent box is 0,
    splitting them into (0.5, 0.5).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Tuple

from .models import Action, ActionType, EPS, SandboxState, TransitionResult

DrainMode = Literal["discrete", "siphon"]


class SandboxEnvironment:
    """Pure, stateless physics engine for the 5x2 Sand Tower."""

    def __init__(
        self,
        floors: int = 5,
        cols: int = 2,
        capacity: float = 1.0,
        drain_mode: DrainMode = "discrete",
        side_gate_cost: float = 1.0,
    ) -> None:
        if cols != 2:
            raise ValueError("Sand Tower currently requires exactly 2 columns.")
        self.floors = floors
        self.cols = cols
        self.capacity = capacity
        self.drain_mode: DrainMode = drain_mode
        self.side_gate_cost = side_gate_cost

    def all_actions(self, include_noop: bool = False) -> Tuple[Action, ...]:
        """Returns the fixed action alphabet (gene pool) for chromosomes."""
        actions: List[Action] = []
        for r in range(self.floors):
            for c in range(self.cols):
                actions.append(Action(ActionType.H, floor=r, col=c))
        for r in range(self.floors):
            actions.append(Action(ActionType.V, floor=r, col=0))
        if include_noop:
            actions.append(Action(ActionType.NOOP, floor=-1, col=-1))
        return tuple(actions)

    @staticmethod
    def top_down_gate_cost(s_before: float, s_after: float) -> float:
        """Revised cost for Action a (top-down gate): 1 + 4 * (s + s')."""
        return 1.0 + 4.0 * (s_before + s_after)

    def _apply_gravity(
        self,
        grid: List[List[float]],
        h_valves: List[List[bool]],
    ) -> SandboxState:
        """Resolves downward gravity flow through open top-down gates and auto-closes empty ones."""
        changed = True
        iterations = 0
        max_iters = self.floors * 4

        while changed and iterations < max_iters:
            changed = False
            iterations += 1
            for r in range(self.floors - 1, -1, -1):
                for c in range(self.cols):
                    if h_valves[r][c] and grid[r][c] > EPS:
                        if r == self.floors - 1:
                            grid[r][c] = 0.0
                            changed = True
                        else:
                            space_below = self.capacity - grid[r + 1][c]
                            if space_below > EPS:
                                transfer = min(grid[r][c], space_below)
                                grid[r + 1][c] += transfer
                                grid[r][c] -= transfer
                                if grid[r][c] <= EPS:
                                    grid[r][c] = 0.0
                                changed = True

        # Auto-close any top-down gate whose upper box is now empty
        for r in range(self.floors):
            for c in range(self.cols):
                if h_valves[r][c] and grid[r][c] <= EPS:
                    h_valves[r][c] = False

        return SandboxState.from_lists(grid, h_valves, capacity=self.capacity)

    def step(self, state: SandboxState, action: Action) -> TransitionResult:
        """Executes one action on `state` and returns a TransitionResult."""
        if action.action_type == ActionType.NOOP:
            return TransitionResult(next_state=state, applied=False, cost=0.0, reason="noop")

        r, c = action.floor, action.col
        if r < 0 or r >= self.floors or c < 0 or c >= self.cols:
            return TransitionResult(next_state=state, applied=False, cost=0.0, reason="out_of_bounds")

        grid = [list(row) for row in state.grid]
        h_valves = [list(row) for row in state.h_valves]

        if action.action_type == ActionType.H:
            # Action a: top-down gate
            if h_valves[r][c]:
                return TransitionResult(next_state=state, applied=False, cost=0.0, reason="valve_already_open")
            if grid[r][c] <= EPS:
                return TransitionResult(next_state=state, applied=False, cost=0.0, reason="box_empty")

            s_before = grid[r][c]
            h_valves[r][c] = True
            next_state = self._apply_gravity(grid, h_valves)
            s_after = next_state.grid[r][c]
            step_cost = self.top_down_gate_cost(s_before, s_after)
            return TransitionResult(next_state=next_state, applied=True, cost=step_cost, reason="ok")

        if action.action_type == ActionType.V:
            # Action b: side gate
            left = grid[r][0]
            right = grid[r][1]

            if self.drain_mode == "discrete":
                # Strict discrete rule: side gate ONLY activates for (1, 0) or (0, 1)
                is_1_0 = abs(left - self.capacity) <= EPS and right <= EPS
                is_0_1 = abs(right - self.capacity) <= EPS and left <= EPS
                if not (is_1_0 or is_0_1):
                    return TransitionResult(
                        next_state=state,
                        applied=False,
                        cost=0.0,
                        reason="discrete_side_gate_requires_1_and_0",
                    )
                half = self.capacity / 2.0
                grid[r][0] = half
                grid[r][1] = half
            else:
                # Optional continuous/siphon mode
                if left <= EPS and right <= EPS:
                    return TransitionResult(next_state=state, applied=False, cost=0.0, reason="both_boxes_empty")
                if abs(left - right) <= EPS:
                    return TransitionResult(next_state=state, applied=False, cost=0.0, reason="already_balanced")

                total = left + right
                h0 = h_valves[r][0]
                h1 = h_valves[r][1]
                if not h0 and not h1:
                    grid[r][0] = total / 2.0
                    grid[r][1] = total / 2.0
                elif h0 and not h1:
                    avail = float("inf") if r == self.floors - 1 else (self.capacity - grid[r + 1][0])
                    drain = min(total, avail)
                    if r < self.floors - 1 and drain > EPS:
                        grid[r + 1][0] += drain
                    rem = total - drain
                    grid[r][0] = rem / 2.0
                    grid[r][1] = rem / 2.0
                elif not h0 and h1:
                    avail = float("inf") if r == self.floors - 1 else (self.capacity - grid[r + 1][1])
                    drain = min(total, avail)
                    if r < self.floors - 1 and drain > EPS:
                        grid[r + 1][1] += drain
                    rem = total - drain
                    grid[r][0] = rem / 2.0
                    grid[r][1] = rem / 2.0
                else:
                    avail0 = float("inf") if r == self.floors - 1 else (self.capacity - grid[r + 1][0])
                    avail1 = float("inf") if r == self.floors - 1 else (self.capacity - grid[r + 1][1])
                    total_avail = avail0 + avail1
                    drain = min(total, total_avail)
                    rem = total - drain
                    if r < self.floors - 1 and total_avail > EPS and drain > EPS:
                        d0 = min(avail0, drain * (avail0 / total_avail))
                        d1 = drain - d0
                        grid[r + 1][0] += d0
                        grid[r + 1][1] += d1
                    grid[r][0] = rem / 2.0
                    grid[r][1] = rem / 2.0

            next_state = self._apply_gravity(grid, h_valves)
            return TransitionResult(next_state=next_state, applied=True, cost=self.side_gate_cost, reason="ok")

        return TransitionResult(next_state=state, applied=False, cost=0.0, reason="unknown_action")

    def legal_actions(self, state: SandboxState) -> List[Action]:
        """Returns all actions that would actually apply on `state`."""
        return [act for act in self.all_actions() if self.step(state, act).applied]


PRESET_SCENARIOS: Dict[str, SandboxState] = {
    "prof_example_5x2": SandboxState.from_lists(
        grid=[
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    ),
    "simple_column": SandboxState.from_lists(
        grid=[
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    ),
    "half_trap": SandboxState.from_lists(
        grid=[
            [0.5, 0.0],
            [1.0, 0.5],
            [0.0, 0.0],
            [0.5, 1.0],
            [0.0, 0.0],
        ]
    ),
    "staircase_50": SandboxState.from_lists(
        grid=[
            [0.5, 0.0],
            [0.0, 0.5],
            [0.5, 0.0],
            [0.0, 0.5],
            [0.0, 0.0],
        ]
    ),
    "vertical_trap": SandboxState.from_lists(
        grid=[
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
        ],
        h_valves=[
            [True, False],
            [False, False],
            [False, False],
            [False, False],
            [False, False],
        ],
    ),
    "zigzag_dense": SandboxState.from_lists(
        grid=[
            [1.0, 0.5],
            [0.0, 1.0],
            [0.5, 0.0],
            [1.0, 0.0],
            [0.0, 0.5],
        ]
    ),
}
