"""Optimal state-space search baselines (A* and Uniform Cost Search) for SandboxEnvironment."""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from ..environment import SandboxEnvironment
from ..models import Action, EPS, SandboxState


@dataclass(frozen=True)
class SearchResult:
    """Result returned by state-space search algorithms (A* / UCS)."""

    algorithm: str
    success: bool
    cost: float
    actions: Tuple[Action, ...]
    nodes_expanded: int
    depth: int
    runtime_seconds: float


def _state_key(state: SandboxState) -> Tuple:
    """Hashable canonical key for a SandboxState."""
    rounded_grid = tuple(tuple(round(v, 4) for v in row) for row in state.grid)
    return (rounded_grid, state.h_valves)


def admissible_sand_heuristic(state: SandboxState) -> float:
    """Consistent & strictly admissible heuristic for discrete SandboxEnvironment.

    In discrete mode, `V` only splits `(1.0, 0.0) -> (0.5, 0.5)` (cost 1.0) and never
    empties any box. Therefore, every box `(r, c)` that currently holds sand `s > 0`
    and has a closed bottom gate (`not h_valves[r][c]`) must eventually execute `H(r, c)`
    (paying at least `1 + 4*s`, or `1 + 3 + 3 = 7 >= 5` if split by `V` first).
    Furthermore, if the exit floor (`r = floors - 1`) is completely empty while sand
    remains above, at least one exit `H` action (cost >= 3.0) must execute later.
    """
    if state.is_empty():
        return 0.0

    lb = 0.0
    for r in range(state.floors):
        for c in range(state.cols):
            amt = state.grid[r][c]
            if amt > EPS and not state.h_valves[r][c]:
                lb += 1.0 + 4.0 * amt

    bottom_row = state.grid[state.floors - 1]
    if all(v <= EPS for v in bottom_row):
        lb += 3.0
    return lb


def _zero_heuristic(_state: SandboxState) -> float:
    return 0.0


def _best_first_graph_search(
    initial_state: SandboxState,
    env: Optional[SandboxEnvironment],
    heuristic_fn: Callable[[SandboxState], float],
    algorithm_name: str,
    max_expansions: int = 100_000,
) -> SearchResult:
    """Shared best-first graph search powering both A* and UCS."""
    t0 = time.perf_counter()
    sim_env = env or SandboxEnvironment(
        floors=initial_state.floors,
        cols=initial_state.cols,
        capacity=initial_state.capacity,
    )

    if initial_state.is_empty():
        return SearchResult(
            algorithm=algorithm_name,
            success=True,
            cost=0.0,
            actions=(),
            nodes_expanded=0,
            depth=0,
            runtime_seconds=time.perf_counter() - t0,
        )

    all_actions = sim_env.all_actions(include_noop=False)

    # Parent pointers stored compactly by integer node_id: (parent_id, action)
    parents: List[Tuple[Optional[int], Optional[Action]]] = [(None, None)]
    states: List[SandboxState] = [initial_state]
    depths: List[int] = [0]

    start_h = heuristic_fn(initial_state)
    # Heap item: (f, h, g, tie_id, node_id)
    open_heap: List[Tuple[float, float, float, int, int]] = [(start_h, start_h, 0.0, 0, 0)]
    best_g: Dict[Tuple, float] = {_state_key(initial_state): 0.0}

    nodes_expanded = 0
    counter = 0

    while open_heap and nodes_expanded < max_expansions:
        _f, _h, g, _tie, node_id = heapq.heappop(open_heap)
        state = states[node_id]

        if state.is_empty():
            path: List[Action] = []
            curr: Optional[int] = node_id
            while curr is not None:
                parent_id, act = parents[curr]
                if act is not None:
                    path.append(act)
                curr = parent_id
            path.reverse()
            return SearchResult(
                algorithm=algorithm_name,
                success=True,
                cost=g,
                actions=tuple(path),
                nodes_expanded=nodes_expanded,
                depth=depths[node_id],
                runtime_seconds=time.perf_counter() - t0,
            )

        key = _state_key(state)
        if g > best_g.get(key, float("inf")) + EPS:
            continue

        nodes_expanded += 1
        next_depth = depths[node_id] + 1

        for act in all_actions:
            res = sim_env.step(state, act)
            if not res.applied:
                continue
            next_g = g + res.cost
            next_key = _state_key(res.next_state)
            if next_g + EPS < best_g.get(next_key, float("inf")):
                best_g[next_key] = next_g
                counter += 1
                child_id = len(states)
                states.append(res.next_state)
                parents.append((node_id, act))
                depths.append(next_depth)
                next_h = heuristic_fn(res.next_state)
                heapq.heappush(open_heap, (next_g + next_h, next_h, next_g, counter, child_id))

    return SearchResult(
        algorithm=algorithm_name,
        success=False,
        cost=float("inf"),
        actions=(),
        nodes_expanded=nodes_expanded,
        depth=0,
        runtime_seconds=time.perf_counter() - t0,
    )


def uniform_cost_search(
    initial_state: SandboxState,
    env: Optional[SandboxEnvironment] = None,
    max_expansions: int = 100_000,
) -> SearchResult:
    """Runs Uniform Cost Search (Dijkstra / A* with h=0) to find the exact optimal path."""
    return _best_first_graph_search(
        initial_state=initial_state,
        env=env,
        heuristic_fn=_zero_heuristic,
        algorithm_name="UCS",
        max_expansions=max_expansions,
    )


def a_star_search(
    initial_state: SandboxState,
    env: Optional[SandboxEnvironment] = None,
    heuristic_fn: Callable[[SandboxState], float] = admissible_sand_heuristic,
    max_expansions: int = 100_000,
) -> SearchResult:
    """Runs A* graph search with an admissible heuristic to find the exact optimal path."""
    return _best_first_graph_search(
        initial_state=initial_state,
        env=env,
        heuristic_fn=heuristic_fn,
        algorithm_name="A*",
        max_expansions=max_expansions,
    )
