"""Synchronous value iteration; experiments run only when explicitly called."""

from dataclasses import dataclass

import numpy as np

from environment import FiniteMarketMDP


@dataclass(frozen=True)
class ValueIterationResult:
    values: np.ndarray
    policy: np.ndarray
    values_at_initial: np.ndarray  # Includes V_0(S_0) at sweep k=0.
    deltas: np.ndarray
    converged: bool
    bellman_residual: float

    @property
    def sweeps(self) -> int:
        return self.deltas.size


def solve_value_iteration(model: FiniteMarketMDP, tolerance: float | None = None,
                          max_sweeps: int = 10_000) -> ValueIterationResult:
    tolerance = model.config.value_tolerance if tolerance is None else tolerance
    if not np.isfinite(tolerance) or tolerance <= 0 or max_sweeps < 1:
        raise ValueError("Require a positive finite tolerance and max_sweeps >= 1.")
    values = np.zeros(model.n_states)
    history = [0.0]
    deltas = []
    converged = False
    for _ in range(max_sweeps):
        # Every state uses the same previous value vector for a synchronous sweep.
        next_values = model.action_values(values).max(axis=1)
        delta = float(np.max(np.abs(next_values - values)))
        values = next_values
        history.append(float(values[model.config.initial_index]))
        deltas.append(delta)
        if delta <= tolerance:
            converged = True
            break
    final_q = model.action_values(values)
    # For exact ties, np.argmax selects the first action in the fixed ordering.
    policy = final_q.argmax(axis=1)
    residual = float(np.max(np.abs(final_q.max(axis=1) - values)))
    return ValueIterationResult(values, policy, np.asarray(history), np.asarray(deltas), converged, residual)

