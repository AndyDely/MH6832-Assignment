"""Policy iteration with linear-system evaluation and retention of tied current actions."""

from dataclasses import dataclass

import numpy as np

from environment import FiniteMarketMDP


@dataclass(frozen=True)
class PolicyIterationResult:
    values: np.ndarray
    policy: np.ndarray
    policy_history: tuple[np.ndarray, ...]  # All evaluated policies, including the initial one.
    values_at_initial: np.ndarray
    evaluation_residuals: np.ndarray
    first_improved_policy: np.ndarray
    converged: bool
    bellman_residual: float

    @property
    def evaluations(self) -> int:
        return len(self.policy_history)


def validate_policy(model: FiniteMarketMDP, policy: np.ndarray) -> np.ndarray:
    policy = np.asarray(policy)
    if policy.shape != (model.n_states,) or not np.issubdtype(policy.dtype, np.integer):
        raise ValueError("A deterministic policy needs one integer action ID per state.")
    if np.any(policy < 0) or np.any(policy >= len(model.actions)):
        raise ValueError("Invalid action ID.")
    if not model.feasible[np.arange(model.n_states), policy].all():
        raise ValueError("The policy contains infeasible actions.")
    return policy.astype(np.int64, copy=True)


def evaluate_policy(model: FiniteMarketMDP, policy: np.ndarray) -> np.ndarray:
    policy = validate_policy(model, policy)
    states = np.arange(model.n_states)
    p = model.transitions[states, policy, :model.n_states]
    r = model.rewards[states, policy]
    return np.linalg.solve(np.eye(model.n_states) - model.config.gamma * p, r)


def solve_policy_iteration(model: FiniteMarketMDP, initial_policy: np.ndarray | None = None,
                           max_rounds: int = 1_000) -> PolicyIterationResult:
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1.")
    policy = validate_policy(model, model.initial_policy() if initial_policy is None else initial_policy)
    policies, values_at_initial, evaluation_residuals = [], [], []
    first_improved = None
    converged = False
    for _ in range(max_rounds):
        values = evaluate_policy(model, policy)
        q = model.action_values(values)
        states = np.arange(model.n_states)
        policies.append(policy.copy())
        values_at_initial.append(float(values[model.config.initial_index]))
        evaluation_residuals.append(float(np.max(np.abs(q[states, policy] - values))))

        best_values = q.max(axis=1)
        improved = q.argmax(axis=1)
        keep_current = best_values - q[states, policy] <= model.config.tie_tolerance
        improved[keep_current] = policy[keep_current]
        if first_improved is None:
            first_improved = improved.copy()
        if np.array_equal(improved, policy):
            converged = True
            break
        # At the limit, return the last evaluated policy with its matching values.
        if len(policies) < max_rounds:
            policy = improved
    residual = float(np.max(np.abs(q.max(axis=1) - values)))
    return PolicyIterationResult(
        values, policy.copy(), tuple(policies), np.asarray(values_at_initial),
        np.asarray(evaluation_residuals), first_improved, converged, residual,
    )
