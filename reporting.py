"""Create result DataFrames and figures in memory without saving files."""

import numpy as np
import pandas as pd

from environment import FiniteMarketMDP
from policy_iteration import PolicyIterationResult
from value_iteration import ValueIterationResult


def market_frames(model: FiniteMarketMDP) -> tuple[pd.DataFrame, pd.DataFrame]:
    market = model.market
    stocks_df = pd.DataFrame({
        "stock": np.arange(1, model.config.n_stocks + 1),
        "up_probability": market.up_probabilities,
        "up_return": [float(r) for r in market.up_returns],
        "down_return": [float(r) for r in market.down_returns],
        "mean_return": market.means,
        "variance_return": market.variances,
    })
    rows = []
    for action, distribution in zip(model.actions, model.distributions):
        amounts = np.asarray(action.allocations, dtype=float)
        row = {
            "action_id": action.action_id, "action": action.name,
            "budget": action.budget, "style": action.style,
            "expected_profit": float(amounts @ market.means),
            "variance_profit": float(amounts**2 @ market.variances),
            "min_profit": float(distribution.payoffs.min()),
            "max_profit": float(distribution.payoffs.max()),
            "payoff_outcomes": distribution.probabilities.size,
        }
        row.update({f"amount_stock_{i}": float(a) for i, a in enumerate(action.allocations, 1)})
        rows.append(row)
    return stocks_df, pd.DataFrame(rows)


def value_frames(model: FiniteMarketMDP, result: ValueIterationResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    history_df = pd.DataFrame({
        "sweep": np.arange(result.sweeps + 1),
        "value_at_initial": result.values_at_initial,
        "max_value_change": np.r_[np.nan, result.deltas],
    })
    policy_df = pd.DataFrame({
        "wealth": model.config.wealth_grid,
        "value": result.values,
        "action_id": result.policy,
        "action": [model.actions[a].name for a in result.policy],
        "budget": [model.actions[a].budget for a in result.policy],
        "cash": [int(s) - model.actions[a].budget
                 for s, a in zip(model.config.wealth_grid, result.policy)],
    })
    return history_df, policy_df


def policy_frames(model: FiniteMarketMDP, result: PolicyIterationResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    history_df = pd.DataFrame({
        "policy_round": np.arange(result.evaluations),
        "value_at_initial": result.values_at_initial,
        "evaluation_residual": result.evaluation_residuals,
    })
    policy_df = pd.DataFrame({"wealth": model.config.wealth_grid, "value": result.values})
    for label, policy in (("initial", result.policy_history[0]),
                          ("first_improved", result.first_improved_policy),
                          ("final", result.policy)):
        policy_df[f"{label}_action_id"] = policy
        policy_df[f"{label}_action"] = [model.actions[a].name for a in policy]
    policy_df["final_budget"] = [model.actions[a].budget for a in result.policy]
    policy_df["final_cash"] = [int(s) - model.actions[a].budget
                               for s, a in zip(model.config.wealth_grid, result.policy)]
    return history_df, policy_df


def iteration_figure(model: FiniteMarketMDP, history_df: pd.DataFrame, method: str):
    # Import lazily so --help does not load pyplot or create figures.
    import matplotlib.pyplot as plt

    is_value = method == "value_iteration"
    x_column = "sweep" if is_value else "policy_round"
    figure, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(history_df[x_column], history_df["value_at_initial"], marker="o", markersize=3)
    ax.set_xlabel("Sweep k" if is_value else "Policy round j")
    ax.set_ylabel(f"Value at initial wealth {model.config.initial_wealth}")
    ax.set_title("Value iteration" if is_value else "Policy iteration")
    ax.grid(alpha=0.25)
    figure.tight_layout()
    return figure


def compare_results(model: FiniteMarketMDP, vi: ValueIterationResult,
                    pi: PolicyIterationResult) -> pd.DataFrame:
    states = np.arange(model.n_states)
    q = model.action_values(pi.values)
    best = q.max(axis=1)
    tie_tolerance = max(1e-10, model.config.tie_tolerance)
    comparison = pd.DataFrame({
        "wealth": model.config.wealth_grid,
        "value_iteration_value": vi.values,
        "policy_iteration_value": pi.values,
        "absolute_value_gap": np.abs(vi.values - pi.values),
        "value_iteration_action": [model.actions[a].name for a in vi.policy],
        "policy_iteration_action": [model.actions[a].name for a in pi.policy],
        "choices_differ": vi.policy != pi.policy,
        "both_choices_optimal_within_tolerance":
            (best - q[states, vi.policy] <= tie_tolerance)
            & (best - q[states, pi.policy] <= tie_tolerance),
    })
    # Bound the difference between the two solutions using their Bellman residuals.
    allowed_gap = (vi.bellman_residual + pi.bellman_residual) / (1 - model.config.gamma) + 1e-12
    comparison.attrs["allowed_value_gap"] = allowed_gap
    comparison.attrs["values_agree"] = bool(
        vi.converged and pi.converged and comparison["absolute_value_gap"].max() <= allowed_gap
    )
    return comparison

