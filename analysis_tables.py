"""Combine existing results into full-state comparisons without training or saving files."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from environment import FiniteMarketMDP
from experiments import RunOutput
from monte_carlo import policy_probabilities
from monte_carlo_experiments import MonteCarloRunOutput
from policy_iteration import PolicyIterationResult, validate_policy
from value_iteration import ValueIterationResult


def require_same_environment(reference: FiniteMarketMDP, other: FiniteMarketMDP) -> None:
    if (reference.config != other.config or reference.market != other.market
            or reference.actions != other.actions):
        raise ValueError("Cannot combine results from different market/grid/menu configurations.")


@dataclass(frozen=True)
class AllStateTables:
    actions_df: pd.DataFrame
    values_df: pd.DataFrame
    gaps_df: pd.DataFrame
    probabilities_df: pd.DataFrame
    summary_df: pd.DataFrame


def build_all_state_tables(value_iteration: RunOutput, policy_iteration: RunOutput,
                            monte_carlo: MonteCarloRunOutput) -> AllStateTables:
    """Show learned MC greedy actions and values of the actual policies retaining epsilon."""
    model = policy_iteration.model
    require_same_environment(model, value_iteration.model)
    require_same_environment(model, monte_carlo.model)
    if (not isinstance(value_iteration.result, ValueIterationResult)
            or not isinstance(policy_iteration.result, PolicyIterationResult)):
        raise ValueError("Supply VI, PI and MC outputs in that order.")
    if not value_iteration.result.converged or not policy_iteration.result.converged:
        raise ValueError("Converged VI and PI results are required for the comparison.")
    benchmark = policy_iteration.result.values
    if not np.allclose(monte_carlo.benchmark.values, benchmark, rtol=0, atol=1e-10):
        raise ValueError("MC and PI benchmark values do not agree.")
    methods = [
        ("VI", value_iteration.result.policy, value_iteration.result.values, 0.0),
        ("PI", policy_iteration.result.policy, benchmark, 0.0),
    ]
    for result in monte_carlo.results:
        label = "MC_ES" if result.mode == "exploring_starts" else f"MC_eps{result.epsilon:g}"
        methods.append((label, result.greedy_policy, result.checkpoints[-1].values, result.epsilon))
    if len({method[0] for method in methods}) != len(methods):
        raise ValueError("Method labels must be unique.")

    grid = model.config.wealth_grid
    actions_df = pd.DataFrame({"wealth": grid})
    values_df = pd.DataFrame({"wealth": grid})
    gaps_df = pd.DataFrame({"wealth": grid})
    probabilities, summaries = [], []
    for label, policy, values, epsilon in methods:
        policy = validate_policy(model, policy)
        values = np.asarray(values, dtype=float)
        if values.shape != (model.n_states,) or not np.isfinite(values).all():
            raise ValueError("Every method must provide finite values for all wealth states.")
        gaps = benchmark - values
        actions_df[label] = [model.actions[a].name for a in policy]
        values_df[label] = values
        gaps_df[label] = gaps
        probs = policy_probabilities(model, policy, epsilon)
        for state, wealth in enumerate(grid):
            for action in np.flatnonzero(model.feasible[state]):
                probabilities.append({
                    "method": label, "wealth": int(wealth), "epsilon": epsilon,
                    "action_id": action, "action": model.actions[action].name,
                    "is_greedy": action == policy[state],
                    "probability": probs[state, action],
                })
        summaries.append({
            "method": label, "epsilon": epsilon,
            "value_at_initial": values[model.config.initial_index],
            "gap_at_initial": gaps[model.config.initial_index],
            "maximum_gap_all_states": float(gaps.max()),
            "mean_gap_all_states": float(gaps.mean()),
            "greedy_choices_differ_from_PI": int(np.count_nonzero(policy != policy_iteration.result.policy)),
        })
    return AllStateTables(actions_df, values_df, gaps_df, pd.DataFrame(probabilities), pd.DataFrame(summaries))


def report_policy_table(policy_iteration: RunOutput, wealths: tuple[int, ...]) -> pd.DataFrame:
    columns = ["wealth", "initial_action", "first_improved_action", "final_action"]
    frame = policy_iteration.policy_df
    missing = sorted(set(wealths) - set(frame["wealth"]))
    if missing:
        raise ValueError(f"Wealth levels are not on the grid: {missing}")
    return frame.loc[frame["wealth"].isin(wealths), columns].copy().reset_index(drop=True)

