"""In-memory MC outputs for Figure 3, Table 2 and detailed policy diagnostics."""

import numpy as np
import pandas as pd

from environment import FiniteMarketMDP
from monte_carlo import MonteCarloResult, policy_probabilities
from simulation import ExitTestResult


def training_frames(model: FiniteMarketMDP, results: tuple[MonteCarloResult, ...],
                     optimal_values: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    checkpoints, policies, action_values, episodes = [], [], [], []
    initial = model.config.initial_index
    for result in results:
        for checkpoint in result.checkpoints:
            action = model.actions[checkpoint.greedy_policy[initial]]
            checkpoints.append({
                "run": result.name, "epsilon": result.epsilon, "seed": result.seed,
                "episode": checkpoint.episode,
                "benchmark_value": float(optimal_values[initial]),
                "policy_value": float(checkpoint.values[initial]),
                "optimality_gap": checkpoint.optimality_gap,
                "greedy_action_id": action.action_id, "greedy_action": action.name,
                "greedy_budget": action.budget,
                "greedy_cash": model.config.initial_wealth - action.budget,
                "mean_training_weeks": checkpoint.mean_training_weeks,
            })
        probabilities = policy_probabilities(model, result.greedy_policy, result.epsilon)
        for state, wealth in enumerate(model.config.wealth_grid):
            action = model.actions[result.greedy_policy[state]]
            policies.append({
                "run": result.name, "wealth": wealth, "epsilon": result.epsilon,
                "greedy_action_id": action.action_id, "greedy_action": action.name,
                "greedy_budget": action.budget, "greedy_cash": int(wealth) - action.budget,
                "final_policy_value": float(result.checkpoints[-1].values[state]),
            })
            for aid in np.flatnonzero(model.feasible[state]):
                action_values.append({
                    "run": result.name, "wealth": wealth, "action_id": aid,
                    "action": model.actions[aid].name,
                    "q_estimate": result.q_values[state, aid],
                    "first_visit_count": result.visit_counts[state, aid],
                    "is_greedy": aid == result.greedy_policy[state],
                    "policy_probability": probabilities[state, aid],
                })
        episodes.append(pd.DataFrame({
            "run": result.name, "episode": np.arange(1, result.episode_lengths.size + 1),
            "weeks": result.episode_lengths,
            "exit": np.where(result.exit_states == model.low_index, "Low", "High"),
        }))
    return (pd.DataFrame(checkpoints), pd.DataFrame(policies), pd.DataFrame(action_values),
            pd.concat(episodes, ignore_index=True))


def exit_test_frames(model: FiniteMarketMDP,
                      tests: tuple[tuple[str, ExitTestResult], ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries, episodes = [], []
    for name, test in tests:
        lower = test.exit_states == model.low_index
        upper = test.exit_states == model.high_index
        if not (lower | upper).all():
            raise ValueError("Every test episode must exit at Low or High.")
        summaries.append({
            "policy": name, "epsilon": test.epsilon, "seed": test.seed,
            "test_episodes": test.episode_lengths.size,
            "lower_exit_fraction": float(lower.mean()),
            "upper_exit_fraction": float(upper.mean()),
            "mean_exit_weeks": float(test.episode_lengths.mean()),
        })
        episodes.append(pd.DataFrame({
            "policy": name, "test_episode": np.arange(1, test.episode_lengths.size + 1),
            "weeks": test.episode_lengths, "exit": np.where(lower, "Low", "High"),
            "terminal_wealth": test.terminal_wealth,
        }))
    return pd.DataFrame(summaries), pd.concat(episodes, ignore_index=True)


def optimality_gap_figure(checkpoints_df: pd.DataFrame):
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(7, 4))
    for name, rows in checkpoints_df.groupby("run", sort=False):
        epsilon = float(rows["epsilon"].iloc[0])
        label = "Exploring starts (greedy)" if epsilon == 0 else f"epsilon-greedy ({epsilon:g})"
        ax.plot(rows["episode"], rows["optimality_gap"], marker="o", label=label)
    ax.set_xlabel("Training episodes n")
    ax.set_ylabel("Optimality gap at initial wealth")
    ax.set_title("First-visit Monte Carlo control")
    ax.grid(alpha=0.25)
    ax.legend()
    figure.tight_layout()
    return figure

