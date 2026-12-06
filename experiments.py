"""Shared model, solver and in-memory result workflows for the two DP entry points."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from config import ExperimentConfig
from environment import FiniteMarketMDP, build_model
from policy_iteration import PolicyIterationResult, solve_policy_iteration
from reporting import compare_results, iteration_figure, market_frames, policy_frames, value_frames
from value_iteration import ValueIterationResult, solve_value_iteration


@dataclass
class RunOutput:
    model: FiniteMarketMDP
    result: ValueIterationResult | PolicyIterationResult
    stocks_df: pd.DataFrame
    actions_df: pd.DataFrame
    history_df: pd.DataFrame
    policy_df: pd.DataFrame
    figure: Any = None
    comparison_df: pd.DataFrame | None = None


def _get_model(config: ExperimentConfig | None, model: FiniteMarketMDP | None) -> FiniteMarketMDP:
    if model is not None:
        if config is not None and config != model.config:
            raise ValueError("Supplied config and model disagree.")
        return model
    return build_model(config)


def run_value_iteration(config: ExperimentConfig | None = None, *,
                        model: FiniteMarketMDP | None = None,
                        make_plot: bool = True, max_sweeps: int = 10_000) -> RunOutput:
    model = _get_model(config, model)
    result = solve_value_iteration(model, max_sweeps=max_sweeps)
    stocks_df, actions_df = market_frames(model)
    history_df, policy_df = value_frames(model, result)
    figure = iteration_figure(model, history_df, "value_iteration") if make_plot else None
    return RunOutput(model, result, stocks_df, actions_df, history_df, policy_df, figure)


def run_policy_iteration(config: ExperimentConfig | None = None, *,
                         model: FiniteMarketMDP | None = None,
                         make_plot: bool = True, max_rounds: int = 1_000,
                         compare_vi: bool = False) -> RunOutput:
    model = _get_model(config, model)
    result = solve_policy_iteration(model, max_rounds=max_rounds)
    stocks_df, actions_df = market_frames(model)
    history_df, policy_df = policy_frames(model, result)
    figure = iteration_figure(model, history_df, "policy_iteration") if make_plot else None
    comparison_df = None
    if compare_vi:
        vi = solve_value_iteration(model)
        comparison_df = compare_results(model, vi, result)
    return RunOutput(model, result, stocks_df, actions_df, history_df, policy_df, figure, comparison_df)


def print_summary(run: RunOutput) -> None:
    result, model = run.result, run.model
    action = model.actions[result.policy[model.config.initial_index]]
    print(f"Converged: {result.converged}")
    print(f"Value at S_0={model.config.initial_wealth}: {result.values[model.config.initial_index]:.10f}")
    print(f"Selected action: {action.name}; cash={model.config.initial_wealth - action.budget}")
    print(f"Bellman optimality residual: {result.bellman_residual:.3e}")
    if isinstance(result, ValueIterationResult):
        print(f"Sweeps: {result.sweeps}; stopping tolerance: {model.config.value_tolerance:.3e}")
    else:
        print(f"Policy evaluations: {result.evaluations}; rounds start at j=0")
    if run.comparison_df is not None:
        print(f"VI/PI maximum value gap: {run.comparison_df['absolute_value_gap'].max():.3e}")
        print(f"VI/PI values agree: {run.comparison_df.attrs['values_agree']}")
    print("DataFrames and figure are in the returned RunOutput; no files were saved.")

