"""Run three MC experiments, exact checkpoint evaluations and independent exit tests."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from config import ExperimentConfig
from environment import FiniteMarketMDP, build_model
from monte_carlo import MCCheckpoint, MonteCarloConfig, MonteCarloResult, train_first_visit_mc
from monte_carlo_reporting import exit_test_frames, optimality_gap_figure, training_frames
from policy_iteration import PolicyIterationResult, solve_policy_iteration
from reporting import market_frames
from simulation import BinomialSimulator, ExitTestResult, test_exit_outcomes


@dataclass
class MonteCarloRunOutput:
    model: FiniteMarketMDP
    mc_config: MonteCarloConfig
    benchmark: PolicyIterationResult
    results: tuple[MonteCarloResult, ...]
    exit_tests: tuple[tuple[str, ExitTestResult], ...]
    stocks_df: pd.DataFrame
    actions_df: pd.DataFrame
    checkpoints_df: pd.DataFrame
    policy_df: pd.DataFrame
    action_values_df: pd.DataFrame
    training_episodes_df: pd.DataFrame
    exit_summary_df: pd.DataFrame
    exit_episodes_df: pd.DataFrame
    figure: Any = None


def run_monte_carlo(config: ExperimentConfig | None = None, *,
                    mc_config: MonteCarloConfig | None = None,
                    model: FiniteMarketMDP | None = None,
                    make_plot: bool = True, progress: bool = False) -> MonteCarloRunOutput:
    mc_config = mc_config or MonteCarloConfig()
    if model is None:
        model = build_model(config)
    elif config is not None and config != model.config:
        raise ValueError("Supplied config and model disagree.")
    benchmark = solve_policy_iteration(model)
    if not benchmark.converged:
        raise RuntimeError("Policy iteration must converge before computing MC optimality gaps.")
    simulator = BinomialSimulator(model)

    def show_checkpoint(name: str, checkpoint: MCCheckpoint) -> None:
        if progress:
            initial = model.config.initial_index
            action = model.actions[checkpoint.greedy_policy[initial]].name
            print(f"[{name}] episodes={checkpoint.episode}; value={checkpoint.values[initial]:.8f}; "
                  f"gap={checkpoint.optimality_gap:.6g}; greedy={action}", flush=True)

    specifications = [("exploring_starts", "exploring_starts", 0.0, mc_config.training_seeds[0])]
    specifications.extend((f"epsilon_{epsilon:g}", "epsilon_greedy", epsilon, seed)
                          for epsilon, seed in zip(mc_config.epsilons, mc_config.training_seeds[1:]))
    results = []
    for name, mode, epsilon, seed in specifications:
        if progress:
            print(f"Starting {name}: {mc_config.training_episodes} episodes, seed={seed}", flush=True)
        results.append(train_first_visit_mc(
            model, simulator, name=name, mode=mode, epsilon=epsilon, seed=seed,
            training_episodes=mc_config.training_episodes, checkpoints=mc_config.checkpoints,
            optimal_values=benchmark.values, on_checkpoint=show_checkpoint,
        ))

    # Table 2 compares final ES and the first epsilon-greedy run (baseline epsilon=0.1).
    tests = []
    for result, seed in zip(results[:2], mc_config.test_seeds):
        if progress:
            print(f"Testing {result.name}: {mc_config.test_episodes} fresh episodes, seed={seed}", flush=True)
        test = test_exit_outcomes(model, simulator, result.greedy_policy, epsilon=result.epsilon,
                                  n_episodes=mc_config.test_episodes, seed=seed)
        tests.append((result.name, test))
    results, tests = tuple(results), tuple(tests)
    stocks_df, actions_df = market_frames(model)
    checkpoints_df, policy_df, action_values_df, training_df = training_frames(model, results, benchmark.values)
    exit_summary_df, exit_episodes_df = exit_test_frames(model, tests)
    figure = optimality_gap_figure(checkpoints_df) if make_plot else None
    return MonteCarloRunOutput(model, mc_config, benchmark, results, tests, stocks_df, actions_df,
                               checkpoints_df, policy_df, action_values_df, training_df,
                               exit_summary_df, exit_episodes_df, figure)


def print_mc_summary(run: MonteCarloRunOutput) -> None:
    initial = run.model.config.initial_index
    print(f"Policy-iteration benchmark at S_0={run.model.config.initial_wealth}: "
          f"{run.benchmark.values[initial]:.10f}")
    final = run.checkpoints_df.groupby("run", sort=False).tail(1)
    print("\nFinal learned policies (epsilon-greedy evaluation retains exploration):")
    print(final[["run", "episode", "policy_value", "optimality_gap", "greedy_action"]].to_string(index=False))
    print("\nFirst/last checkpoint actions for the Figure 3 caption:")
    for name, rows in run.checkpoints_df.groupby("run", sort=False):
        first, last = rows.iloc[0], rows.iloc[-1]
        print(f"{name}: n={int(first['episode'])} {first['greedy_action']}; "
              f"n={int(last['episode'])} {last['greedy_action']}")
    print("\nFresh-episode exit outcomes (Table 2):")
    print(run.exit_summary_df.to_string(index=False))
    print("\nResults are in the returned MonteCarloRunOutput; no files were saved.")

