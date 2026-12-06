"""Small debugging checks without solving the full 20-stock baseline or saving results."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import math

import numpy as np

from config import ExperimentConfig
from environment import build_model
from market import StockMarket, build_market, build_menu
from policy_iteration import evaluate_policy, solve_policy_iteration
from value_iteration import solve_value_iteration


def check_baseline_definitions() -> None:
    """Check the 20-stock definitions and 12 allocations without building the baseline kernel."""
    config = ExperimentConfig()
    market, actions = build_market(config), build_menu(config)
    assert config.n_stocks == 20 and len(actions) == 12
    assert len(set(market.up_probabilities)) == 20
    assert market.up_returns[0] == Fraction(4, 100)
    assert market.up_returns[-1] == Fraction(135, 1000)
    assert market.up_probabilities[0] == 0.505 and market.up_probabilities[-1] == 0.6
    assert config.wealth_grid.size == 60
    for action in actions:
        assert len(action.allocations) == 20
        assert min(action.allocations) >= 0 and sum(action.allocations) == action.budget
    assert [sum(a.budget <= s for a in actions) for s in (20, 35, 50, 79)] == [6, 9, 12, 12]
    initial = next(a for a in actions if a.budget == 10 and a.style == "equal_weight")
    assert initial.allocations == (Fraction(1, 2),) * 20

    # Verify the mean-variance trade-off for three B=20 portfolios feasible at S_0.
    stats = []
    for action in (a for a in actions if a.budget == 20):
        amounts = np.asarray(action.allocations, dtype=float)
        stats.append((float(amounts @ market.means), float(amounts**2 @ market.variances)))
    assert stats[0][0] < stats[1][0] < stats[2][0]
    assert stats[0][1] < stats[1][1] < stats[2][1]
    print("Baseline B=20 (expected profit, variance), low/equal/high:", stats)

    # Establish a positive-probability upper-exit path without random simulation.
    action = next(a for a in actions if a.budget == 50 and a.style == "high_volatility")
    all_up_profit = sum(a * r for a, r in zip(action.allocations, market.up_returns))
    s, weeks = config.initial_wealth, 0
    while s < config.upper:
        assert action.budget <= s
        y = Fraction(s) + all_up_profit
        weeks += 1
        if y >= config.upper:
            break
        next_s = config.lower + ((y - config.lower) // config.grid_step) * config.grid_step
        assert next_s > s
        s = next_s
        assert weeks <= 60
    assert all(p > 0 for p in market.up_probabilities)
    print(f"Baseline upper exit reachable along an all-up path in {weeks} weeks.")


def tiny_model():
    config = ExperimentConfig(
        n_stocks=3, lower=2, initial_wealth=3, upper=4,
        budgets=(1, 2, 3), alpha=0.2, value_tolerance=1e-11,
    )
    magnitudes = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
    market = StockMarket((0.4, 0.55, 0.7), magnitudes, tuple(-x for x in magnitudes))
    return build_model(config, market)


def check_kernel_against_eight_outcomes(model) -> None:
    """Enumerate all eight outcomes to check the kernel, boundaries and exit-trade rewards."""
    for action, distribution in zip(model.actions, model.distributions):
        amounts = np.asarray(action.allocations, dtype=float)
        mean = distribution.probabilities @ distribution.payoffs
        variance = distribution.probabilities @ (distribution.payoffs - mean)**2
        np.testing.assert_allclose(mean, amounts @ model.market.means, rtol=0, atol=1e-13)
        np.testing.assert_allclose(variance, amounts**2 @ model.market.variances, rtol=0, atol=1e-13)
        for row, s in enumerate(model.config.wealth_grid):
            if not model.feasible[row, action.action_id]:
                assert not model.transitions[row, action.action_id].any()
                continue
            expected_p = np.zeros(model.n_states + 2)
            expected_r = 0.0
            for up_flags in product((False, True), repeat=3):
                probability = math.prod(p if flag else 1 - p
                                        for flag, p in zip(up_flags, model.market.up_probabilities))
                returns = tuple(up if flag else down for flag, up, down in
                                zip(up_flags, model.market.up_returns, model.market.down_returns))
                y = Fraction(int(s)) + sum(a * r for a, r in zip(action.allocations, returns))
                if y < model.config.lower:
                    destination = model.low_index
                elif y >= model.config.upper:
                    destination = model.high_index
                else:
                    destination = int((y - model.config.lower) // model.config.grid_step)
                expected_p[destination] += probability
                expected_r += probability * (-math.expm1(-model.config.alpha * float(y)))
            np.testing.assert_allclose(model.transitions[row, action.action_id], expected_p, rtol=0, atol=1e-13)
            np.testing.assert_allclose(model.rewards[row, action.action_id], expected_r, rtol=0, atol=1e-13)
    # All-up B=2 equal weight gives 3+1=4, exactly High; zero profit stays on the grid.
    assert any(np.any(d.units == 0) for d in model.distributions)
    assert model.transitions[1, 4, model.high_index] > 0
    assert model.transitions[0, 4, model.low_index] > 0
    assert model.rewards[0, 4] > 0
    print("Tiny transition kernel and pre-projection rewards match all 8 outcomes.")


def check_solvers(model) -> None:
    vi = solve_value_iteration(model)
    pi = solve_policy_iteration(model)
    assert vi.converged and pi.converged
    np.testing.assert_allclose(vi.values, pi.values, rtol=0, atol=1e-9)
    assert vi.deltas[-1] <= model.config.value_tolerance
    assert pi.bellman_residual <= 1e-11
    assert np.all(np.diff(vi.values_at_initial) >= -1e-12)
    assert np.all(np.diff(pi.values_at_initial) >= -1e-12)

    # Enumerate all 6*9=54 policies of the two-state fixture as an optimal-value benchmark.
    candidates = [np.flatnonzero(row) for row in model.feasible]
    all_values = [evaluate_policy(model, np.asarray(policy, dtype=np.int64))
                  for policy in product(*candidates)]
    exact_best = np.max(all_values, axis=0)
    np.testing.assert_allclose(pi.values, exact_best, rtol=0, atol=1e-11)

    # Zero rewards make all actions tied; PI must retain the current actions.
    zero_model = replace(model, rewards=np.zeros_like(model.rewards))
    initial = np.asarray([x[-1] for x in candidates])
    tied = solve_policy_iteration(zero_model, initial_policy=initial)
    np.testing.assert_array_equal(tied.policy, initial)
    assert tied.converged and tied.evaluations == 1

    assert not solve_value_iteration(model, max_sweeps=1).converged
    limited = solve_policy_iteration(model, max_rounds=1)
    np.testing.assert_allclose(limited.values, evaluate_policy(model, limited.policy), rtol=0, atol=1e-13)
    print(f"Tiny VI/PI agree with all {len(all_values)} deterministic policies; ties/limits checked.")


def check_in_memory_outputs(model) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments import run_policy_iteration, run_value_iteration

    vi = run_value_iteration(model=model)
    pi = run_policy_iteration(model=model, compare_vi=True)
    assert vi.history_df.iloc[0]["sweep"] == 0
    assert vi.history_df.iloc[0]["value_at_initial"] == 0
    assert pi.history_df.iloc[0]["policy_round"] == 0
    assert pi.comparison_df.attrs["values_agree"]
    assert len(pi.policy_df) == 2 and len(pi.actions_df) == 9
    assert vi.figure.axes[0].get_xlabel() == "Sweep k"
    assert pi.figure.axes[0].get_xlabel() == "Policy round j"
    # Render to an in-memory canvas without exporting figures or DataFrames.
    vi.figure.canvas.draw()
    pi.figure.canvas.draw()
    plt.close(vi.figure)
    plt.close(pi.figure)
    print("Both workflow functions create DataFrames and figures in memory only.")


def main() -> None:
    check_baseline_definitions()
    model = tiny_model()
    check_kernel_against_eight_outcomes(model)
    check_solvers(model)
    check_in_memory_outputs(model)
    print("PASS: only the 3-stock, 2-state debugging model was solved; baseline was not run.")


if __name__ == "__main__":
    main()

