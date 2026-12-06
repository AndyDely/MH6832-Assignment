"""Check MC using three stocks, two states and a few episodes without formal training."""

from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from itertools import product
import math
from unittest.mock import patch

import numpy as np

from monte_carlo import (MonteCarloConfig, evaluate_randomized_policy, policy_probabilities,
                         train_first_visit_mc, update_first_visit)
from policy_iteration import evaluate_policy, solve_policy_iteration
from simulation import BinomialSimulator, Episode, StepResult, generate_episode
from smoke_check import tiny_model


def check_sampled_steps(model, simulator) -> None:
    class FixedStockFlags:
        def __init__(self, flags):
            self.flags = np.asarray(flags)

        def random(self, size):
            assert size == 3
            return np.where(self.flags, 0.0, 1.0)

    # Check all eight stock outcomes against the exact finite model.
    for state, s in enumerate(model.config.wealth_grid):
        for action in model.actions:
            if not model.feasible[state, action.action_id]:
                continue
            probabilities = np.zeros(model.n_states + 2)
            expected_reward = 0.0
            for flags in product((False, True), repeat=3):
                step = simulator.sample_step(state, action.action_id, FixedStockFlags(flags))
                returns = [up if flag else down for flag, up, down in
                           zip(flags, model.market.up_returns, model.market.down_returns)]
                y = Fraction(int(s)) + sum(a * r for a, r in zip(action.allocations, returns))
                if y < model.config.lower:
                    destination = model.low_index
                elif y >= model.config.upper:
                    destination = model.high_index
                else:
                    destination = int((y - model.config.lower) // model.config.grid_step)
                assert step.next_state == destination
                assert step.terminated == (destination >= model.n_states)
                np.testing.assert_allclose(step.wealth, float(y), rtol=0, atol=1e-14)
                np.testing.assert_allclose(step.reward, -math.expm1(-model.config.alpha * float(y)),
                                           rtol=0, atol=1e-14)
                p = math.prod(prob if flag else 1 - prob
                              for flag, prob in zip(flags, model.market.up_probabilities))
                probabilities[destination] += p
                expected_reward += p * step.reward
            np.testing.assert_allclose(probabilities, model.transitions[state, action.action_id],
                                       rtol=0, atol=1e-13)
            np.testing.assert_allclose(expected_reward, model.rewards[state, action.action_id],
                                       rtol=0, atol=1e-13)
    try:
        simulator.sample_step(0, 8, np.random.default_rng(1))
    except ValueError:
        pass
    else:
        raise AssertionError("An unaffordable action was accepted.")
    print("Sampled stock outcomes match exact transitions/rewards, including boundaries.")


def check_first_visit_returns() -> None:
    q = np.zeros((2, 2))
    counts = np.zeros((2, 2), dtype=np.int64)
    episode = Episode(np.array([0, 1, 0]), np.array([0, 1, 0]), np.array([1., 2., 3.]), 2, 0.)
    update_first_visit(q, counts, episode, gamma=0.5)
    # The first (0,0) return is 1+0.5*2+0.25*3=2.75; its last occurrence returns 3.
    assert q[0, 0] == 2.75 and counts[0, 0] == 1
    assert q[1, 1] == 3.5 and counts[1, 1] == 1
    second = Episode(np.array([0]), np.array([0]), np.array([1.]), 2, 0.)
    update_first_visit(q, counts, second, gamma=0.5)
    assert q[0, 0] == 1.875 and counts[0, 0] == 2
    print("First visits, discounting, terminal reward and sample-mean counts checked.")


def check_start_and_exploration(model) -> None:
    class OneStepSimulator(BinomialSimulator):
        def sample_step(self, state, action, rng):
            assert self.feasible[state, action]
            return StepResult(self.low_index, 0.1, 1.0, True)

    class FixedStartRNG:
        def __init__(self, state, action):
            self.state, self.action = state, action

        def integers(self, n):
            assert n == model.n_states
            return self.state

        def choice(self, candidates):
            assert self.action in candidates
            return self.action

    simulator = OneStepSimulator(model)
    policy = model.initial_policy()
    # Check every feasible starting pair deterministically in the small fixture.
    for state, action in zip(*np.nonzero(model.feasible)):
        episode = generate_episode(simulator, policy, FixedStartRNG(state, action), exploring_starts=True)
        assert episode.states[0] == state and episode.actions[0] == action and episode.weeks == 1

    class ExploreRNG:
        def random(self):
            return 0.05

        def choice(self, candidates):
            return candidates[0]

    explored = generate_episode(simulator, policy, ExploreRNG(), epsilon=0.1)
    assert explored.states[0] == model.config.initial_index and explored.actions[0] == 0
    # An episode visiting only one state must leave the other state's policy unchanged.
    one_state = Episode(np.array([0]), np.array([0]), np.array([0.25]), model.low_index, 1.0)
    with patch("monte_carlo.generate_episode", return_value=one_state):
        result = train_first_visit_mc(model, simulator, name="check", mode="exploring_starts",
            epsilon=0.0, seed=42, training_episodes=1, checkpoints=(1,),
            optimal_values=solve_policy_iteration(model).values)
    assert result.greedy_policy[0] == 0
    assert result.greedy_policy[1] == policy[1] and not result.visit_counts[1].any()
    zero_reward = Episode(np.array([0]), np.array([0]), np.array([0.]), model.low_index, 1.0)
    with patch("monte_carlo.generate_episode", return_value=zero_reward):
        tied = train_first_visit_mc(model, simulator, name="tie", mode="exploring_starts",
            epsilon=0.0, seed=42, training_episodes=1, checkpoints=(1,),
            optimal_values=solve_policy_iteration(model).values)
    np.testing.assert_array_equal(tied.greedy_policy, policy)
    print("Exploring starts, first-action exploration, fixed ties and unvisited states checked.")


def check_randomized_evaluation(model) -> None:
    policy = solve_policy_iteration(model).policy
    probabilities = policy_probabilities(model, policy, epsilon=0.3)
    for state, row in enumerate(model.feasible):
        expected = np.zeros(row.size)
        expected[row] = 0.3 / row.sum()
        expected[policy[state]] += 0.7
        np.testing.assert_allclose(probabilities[state], expected, rtol=0, atol=1e-14)
    values = evaluate_randomized_policy(model, probabilities)
    q = model.action_values(values)
    weighted_q = (probabilities * np.where(model.feasible, q, 0)).sum(axis=1)
    np.testing.assert_allclose(values, weighted_q, rtol=0, atol=1e-12)
    greedy_values = evaluate_policy(model, policy)
    np.testing.assert_allclose(evaluate_randomized_policy(model, policy_probabilities(model, policy)),
                               greedy_values, rtol=0, atol=1e-12)
    assert np.max(np.abs(values - greedy_values)) > 1e-6
    print("Stochastic-policy evaluation retains epsilon and satisfies Bellman equations.")


def check_tiny_workflow_and_main(model) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from main_monte_carlo import main as mc_main
    from monte_carlo_experiments import run_monte_carlo

    config = MonteCarloConfig(training_episodes=6, checkpoints=(1, 3, 6), test_episodes=4)
    run = run_monte_carlo(model=model, mc_config=config)
    assert len(run.results) == 3 and len(run.checkpoints_df) == 9
    assert len(run.training_episodes_df) == 18 and len(run.exit_episodes_df) == 8
    assert len(run.policy_df) == 6
    for result in run.results:
        assert result.visit_counts.max() <= config.training_episodes
        assert not result.visit_counts[~model.feasible].any()
        assert np.all(result.episode_lengths >= 1)
        assert np.all((result.exit_states == model.low_index) | (result.exit_states == model.high_index))
        for checkpoint in result.checkpoints:
            evaluated = evaluate_randomized_policy(model, policy_probabilities(model, checkpoint.greedy_policy,
                                                                               result.epsilon))
            np.testing.assert_allclose(checkpoint.values, evaluated, rtol=0, atol=1e-12)
            assert checkpoint.optimality_gap >= -1e-11
    np.testing.assert_allclose(run.exit_summary_df["lower_exit_fraction"]
                               + run.exit_summary_df["upper_exit_fraction"], 1)
    assert list(run.exit_summary_df["epsilon"]) == [0.0, 0.1]
    assert set(run.exit_summary_df["seed"]).isdisjoint(config.training_seeds)

    # Replay six training episodes to check reproducibility of the local RNG.
    original = run.results[1]
    repeated = train_first_visit_mc(model, BinomialSimulator(model), name=original.name,
        mode=original.mode, epsilon=original.epsilon, seed=original.seed,
        training_episodes=6, checkpoints=(1, 3, 6), optimal_values=run.benchmark.values)
    np.testing.assert_array_equal(original.visit_counts, repeated.visit_counts)
    np.testing.assert_array_equal(original.q_values, repeated.q_values)
    assert len(run.figure.axes[0].lines) == 3
    run.figure.canvas.draw()
    plt.close(run.figure)

    # Exercise the actual main with an injected small model: three training and two test episodes.
    with redirect_stdout(StringIO()) as captured:
        main_run = mc_main(["--episodes", "3", "--checkpoints", "1", "2", "3",
                            "--test-episodes", "2", "--no-plot", "--quiet"], model=model)
    assert len(main_run.training_episodes_df) == 9 and len(main_run.exit_episodes_df) == 4
    assert "Fresh-episode exit outcomes" in captured.getvalue()
    print("Three-run tiny workflow, reproducible seeds, in-memory figure and actual main checked.")


def main() -> None:
    model = tiny_model()
    check_sampled_steps(model, BinomialSimulator(model))
    check_first_visit_returns()
    check_start_and_exploration(model)
    check_randomized_evaluation(model)
    check_tiny_workflow_and_main(model)
    print("PASS: only a 3-stock, 2-state model and at most 6 episodes per training run were used.")


if __name__ == "__main__":
    main()

