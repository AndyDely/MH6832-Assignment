"""First-visit MC control with exploring starts and fixed-epsilon on-policy control."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from environment import FiniteMarketMDP
from policy_iteration import validate_policy
from simulation import BinomialSimulator, Episode, generate_episode


@dataclass(frozen=True)
class MonteCarloConfig:
    training_episodes: int = 10_000
    checkpoints: tuple[int, ...] = (100, 1_000, 5_000, 10_000)
    epsilons: tuple[float, float] = (0.1, 0.3)
    training_seeds: tuple[int, int, int] = (42, 43, 44)
    test_episodes: int = 2_000
    test_seeds: tuple[int, int] = (45, 46)

    def __post_init__(self) -> None:
        if not isinstance(self.training_episodes, int) or self.training_episodes < 1:
            raise ValueError("training_episodes must be a positive integer.")
        if not isinstance(self.test_episodes, int) or self.test_episodes < 1:
            raise ValueError("test_episodes must be a positive integer.")
        if (not self.checkpoints or any(not isinstance(x, int) or x < 1 for x in self.checkpoints)
                or tuple(sorted(set(self.checkpoints))) != self.checkpoints
                or self.checkpoints[-1] != self.training_episodes):
            raise ValueError("Checkpoints must strictly increase and end at training_episodes.")
        if len(self.epsilons) != 2 or len(set(self.epsilons)) != 2 or any(not 0 < e < 1 for e in self.epsilons):
            raise ValueError("Choose two distinct fixed epsilons in (0, 1).")
        seeds = self.training_seeds + self.test_seeds
        if (len(self.training_seeds) != 3 or len(self.test_seeds) != 2
                or any(not isinstance(s, int) or s < 0 for s in seeds) or len(set(seeds)) != 5):
            raise ValueError("Use three training seeds and two separate test seeds.")


@dataclass(frozen=True)
class MCCheckpoint:
    episode: int
    values: np.ndarray
    greedy_policy: np.ndarray
    optimality_gap: float
    mean_training_weeks: float


@dataclass(frozen=True)
class MonteCarloResult:
    name: str
    mode: str
    epsilon: float
    seed: int
    q_values: np.ndarray
    visit_counts: np.ndarray
    greedy_policy: np.ndarray
    checkpoints: tuple[MCCheckpoint, ...]
    episode_lengths: np.ndarray
    exit_states: np.ndarray


def policy_probabilities(model: FiniteMarketMDP, greedy_policy: np.ndarray,
                         epsilon: float = 0.0) -> np.ndarray:
    if not 0 <= epsilon < 1:
        raise ValueError("epsilon must be in [0, 1).")
    policy = validate_policy(model, greedy_policy)
    probabilities = epsilon * model.feasible / model.feasible.sum(axis=1, keepdims=True)
    probabilities[np.arange(model.n_states), policy] += 1 - epsilon
    return probabilities


def evaluate_randomized_policy(model: FiniteMarketMDP, probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != model.feasible.shape or not np.isfinite(probabilities).all():
        raise ValueError("Policy probabilities must match the finite state/action space.")
    if (np.any(probabilities < 0) or np.any(probabilities[~model.feasible] != 0)
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Policy rows must be probability distributions over feasible actions.")
    p_pi = np.einsum("sa,san->sn", probabilities, model.transitions[:, :, :model.n_states])
    r_pi = np.sum(probabilities * model.rewards, axis=1)
    return np.linalg.solve(np.eye(model.n_states) - model.config.gamma * p_pi, r_pi)


def update_first_visit(q_values: np.ndarray, visit_counts: np.ndarray,
                       episode: Episode, gamma: float) -> None:
    """Compute returns backward, then update first occurrences in forward order."""
    returns = np.empty(episode.weeks)
    total = 0.0
    for t in range(episode.weeks - 1, -1, -1):
        total = float(episode.rewards[t]) + gamma * total
        returns[t] = total
    seen = set()
    for t, (state, action) in enumerate(zip(episode.states, episode.actions)):
        pair = (int(state), int(action))
        if pair in seen:
            continue
        seen.add(pair)
        visit_counts[pair] += 1
        q_values[pair] += (returns[t] - q_values[pair]) / visit_counts[pair]


def train_first_visit_mc(model: FiniteMarketMDP, simulator: BinomialSimulator, *,
                         name: str, mode: str, epsilon: float, seed: int,
                         training_episodes: int, checkpoints: tuple[int, ...],
                         optimal_values: np.ndarray,
                         on_checkpoint: Callable[[str, MCCheckpoint], None] | None = None) -> MonteCarloResult:
    if mode not in ("exploring_starts", "epsilon_greedy"):
        raise ValueError("Unknown MC control mode.")
    if (mode == "exploring_starts" and epsilon != 0) or (mode == "epsilon_greedy" and not 0 < epsilon < 1):
        raise ValueError("ES uses epsilon=0; on-policy control uses epsilon in (0, 1).")
    if (not isinstance(training_episodes, int) or training_episodes < 1 or not checkpoints
            or tuple(sorted(set(checkpoints))) != checkpoints or checkpoints[0] < 1
            or checkpoints[-1] != training_episodes):
        raise ValueError("Invalid training budget or checkpoints.")
    optimal_values = np.asarray(optimal_values, dtype=float)
    if optimal_values.shape != (model.n_states,) or not np.isfinite(optimal_values).all():
        raise ValueError("Supply the policy-iteration benchmark for all states.")

    rng = np.random.default_rng(seed)
    q_values = np.zeros_like(model.rewards)
    visit_counts = np.zeros(model.feasible.shape, dtype=np.int64)
    greedy_policy = model.initial_policy()
    initial_action = int(greedy_policy[0])
    priority = [initial_action] + [a for a in range(len(model.actions)) if a != initial_action]
    ordered_actions = tuple(np.asarray([a for a in priority if row[a]], dtype=np.int64)
                            for row in model.feasible)
    lengths = np.empty(training_episodes, dtype=np.int64)
    exits = np.empty(training_episodes, dtype=np.int64)
    records = []
    checkpoint_set = set(checkpoints)

    for n in range(1, training_episodes + 1):
        episode = generate_episode(simulator, greedy_policy, rng, epsilon=epsilon,
                                   exploring_starts=mode == "exploring_starts")
        lengths[n - 1], exits[n - 1] = episode.weeks, episode.exit_state
        update_first_visit(q_values, visit_counts, episode, model.config.gamma)
        # Freeze the policy during the episode, then improve visited states.
        for state in np.unique(episode.states):
            actions = ordered_actions[state]
            scores = q_values[state, actions]
            ties = np.flatnonzero(scores >= scores.max() - model.config.tie_tolerance)
            greedy_policy[state] = actions[ties[0]]
        if n in checkpoint_set:
            probabilities = policy_probabilities(model, greedy_policy, epsilon)
            values = evaluate_randomized_policy(model, probabilities)
            gap = float(optimal_values[model.config.initial_index] - values[model.config.initial_index])
            record = MCCheckpoint(n, values.copy(), greedy_policy.copy(), gap, float(lengths[:n].mean()))
            records.append(record)
            if on_checkpoint is not None:
                on_checkpoint(name, record)
    return MonteCarloResult(name, mode, epsilon, seed, q_values, visit_counts,
                            greedy_policy.copy(), tuple(records), lengths, exits)

