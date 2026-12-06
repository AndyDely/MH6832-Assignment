"""Sample individual stock returns to generate complete episodes ending at a genuine exit."""

from dataclasses import dataclass
from math import lcm

import numpy as np

from environment import FiniteMarketMDP
from policy_iteration import validate_policy


@dataclass(frozen=True)
class StepResult:
    next_state: int
    reward: float
    wealth: float  # Unprojected Y, used for the reward and terminal wealth.
    terminated: bool


@dataclass(frozen=True)
class Episode:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    exit_state: int
    terminal_wealth: float

    @property
    def weeks(self) -> int:
        return len(self.rewards)


class BinomialSimulator:
    """Cache exact payoff units and independently sample each stock at every step."""

    def __init__(self, model: FiniteMarketMDP):
        self.config = model.config
        self.n_states = model.n_states
        self.low_index = model.low_index
        self.high_index = model.high_index
        self.grid = model.config.wealth_grid
        self.feasible = model.feasible
        self.feasible_actions = tuple(np.flatnonzero(row) for row in model.feasible)
        self.up_probabilities = np.asarray(model.market.up_probabilities)
        denominators, all_down, increments = [], [], []
        for action in model.actions:
            down = tuple(a * r for a, r in zip(action.allocations, model.market.down_returns))
            up = tuple(a * r for a, r in zip(action.allocations, model.market.up_returns))
            denominator = lcm(*(x.denominator for x in down + up))
            denominators.append(denominator)
            all_down.append(sum(int(x * denominator) for x in down))
            increments.append([int((u - d) * denominator) for u, d in zip(up, down)])
        self.denominators = np.asarray(denominators, dtype=np.int64)
        self.all_down_units = np.asarray(all_down, dtype=np.int64)
        self.up_increments = np.asarray(increments, dtype=np.int64)

    def sample_step(self, state: int, action: int, rng: np.random.Generator) -> StepResult:
        if not 0 <= state < self.n_states or not 0 <= action < self.feasible.shape[1]:
            raise ValueError("Invalid nonterminal state or action ID.")
        if not self.feasible[state, action]:
            raise ValueError("Cannot execute an unaffordable action.")
        up_flags = rng.random(self.config.n_stocks) < self.up_probabilities
        denominator = int(self.denominators[action])
        y_units = (int(self.grid[state]) * denominator + int(self.all_down_units[action])
                   + int(up_flags @ self.up_increments[action]))
        if y_units < self.config.lower * denominator:
            destination = self.low_index
        elif y_units >= self.config.upper * denominator:
            destination = self.high_index
        else:
            destination = (y_units - self.config.lower * denominator) // (self.config.grid_step * denominator)
        y = y_units / denominator
        reward = float(-np.expm1(-self.config.alpha * y))
        return StepResult(destination, reward, y, destination >= self.n_states)


def generate_episode(simulator: BinomialSimulator, greedy_policy: np.ndarray,
                     rng: np.random.Generator, *, epsilon: float = 0.0,
                     exploring_starts: bool = False) -> Episode:
    """Use a frozen policy throughout an episode; the trainer improves it after the episode."""
    if not 0 <= epsilon < 1:
        raise ValueError("epsilon must be in [0, 1).")
    if exploring_starts and epsilon != 0:
        raise ValueError("Exploring starts must follow a deterministic policy after its first action.")
    policy = np.asarray(greedy_policy)
    if (policy.shape != (simulator.n_states,) or not np.issubdtype(policy.dtype, np.integer)
            or np.any(policy < 0) or np.any(policy >= simulator.feasible.shape[1])):
        raise ValueError("Invalid deterministic greedy policy.")
    if not simulator.feasible[np.arange(simulator.n_states), policy].all():
        raise ValueError("The policy contains an unaffordable action.")

    if exploring_starts:
        state = int(rng.integers(simulator.n_states))
        first_action = int(rng.choice(simulator.feasible_actions[state]))
    else:
        state, first_action = simulator.config.initial_index, None
    states, actions, rewards = [], [], []
    # Run until exit and include the final trade's reward.
    while True:
        if first_action is not None:
            action, first_action = first_action, None
        elif epsilon > 0 and rng.random() < epsilon:
            action = int(rng.choice(simulator.feasible_actions[state]))
        else:
            action = int(policy[state])
        step = simulator.sample_step(state, action, rng)
        states.append(state)
        actions.append(action)
        rewards.append(step.reward)
        if step.terminated:
            return Episode(np.asarray(states, dtype=np.int64), np.asarray(actions, dtype=np.int64),
                           np.asarray(rewards), step.next_state, step.wealth)
        state = step.next_state


@dataclass(frozen=True)
class ExitTestResult:
    seed: int
    epsilon: float
    episode_lengths: np.ndarray
    exit_states: np.ndarray
    terminal_wealth: np.ndarray


def test_exit_outcomes(model: FiniteMarketMDP, simulator: BinomialSimulator,
                       greedy_policy: np.ndarray, *, epsilon: float,
                       n_episodes: int, seed: int) -> ExitTestResult:
    """Test a frozen policy from S_0 with a fresh RNG, leaving Q and the policy unchanged."""
    if not isinstance(n_episodes, int) or n_episodes < 1:
        raise ValueError("n_episodes must be a positive integer.")
    policy = validate_policy(model, greedy_policy)
    rng = np.random.default_rng(seed)
    lengths = np.empty(n_episodes, dtype=np.int64)
    exits = np.empty(n_episodes, dtype=np.int64)
    wealth = np.empty(n_episodes)
    for i in range(n_episodes):
        episode = generate_episode(simulator, policy, rng, epsilon=epsilon)
        lengths[i], exits[i], wealth[i] = episode.weeks, episode.exit_state, episode.terminal_wealth
    return ExitTestResult(seed, epsilon, lengths, exits, wealth)

