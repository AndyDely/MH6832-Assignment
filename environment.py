"""Known-law finite MDP with decision rows for nonterminal states and zero terminal values."""

from dataclasses import dataclass

import numpy as np

from config import ExperimentConfig
from distributions import PayoffDistribution, payoff_distribution
from market import PortfolioAction, StockMarket, build_market, build_menu


@dataclass(frozen=True)
class FiniteMarketMDP:
    config: ExperimentConfig
    market: StockMarket
    actions: tuple[PortfolioAction, ...]
    distributions: tuple[PayoffDistribution, ...]
    feasible: np.ndarray
    transitions: np.ndarray
    rewards: np.ndarray

    @property
    def n_states(self) -> int:
        return self.feasible.shape[0]

    @property
    def low_index(self) -> int:
        return self.n_states

    @property
    def high_index(self) -> int:
        return self.n_states + 1

    def action_values(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.shape != (self.n_states,) or not np.isfinite(values).all():
            raise ValueError("values must be finite and have one entry per nonterminal state.")
        # Terminal states have no continuation value; rewards include the exit trade.
        q = self.rewards + self.config.gamma * (self.transitions[:, :, :self.n_states] @ values)
        return np.where(self.feasible, q, -np.inf)

    def initial_policy(self) -> np.ndarray:
        action_id = next(a.action_id for a in self.actions
                         if a.budget == min(self.config.budgets) and a.style == "equal_weight")
        return np.full(self.n_states, action_id, dtype=np.int64)


def build_model(config: ExperimentConfig | None = None,
                market: StockMarket | None = None) -> FiniteMarketMDP:
    config = config or ExperimentConfig()
    market = market or build_market(config)
    if len(market.up_probabilities) != config.n_stocks:
        raise ValueError("Market size does not match config.n_stocks.")
    actions = build_menu(config)
    grid = config.wealth_grid
    n = grid.size
    feasible = grid[:, None] >= np.asarray([a.budget for a in actions])[None, :]
    transitions = np.zeros((n, len(actions), n + 2))
    rewards = np.zeros((n, len(actions)))
    distributions = tuple(payoff_distribution(action, market) for action in actions)

    for action, distribution in zip(actions, distributions):
        aid = action.action_id
        denominator = distribution.denominator
        for state in np.flatnonzero(feasible[:, aid]):
            # Use exact integer units for exit boundaries and downward projection.
            y_units = int(grid[state]) * denominator + distribution.units
            destinations = (y_units - config.lower * denominator) // (config.grid_step * denominator)
            destinations[y_units < config.lower * denominator] = n
            destinations[y_units >= config.upper * denominator] = n + 1
            transitions[state, aid] = np.bincount(
                destinations.astype(np.int64), weights=distribution.probabilities, minlength=n + 2,
            )
            y = y_units / denominator
            rewards[state, aid] = distribution.probabilities @ (-np.expm1(-config.alpha * y))

    if not feasible.any(axis=1).all():
        raise ValueError("Every nonterminal state must have at least one feasible action.")
    if not np.allclose(transitions.sum(axis=2)[feasible], 1, rtol=0, atol=1e-12):
        raise ArithmeticError("A feasible transition row does not sum to one.")
    return FiniteMarketMDP(config, market, actions, distributions, feasible, transitions, rewards)

