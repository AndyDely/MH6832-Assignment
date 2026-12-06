"""Binomial stock returns and a fixed dollar-allocation menu with exact rational amounts."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from config import ExperimentConfig


@dataclass(frozen=True)
class StockMarket:
    up_probabilities: tuple[float, ...]
    up_returns: tuple[Fraction, ...]
    down_returns: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        n = len(self.up_probabilities)
        if n == 0 or len(self.up_returns) != n or len(self.down_returns) != n:
            raise ValueError("Stock parameter lengths must agree.")
        if any(not 0 < p < 1 for p in self.up_probabilities):
            raise ValueError("All up probabilities must be in (0, 1).")
        if len(set(self.up_probabilities)) != n:
            raise ValueError("Up probabilities must be pairwise distinct.")
        if any(not isinstance(r, Fraction) or r <= 0 for r in self.up_returns):
            raise ValueError("Positive up returns must be specified as Fractions.")
        if any(not isinstance(r, Fraction) or not -1 < r < 0 for r in self.down_returns):
            raise ValueError("Down returns must be Fractions in (-1, 0).")

    @property
    def means(self) -> np.ndarray:
        p = np.asarray(self.up_probabilities)
        up = np.asarray(self.up_returns, dtype=float)
        down = np.asarray(self.down_returns, dtype=float)
        return p * up + (1 - p) * down

    @property
    def variances(self) -> np.ndarray:
        p = np.asarray(self.up_probabilities)
        spread = np.asarray(self.up_returns, dtype=float) - np.asarray(self.down_returns, dtype=float)
        return p * (1 - p) * spread**2


@dataclass(frozen=True)
class PortfolioAction:
    action_id: int
    budget: int
    style: str
    allocations: tuple[Fraction, ...]

    @property
    def name(self) -> str:
        return f"B{self.budget}_{self.style}"


STYLES = ("low_volatility", "equal_weight", "high_volatility")


def build_market(config: ExperimentConfig) -> StockMarket:
    indices = range(1, config.n_stocks + 1)
    magnitudes = tuple(Fraction(8 + i - 1, 200) for i in indices)
    return StockMarket(
        up_probabilities=tuple(float(Fraction(100 + i, 200)) for i in indices),
        up_returns=magnitudes,
        down_returns=tuple(-r for r in magnitudes),
    )


def build_menu(config: ExperimentConfig) -> tuple[PortfolioAction, ...]:
    n = config.n_stocks
    denominator = n * (n + 1) // 2
    weights = {
        "low_volatility": tuple(Fraction(n + 1 - i, denominator) for i in range(1, n + 1)),
        "equal_weight": (Fraction(1, n),) * n,
        "high_volatility": tuple(Fraction(i, denominator) for i in range(1, n + 1)),
    }
    actions = []
    # Fixed ordering gives reproducible ties: budget first, then the style order above.
    for budget in config.budgets:
        for style in STYLES:
            actions.append(PortfolioAction(
                action_id=len(actions), budget=budget, style=style,
                allocations=tuple(budget * q for q in weights[style]),
            ))
    return tuple(actions)

