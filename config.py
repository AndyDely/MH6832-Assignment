"""Baseline experiment settings; importing this module does not start computation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExperimentConfig:
    n_stocks: int = 20
    lower: int = 20
    initial_wealth: int = 50
    upper: int = 80
    grid_step: int = 1
    budgets: tuple[int, ...] = (10, 20, 35, 50)
    alpha: float = 0.02
    gamma: float = 0.7
    value_tolerance: float = 1e-8
    tie_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        # Small debugging fixtures may use fewer stocks; the assignment baseline uses 20.
        if not 2 <= self.n_stocks < 100:
            raise ValueError("n_stocks must be between 2 and 99.")
        integers = (self.lower, self.initial_wealth, self.upper, self.grid_step)
        if any(not isinstance(x, int) for x in integers):
            raise ValueError("This implementation uses integer wealth grids.")
        if not 0 < self.lower < self.initial_wealth < self.upper:
            raise ValueError("Require 0 < lower < initial_wealth < upper.")
        if self.grid_step <= 0 or (self.initial_wealth - self.lower) % self.grid_step:
            raise ValueError("initial_wealth must lie on the wealth grid.")
        if not self.budgets or any(not isinstance(b, int) or b <= 0 for b in self.budgets):
            raise ValueError("budgets must be positive integers.")
        if tuple(sorted(set(self.budgets))) != self.budgets:
            raise ValueError("budgets must be strictly increasing.")
        if min(self.budgets) > self.lower or max(self.budgets) >= self.upper:
            raise ValueError("Require an affordable action at lower and no unused budget >= upper.")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive.")
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be in (0, 1).")
        if not np.isfinite(self.value_tolerance) or self.value_tolerance <= 0:
            raise ValueError("value_tolerance must be finite and positive.")
        if not np.isfinite(self.tie_tolerance) or self.tie_tolerance < 0:
            raise ValueError("tie_tolerance must be finite and nonnegative.")

    @property
    def wealth_grid(self) -> np.ndarray:
        return np.arange(self.lower, self.upper, self.grid_step, dtype=np.int64)

    @property
    def initial_index(self) -> int:
        return (self.initial_wealth - self.lower) // self.grid_step

