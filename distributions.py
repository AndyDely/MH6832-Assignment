"""Convolve independent stock payoffs to obtain each portfolio's exact payoff distribution."""

from dataclasses import dataclass
from functools import reduce
from math import gcd, lcm

import numpy as np

from market import PortfolioAction, StockMarket


@dataclass(frozen=True)
class PayoffDistribution:
    # Payoffs equal units / denominator; probabilities use double precision.
    units: np.ndarray
    denominator: int
    probabilities: np.ndarray

    @property
    def payoffs(self) -> np.ndarray:
        return self.units / self.denominator


def payoff_distribution(action: PortfolioAction, market: StockMarket) -> PayoffDistribution:
    if len(action.allocations) != len(market.up_returns):
        raise ValueError("Action and market dimensions disagree.")
    downs = tuple(a * r for a, r in zip(action.allocations, market.down_returns))
    ups = tuple(a * r for a, r in zip(action.allocations, market.up_returns))
    denominator = lcm(*(r.denominator for r in downs + ups))
    offset = sum(int(r * denominator) for r in downs)
    increments = tuple(int((up - down) * denominator) for up, down in zip(ups, downs))
    lattice_step = reduce(gcd, increments)
    if lattice_step == 0:
        raise ValueError("A portfolio must have a nonzero investment.")

    # Start at the all-down payoff; each up stock adds a fixed increment.
    # Combine equal payoffs on an integer lattice to avoid enumerating 2**20 paths.
    mass = np.ones(1)
    for increment, p_up in zip(increments, market.up_probabilities):
        shift = increment // lattice_step
        next_mass = np.zeros(mass.size + shift)
        next_mass[:mass.size] += (1 - p_up) * mass
        next_mass[shift:] += p_up * mass
        mass = next_mass
    nonzero = np.flatnonzero(mass)
    units = offset + nonzero.astype(np.int64) * lattice_step
    probabilities = mass[nonzero]
    if not np.isclose(probabilities.sum(), 1.0, rtol=0, atol=1e-12):
        raise ArithmeticError("Payoff probability mass does not sum to one.")
    return PayoffDistribution(units, denominator, probabilities)

