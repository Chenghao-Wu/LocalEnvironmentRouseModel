"""Test of transferable friction with four sequences, Eqs. (3) and (4). No friction coefficient is needed."""
from dataclasses import dataclass
import numpy as np
from .chain import bond_covariance_ideal, msd_from_bonds
from .sequences import is_slow, standard

NAMES = ("alternating", "diblock", "slow_ends", "slow_center")


def geometry(N, C0=None):
    """beta and C_N from the bond covariance (default: ideal chain, beta = (N^2 - 16) / [4 (N^2 - 4)], C_N = (2/3)(1 - 4 / N^2))."""
    M = msd_from_bonds(bond_covariance_ideal(N) if C0 is None else np.asarray(C0, float))
    if len(M) != N:
        raise ValueError(f"the bond covariance must be {N - 1} x {N - 1} for {N} beads")
    M = 0.5 * (M + M[::-1, ::-1])
    s = {k: np.where(is_slow(standard(k, N)), 1.0, -1.0) for k in NAMES}
    q = {k: v @ M @ v for k, v in s.items()}
    d = q["alternating"] - q["diblock"]
    return (q["alternating"] - 0.5 * (q["slow_ends"] + q["slow_center"])) / d, d / (4 * s["slow_ends"] @ M @ np.ones(N))


@dataclass(frozen=True)
class FourSequenceTest:
    delta: float        # relative deviation of the left side of Eq. (3) from the right side; 0 for transferable friction
    ratio: float        # R of Eq. (4)
    bound: float        # C_N; R < C_N for transferable friction
    beta: float


def four_sequence_test(alternating, diblock, slow_ends, slow_center, N, C0=None):
    """Apply Eqs. (3) and (4) to T, or to any quantity proportional to it, of four sequences of length N."""
    beta, bound = geometry(N, C0)
    rhs = (1 - beta) * alternating + beta * diblock
    return FourSequenceTest(float(0.5 * (slow_ends + slow_center) / rhs - 1), float((alternating - diblock) / (slow_ends - slow_center)), float(bound), float(beta))
