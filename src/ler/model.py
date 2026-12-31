"""The LER model, Eq. (5) of the Letter: zeta_i = zeta0 exp(theta b_i + J h_i).

b_i = 1 for a slow bead and 0 for a fast one; h_i is the number of slow neighbors along the chain for a fast bead and 0 for a
slow one. The coupled LER model adds Z_i,i+1 = c (zeta_i zeta_i+1)^1/2."""
from dataclasses import dataclass
import numpy as np
from .chain import diffusion, relaxation_sum, relaxation_times
from .sequences import is_slow, slow_neighbors, standard

# (theta, J, c) from four sequences with N = 16 (alternating, diblock, two irregular ones), Kremer-Grest melts, by nominal contrast
CALIBRATED = {
    "LER": {10: (0.8952555488785122, 0.21879106149206892, 0.0), 100: (2.0420396535048178, 0.795501266094953, 0.0)},
    "coupled": {100: (1.9343466986630804, 0.8249816474363338, -0.2962296658629841)},
    "transferable": {10: (1.4923166233440313, 0.0, 0.0), 100: (6.033726170985008, 0.0, 0.0)},
}


@dataclass(frozen=True)
class LER:
    theta: float
    J: float
    c: float = 0.0
    zeta0: float = 1.0

    @classmethod
    def calibrated(cls, contrast, kind="LER"):
        """Parameters of the Letter: contrast 10 or 100; kind 'LER', 'coupled' or 'transferable' (best Rouse frictions, J = 0)."""
        try:
            return cls(*CALIBRATED[kind][contrast])
        except KeyError:
            raise ValueError(f"no parameters for kind {kind!r} at contrast {contrast!r}") from None

    def friction(self, sequence):
        """Friction coefficient of every bead."""
        b = is_slow(sequence)
        return self.zeta0 * np.exp(self.theta * b + self.J * slow_neighbors(b) * ~b)

    def friction_matrix(self, sequence):
        z = self.friction(sequence)
        k = self.c * np.sqrt(z[1:] * z[:-1])
        return np.diag(z) + np.diag(k, 1) + np.diag(k, -1)

    def _z(self, sequence):
        return self.friction_matrix(sequence) if self.c else self.friction(sequence)

    def relaxation_sum(self, sequence, C0=None):
        """T, the sum of the stress relaxation times (proportional to the chain contribution to the viscosity)."""
        return relaxation_sum(self._z(sequence), C0)

    def relaxation_times(self, sequence, C0=None):
        return relaxation_times(self._z(sequence), C0)

    def diffusion(self, sequence):
        return diffusion(self._z(sequence))

    def relative(self, sequence, reference="alternating", C0=None):
        """(T, D) of a sequence divided by those of a reference of the same length: a standard name or a sequence."""
        N = len(is_slow(sequence))
        ref = standard(reference, N) if reference in ("alternating", "diblock", "slow_ends", "slow_center") else reference
        if len(is_slow(ref)) != N:
            raise ValueError("the reference must have the same length")
        return self.relaxation_sum(sequence, C0) / self.relaxation_sum(ref, C0), self.diffusion(sequence) / self.diffusion(ref)


def _xy(theta, J):
    b = np.exp(theta)
    return (b - 1) / (b + 1), (np.exp(2 * np.asarray(J, float)) - 1) / (b + 1)


def delta_long_chain(theta, J):
    """Deviation from the exact relation for N -> infinity, Eq. (6)."""
    x, y = _xy(theta, J)
    return -(3 * y / 4) / (1 + 3 * y / 4 - x ** 2 / 8)


def ratio_long_chain(theta, J):
    """The ratio R for N -> infinity, 2x/3 + 4y/(3x)."""
    x, y = _xy(theta, J)
    return 2 * x / 3 + 4 * y / (3 * x)


def j_at_bound(theta):
    """J above which R exceeds 2/3 (N -> infinity)."""
    b = np.exp(theta)
    return 0.5 * np.log(2 * b / (1 + b))


def j_at_reversal(theta):
    """J above which the alternating chain relaxes more slowly than the chain with slow ends (N -> infinity)."""
    b = np.exp(theta)
    return 0.5 * np.log(1 + (b - 1) * (b + 2) / (4 * (b + 1)))
