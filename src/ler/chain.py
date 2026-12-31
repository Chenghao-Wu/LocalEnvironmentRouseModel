"""Relaxation times and diffusion of a chain with linear forces and a given zero-frequency friction (k_B T = 1).

`friction` is a vector of bead frictions or a symmetric N x N friction matrix Z. The conformations enter through the bond
covariance C0_ij = <b_i . b_j> of the N - 1 bond vectors; the default is an ideal chain with unit mean-square bond length."""
import numpy as np


def _matrix(friction):
    z = np.asarray(friction, float)
    Z = np.diag(z) if z.ndim == 1 else z
    if Z.ndim != 2 or Z.shape[0] != Z.shape[1] or len(Z) < 2 or not np.allclose(Z, Z.T):
        raise ValueError("friction must be a vector or a symmetric square matrix")
    if np.linalg.eigvalsh(Z)[0] <= 0:
        raise ValueError("friction must be positive")
    return Z


def bond_covariance_ideal(N, b2=1.0):
    return b2 * np.eye(N - 1)


def msd_from_bonds(C0):
    """Matrix M_ij = <|R_i - R_j|^2> from the bond covariance."""
    n = len(C0)
    L = np.tril(np.ones((n + 1, n)), -1)                         # R_i = R_0 + sum of the first i bonds
    G = L @ C0 @ L.T
    g = np.diag(G)
    return g[:, None] + g[None, :] - 2 * G


def _bond_mobility(Z):
    B = np.diff(np.eye(len(Z)), axis=0)
    return B @ np.linalg.solve(Z, B.T)


def relaxation_sum(friction, C0=None):
    """Sum of the stress relaxation times, T = (1/2) int tr[C(0)^-1 C(t)] dt.

    For a friction vector this is Eq. (1) of the Letter, T = sum_{i<j} z_i z_j M_ij / (6 sum_k z_k)."""
    z = np.asarray(friction, float)
    N = len(z)
    C0 = bond_covariance_ideal(N) if C0 is None else np.asarray(C0, float)
    if C0.shape != (N - 1, N - 1):
        raise ValueError(f"the bond covariance must be {N - 1} x {N - 1} for {N} beads")
    if z.ndim == 1:
        if np.any(z <= 0):
            raise ValueError("friction must be positive")
        return float(z @ msd_from_bonds(C0) @ z / (12 * z.sum()))
    return float(np.trace(np.linalg.solve(_bond_mobility(_matrix(z)), C0)) / 6)


def relaxation_times(friction, C0=None):
    """The N - 1 stress relaxation times tau_p, longest first."""
    Z = _matrix(friction)
    C0 = bond_covariance_ideal(len(Z)) if C0 is None else np.asarray(C0, float)
    w, U = np.linalg.eigh(C0)
    H = (U * np.sqrt(w)) @ U.T
    return np.sort(np.linalg.eigvalsh(H @ np.linalg.inv(_bond_mobility(Z)) @ H) / 6)[::-1]


def diffusion(friction):
    """Center-of-mass diffusion coefficient, 1 / (sum of all elements of Z)."""
    return float(1 / _matrix(friction).sum())
