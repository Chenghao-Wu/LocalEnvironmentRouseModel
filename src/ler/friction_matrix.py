"""Zero-frequency friction matrix Z of a chain from measured correlations, without a model of the friction (k_B T = 1).

    B Z^-1 B^T   = (1/3) C(0) [int_0^inf C(t) dt]^-1 C(0) = G
    B Z^-1 1 / N = -G C(0)^-1 x,     x = lim <[R_cm(t) - R_cm(0)] . b(0)>
    1 / D        = 1^T Z 1
"""
import numpy as np
from .chain import _matrix


def _frames(N):
    B = np.diff(np.eye(N), axis=0)
    return B, np.vstack([B, np.ones(N) / N])


def friction_matrix(C0, int_C, x, D):
    """Z from the bond covariance C0 = C(0), the integral of C(t), the center-of-mass response x and the diffusion coefficient D."""
    C0, int_C, x = (np.asarray(a, float) for a in (C0, int_C, x))
    N = len(C0) + 1
    A = _frames(N)[1]
    Gb = C0 @ np.linalg.solve(int_C, C0) / 3
    g = -Gb @ np.linalg.solve(C0, x)
    G = np.block([[Gb, g[:, None]], [g[None, :], np.array([[D + g @ np.linalg.solve(Gb, g)]])]])
    Z = A.T @ np.linalg.solve(G, A)
    return 0.5 * (Z + Z.T)


def correlations_from_friction(Z, C0):
    """Inverse of friction_matrix: (int_C, x, D) of a chain with friction (vector or matrix) Z and bond covariance C0."""
    Z, C0 = _matrix(Z), np.asarray(C0, float)
    A = _frames(len(Z))[1]
    G = A @ np.linalg.solve(Z, A.T)
    Gb, g = G[:-1, :-1], G[:-1, -1]
    return C0 @ np.linalg.solve(Gb, C0) / 3, -g @ np.linalg.solve(Gb, C0), float(1 / Z.sum())
