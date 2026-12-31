"""Copolymer sequences: strings of 'A' (fast) and 'B' (slow), or boolean arrays that are True for slow beads."""
import numpy as np


def is_slow(sequence):
    """Boolean array, True for slow (B) beads."""
    if isinstance(sequence, str):
        s = sequence.upper()
        if len(s) < 2 or set(s) - {"A", "B"}:
            raise ValueError("a sequence is a string of at least two letters A (fast) and B (slow)")
        return np.array(list(s)) == "B"
    b = np.asarray(sequence)
    if b.ndim != 1 or len(b) < 2 or b.dtype != bool:
        raise ValueError("a sequence is a string of A and B, or a one-dimensional boolean array")
    return b


def slow_neighbors(sequence):
    """Number h_i of slow neighbors along the chain for every bead (0, 1 or 2)."""
    b = is_slow(sequence).astype(int)
    return np.r_[0, b[:-1]] + np.r_[b[1:], 0]


def number_of_ab_bonds(sequence):
    b = is_slow(sequence)
    return int(np.sum(b[1:] != b[:-1]))


def standard(name, N):
    """The four sequences of the exact relation: 'alternating', 'diblock', 'slow_ends', 'slow_center'. N is a multiple of 4."""
    if N < 4 or N % 4:
        raise ValueError("N must be a multiple of 4")
    q = N // 4
    s = {"alternating": "AB" * (2 * q), "diblock": "A" * (2 * q) + "B" * (2 * q),
         "slow_ends": "B" * q + "A" * (2 * q) + "B" * q, "slow_center": "A" * q + "B" * (2 * q) + "A" * q}
    if name not in s:
        raise ValueError(f"unknown sequence {name!r}; choose from {', '.join(s)}")
    return s[name]
