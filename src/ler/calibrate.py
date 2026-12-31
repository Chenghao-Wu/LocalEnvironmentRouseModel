"""Calibration of theta and J, and the melt data of the Letter."""
import json
from importlib import resources
import numpy as np
from scipy.optimize import least_squares
from .model import LER


def _file(name):
    return resources.files(__package__).joinpath("data", name)


def melt_data():
    """T, D and mean ln tau of the simulated melts (dictionary; see its entry 'units')."""
    return json.loads(_file("melt.json").read_text())


def melt_bond_covariance(N):
    """Bond covariance <b_i . b_j> of the melt chains, N = 16, 32 or 48 (48: continued from 32)."""
    with _file("melt_statistics.npz").open("rb") as f, np.load(f) as d:
        if f"C0_{N}" not in d.files:
            raise ValueError("N must be 16, 32 or 48")
        return d[f"C0_{N}"]


def calibrate(data, reference, transferable=False):
    """Least-squares theta and J from sequences of one length.

    data: {sequence: {"T": T / T_ref, "D": D / D_ref, "dmu": difference of the mean ln tau_p}}; "D" and "dmu" are optional.
    reference: the sequence that defines the ratios. transferable=True keeps J = 0 (best pair of Rouse frictions)."""
    def observables(m, s):
        t = m.relaxation_times(s)
        return np.log(t.sum()), np.log(t).mean(), np.log(m.diffusion(s))

    def residuals(p):
        m = LER(p[0], 0.0 if transferable else p[1])
        ref, out = observables(m, reference), []
        for s, v in data.items():
            o = np.subtract(observables(m, s), ref)
            out.append(o[0] - np.log(v["T"]))
            if "dmu" in v:
                out.append(o[1] - v["dmu"])
            if "D" in v:
                out.append(o[2] - np.log(v["D"]))
        return np.array(out)

    best = min((least_squares(residuals, x) for x in ([1, 0.3], [2, 0.8], [4, 0.1], [0.5, 1.5])), key=lambda o: o.cost)
    return LER(float(best.x[0]), 0.0 if transferable else float(best.x[1]))
