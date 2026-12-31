import numpy as np
import pytest
import ler

NAMES = ("alternating", "diblock", "slow_ends", "slow_center")
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))


def run(N, r):
    return next(x for x in ler.melt_data()["runs"] if x["N"] == N and x["contrast"] == r)["sequences"]


# ---------------------------------------------------------------- theory
def test_uniform_ideal_chain():
    N = 12                                                      # sum_p 1 / (24 sin^2(p pi / 2N)) = (N^2 - 1) / 36 for b = 1, zeta = 1, kT = 1
    t = ler.relaxation_times(np.ones(N))
    assert np.allclose(t, 1 / (24 * np.sin(np.arange(1, N) * np.pi / (2 * N)) ** 2))
    assert np.isclose(ler.relaxation_sum(np.ones(N)), (N ** 2 - 1) / 36)


def test_pair_formula_equals_spectrum_for_any_friction_and_conformation():
    rng = np.random.default_rng(1)
    for N in (4, 9, 16):
        z = np.exp(rng.normal(0, 2, N)); a = rng.normal(size=(N - 1, 2 * N)); C0 = a @ a.T / N
        assert np.isclose(ler.relaxation_sum(z, C0), ler.relaxation_times(z, C0).sum())
        assert np.isclose(ler.relaxation_sum(z, C0), ler.relaxation_sum(np.diag(z), C0))


@pytest.mark.parametrize("N", [16, 32])
@pytest.mark.parametrize("melt", [False, True])
def test_exact_relation_holds_for_transferable_friction_only(N, melt):
    C0 = ler.melt_bond_covariance(N) if melt else None
    C0 = C0 if C0 is None else 0.5 * (C0 + C0[::-1, ::-1])      # chains have no direction
    for theta in (-3, 0.5, 2, 7):
        m = ler.LER(theta, 0.0)
        t = ler.four_sequence_test(*(m.relaxation_sum(ler.standard(s, N), C0) for s in NAMES), N=N, C0=C0)
        assert abs(t.delta) < 1e-9 and np.isclose(t.ratio, t.bound * np.tanh(theta / 2)) and t.ratio < t.bound
        m = ler.LER(theta, 0.3)
        assert ler.four_sequence_test(*(m.relaxation_sum(ler.standard(s, N), C0) for s in NAMES), N=N, C0=C0).delta < -1e-4


def test_ideal_geometry():
    for N in (8, 16, 48):
        beta, bound = ler.geometry(N)
        assert np.isclose(beta, (N ** 2 - 16) / (4 * (N ** 2 - 4))) and np.isclose(bound, 2 / 3 * (1 - 4 / N ** 2))


def test_long_chain_limits():
    N = 1600
    for theta, J in ((0.9, 0.22), (2.04, 0.8)):
        t = {s: ler.LER(theta, J).relaxation_sum(ler.standard(s, N)) for s in NAMES}
        q = ler.four_sequence_test(*(t[s] for s in NAMES), N=N)
        assert np.isclose(q.delta, ler.delta_long_chain(theta, J), atol=2e-3) and np.isclose(q.ratio, ler.ratio_long_chain(theta, J), atol=5e-3)
    assert np.isclose(ler.ratio_long_chain(1.3, ler.j_at_bound(1.3)), 2 / 3)
    t = {s: ler.LER(1.3, ler.j_at_reversal(1.3)).relaxation_sum(ler.standard(s, N)) for s in NAMES}
    assert np.isclose(t["alternating"], t["slow_ends"], rtol=3e-3)


def test_sum_rule():
    m = ler.LER(1.7, 0.6); a, b = "ABAAABAABBBBBAAB", ler.standard("alternating", 16)
    mu = lambda s: np.log(m.relaxation_times(s)).mean()
    lhs = 15 * (mu(a) - mu(b)) - np.log(m.diffusion(a) / m.diffusion(b))
    assert np.isclose(lhs, 0.6 * (ler.number_of_ab_bonds(a) - ler.number_of_ab_bonds(b)))


def test_friction_matrix_round_trip():
    m = ler.LER.calibrated(100, "coupled"); Z = m.friction_matrix("ABAAABAABBBBBAAB"); C0 = ler.melt_bond_covariance(16)
    assert np.allclose(ler.friction_matrix(C0, *ler.correlations_from_friction(Z, C0)), Z)


def test_bad_input():
    for f in (lambda: ler.is_slow("ABC"), lambda: ler.standard("alternating", 10), lambda: ler.standard("random", 16), lambda: ler.relaxation_sum([1, -1, 1]),
              lambda: ler.LER.calibrated(50), lambda: ler.LER(1, 1).relative("AB" * 4, "AB" * 5), lambda: ler.melt_bond_covariance(20)):
        with pytest.raises(ValueError):
            f()


# ---------------------------------------------------------------- numbers of the Letter
@pytest.mark.parametrize("r", [10, 100])
def test_calibration(r):
    q = run(16, r); d = {q[k]["sequence"]: q[k] for k in ("diblock", "mixed_1", "mixed_2")}; ref = q["alternating"]["sequence"]
    for kind, t in (("LER", False), ("transferable", True)):
        m, p = ler.calibrate(d, ref, transferable=t), ler.LER.calibrated(r, kind)
        assert np.isclose(m.theta, p.theta, atol=2e-3) and np.isclose(m.J, p.J, atol=1e-3)


@pytest.mark.parametrize("N,r,delta,ratio", [(16, 10, -0.090, 0.648), (16, 100, -0.238, 1.115), (32, 10, -0.106, 0.717), (32, 100, -0.276, 1.272)])
def test_melts_violate_the_exact_relation(N, r, delta, ratio):
    q = run(N, r); t = ler.four_sequence_test(*(q[s]["T"] for s in NAMES), N=N, C0=ler.melt_bond_covariance(N))
    assert np.isclose(t.delta, delta, atol=2e-3) and np.isclose(t.ratio, ratio, atol=5e-3)


@pytest.mark.parametrize("r,expected", [(10, (0.015, 0.086)), (100, (0.046, 0.226))])
def test_predictions_for_32_beads(r, expected):
    q = {k: v for k, v in run(32, r).items() if k != "alternating"}
    for kind, e in zip(("LER", "transferable"), expected):
        assert np.isclose(rms([np.log(ler.LER.calibrated(r, kind).relative(v["sequence"])[0] / v["T"]) for v in q.values()]), e, atol=6e-4)


def test_blind_sequences():                                      # these predictions use the distances measured in the melt
    q = ler.melt_data()["blind"]["sequences"].values(); C0 = ler.melt_bond_covariance(16)
    for kind, e in (("LER", 0.054), ("transferable", 0.142)):
        assert np.isclose(rms([np.log(ler.LER.calibrated(100, kind).relative(v["sequence"], C0=C0)[0] / v["T"]) for v in q]), e, atol=6e-4)


def test_48_beads():
    q = {k: v for k, v in ler.melt_data()["long"]["sequences"].items() if k != "alternating"}
    for kind, e in (("LER", 0.082), ("transferable", 0.279)):
        assert np.isclose(rms([np.log(ler.LER.calibrated(100, kind).relative(v["sequence"])[0] / v["T"]) for v in q.values()]), e, atol=6e-4)


@pytest.mark.parametrize("N,key,expected", [(16, "blind", (0.016, 0.058)), (48, "long", (0.045, 0.117))])
def test_coupled_model(N, key, expected):
    q = {k: v for k, v in ler.melt_data()[key]["sequences"].items() if k != "alternating"}; m = ler.LER.calibrated(100, "coupled")
    e = np.array([np.log(np.divide(m.relative(v["sequence"], C0=ler.melt_bond_covariance(N)), (v["T"], v["D"]))) for v in q.values()])
    assert np.allclose([rms(e[:, 0]), rms(e[:, 1])], expected, atol=1e-3)
