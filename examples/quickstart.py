"""Predict the dynamics of a sequence, calibrate the model, and test transferable friction."""
import ler

# 1. Predict: relaxation time and diffusion relative to the alternating chain, at nominal friction contrast 100
model = ler.LER.calibrated(100)
rouse = ler.LER.calibrated(100, "transferable")                   # best pair of monomer frictions, J = 0
C0 = ler.melt_bond_covariance(16)                                # measured chain statistics; omit C0 for an ideal chain
print("T / T_alternating   LER   Rouse  melt")
for v in ler.melt_data()["blind"]["sequences"].values():
    s = v["sequence"]
    print(f"{s}    {model.relative(s, C0=C0)[0]:.2f}  {rouse.relative(s, C0=C0)[0]:.2f}   {v['T']:.2f}")

# 2. Calibrate theta and J on four short chains
run = next(r for r in ler.melt_data()["runs"] if r["N"] == 16 and r["contrast"] == 100)
q = run["sequences"]
fit = ler.calibrate({q[k]["sequence"]: q[k] for k in ("diblock", "mixed_1", "mixed_2")}, reference=q["alternating"]["sequence"])
print(f"\ncalibration on N = 16: theta = {fit.theta:.2f}, J = {fit.J:.2f}")

# 3. Test transferable friction with four sequences: no friction coefficient enters
t = ler.four_sequence_test(*(q[k]["T"] for k in ("alternating", "diblock", "slow_ends", "slow_center")), N=16, C0=ler.melt_bond_covariance(16))
print(f"exact relation, Eq. (3): deviation {t.delta:+.1%} (transferable friction: 0)")
print(f"ratio, Eq. (4): R = {t.ratio:.3f} (transferable friction: below {t.bound:.3f})")
