# Local-environment Rouse (LER) model

Code and data for the manuscript *Local-Environment Rouse Model for Copolymer Relaxation* (Zhenghao Wu).

The Rouse model describes a copolymer by giving each type of monomer its own friction. In the LER model the friction of a bead also depends on its neighbors along the chain:

```math
\zeta_i=\zeta_0\,\exp(\theta\,b_i+J\,h_i)
```

- $b_i$ is 1 for a slow bead (B) and 0 for a fast bead (A).
- $h_i$ is the number of slow neighbors of a fast bead along the chain, and 0 for a slow bead.
- $J=0$ gives the Rouse model with transferable friction.

The Python package `ler` computes relaxation times and diffusion coefficients of any two-component sequence, calibrates $\theta$ and $J$, and tests with four sequences whether *any* choice of monomer frictions can describe a set of data.

## Install

```bash
git clone https://github.com/Chenghao-Wu/LocalEnvironmentRouseModel.git
cd LocalEnvironmentRouseModel
pip install .            # numpy and scipy
pip install ".[test]" && pytest
```

## Use

```python
import ler

# Predict: relaxation time T and diffusion coefficient D relative to the alternating chain
model = ler.LER.calibrated(100)                       # parameters of the manuscript, friction contrast 100
T, D = model.relative("ABBBBAAAAAAABBBB")

# Your own parameters
model = ler.LER(theta=1.5, J=0.4)
model.friction("AABBAABB")                            # friction of every bead
model.relaxation_times("AABBAABB")                    # full spectrum, k_B T = 1, bond length 1

# Calibrate on measured ratios (T, and optionally D and the shift of the mean ln tau)
model = ler.calibrate({"AAAAAAAABBBBBBBB": {"T": 0.52, "D": 2.0}, "BBBBAAAAAAAABBBB": {"T": 0.90}}, reference="AB" * 8)

# Test transferable friction: T, or a quantity proportional to it such as the viscosity of an unentangled melt
test = ler.four_sequence_test(alternating=1.0, diblock=0.52, slow_ends=0.90, slow_center=0.47, N=16)
test.delta                                            # 0 for transferable friction, Eq. (3)
test.ratio, test.bound                                # ratio < bound for transferable friction, Eq. (4)
```

`python examples/quickstart.py` runs the same steps on the melt data.

| Function | Manuscript |
|---|---|
| `relaxation_sum(friction, C0)` | Eq. (1), and its generalization to a friction matrix |
| `four_sequence_test(...)`, `geometry(N, C0)` | Eqs. (3) and (4) |
| `LER(theta, J)` | Eq. (5) |
| `LER(theta, J, c)` | coupled LER model (Supplemental Material) |
| `delta_long_chain`, `ratio_long_chain`, `j_at_bound`, `j_at_reversal` | Eq. (6) and the phase diagram |
| `friction_matrix(C0, int_C, x, D)` | zero-frequency friction matrix from measured correlations |

`C0` is the bond covariance $\langle\mathbf b_i\cdot\mathbf b_j\rangle$ of the chain. Without it an ideal chain is used. `ler.melt_bond_covariance(N)` returns the measured one.

## Accuracy

Root-mean-square errors of $\ln(\mathcal T/\mathcal T_{\rm alt})$ in Kremer-Grest melts at friction contrast 100. Parameters from four sequences with $N=16$; every number is checked by `pytest`.

| Test | LER | Rouse, best frictions |
|---|---|---|
| Five sequences, $N=32$ | 0.046 | 0.226 |
| Eight random sequences, $N=16$ (predicted before the simulations) | 0.054 | 0.142 |
| Three sequences, $N=48$ (predicted before the simulations) | 0.082 | 0.279 |

The gain is largest for blocky sequences. For well-mixed sequences both models have errors of about 0.04.

## Contents

| Folder | Contents |
|---|---|
| `src/ler` | the package, with the melt data (`melt.json`) and measured chain statistics |
| `tests`, `examples` | tests against exact results and the numbers of the manuscript; quick start |
| `simulation` | how the melts were simulated, and the changes to the MD code |

## License

MIT, see [LICENSE](LICENSE).
