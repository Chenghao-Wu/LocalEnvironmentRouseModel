"""Local-environment Rouse (LER) model: a Rouse chain in which the friction of a bead depends on its type and on its
neighbors along the chain. Units: k_B T = 1."""
from .sequences import is_slow, number_of_ab_bonds, slow_neighbors, standard
from .chain import bond_covariance_ideal, diffusion, msd_from_bonds, relaxation_sum, relaxation_times
from .model import CALIBRATED, LER, delta_long_chain, j_at_bound, j_at_reversal, ratio_long_chain
from .relations import FourSequenceTest, four_sequence_test, geometry
from .friction_matrix import correlations_from_friction, friction_matrix
from .calibrate import calibrate, melt_data, melt_bond_covariance

__version__ = "0.1.0"
__all__ = ["LER", "CALIBRATED", "standard", "is_slow", "slow_neighbors", "number_of_ab_bonds", "relaxation_sum", "relaxation_times", "diffusion",
           "bond_covariance_ideal", "msd_from_bonds", "four_sequence_test", "FourSequenceTest", "geometry", "delta_long_chain", "ratio_long_chain",
           "j_at_bound", "j_at_reversal", "friction_matrix", "correlations_from_friction", "calibrate", "melt_data", "melt_bond_covariance"]
