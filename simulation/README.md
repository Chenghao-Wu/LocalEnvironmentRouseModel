# Simulations

Melts of 512 flexible Kremer-Grest chains (N = 16, 32, 48) at density 0.85 and temperature 1 in Lennard-Jones units. All beads have identical interactions. Fast and slow beads differ only in the friction of the Langevin thermostat, 10 and 100 or 1000, or, in the control without drag, only in mass.

- **MD code:** [fastMD](https://github.com/Chenghao-Wu/fastMD) (MIT license), a development version later than the public `main` branch.
- **Changes for this work:** `fastMD_type_friction.patch` adds the command `langevin_gamma TYPE GAMMA`, a Langevin friction for each bead type, and cross-correlations of the normal stresses. The patch refers to that development version and does not apply to the current public branch.
- **Start configurations:** equilibrated homopolymer melts in LAMMPS data format; they are not part of this repository.

The exact drag `zeta` of a bead of mass `m` at time step `dt` requires the thermostat rate `gamma = (2/dt) artanh(zeta dt / 2m)`.
