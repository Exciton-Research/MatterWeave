# A material-specific static copper study

This study measures the equilibrium FCC structure, elastic stiffnesses and
directional Young moduli of copper under the Foiles-Baskes-Daw universal-3
embedded-atom model. It separates implementation agreement from physical
model discrepancy. The complete design is committed in
`benchmarks/protocols/copper-protocol.json`; the material working manuscript is
[historical copper manuscript](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/historical-copper-elasticity.pdf). The current
[temperature--volume article](copper-confirmation.md) incorporates this static
reference while asking a separate finite-temperature question.

The parameter file is the existing `Cu_u3.eam`, identified by SHA256. The
[potential paper](https://doi.org/10.1103/PhysRevB.33.7983) identifies elastic
properties as fitting targets for this model family. The comparison with
experiment is therefore calibration context rather than held-out force-field
validation. No coefficients are fitted in this study.

## Methods and controls

Periodic 108- and 256-atom FCC cells undergo a 21-point lattice scan from
3.45 to 3.80 angstrom. Bisection locates zero hydrostatic pressure. Four
strain amplitudes, both signs and isotropic/uniaxial/simple-shear modes give
independent stress-slope and energy-curvature routes to C11, C12, C44 and B.
Simple shear uses the engineering shear convention. Perfect homogeneous FCC
states are internally stationary by symmetry; jittered states additionally
test nonzero forces and energy derivatives.

All 94 configurations are evaluated against the recorded LAMMPS executable
with the identical potential bytes and geometry. The source conventions are
in the [LAMMPS EAM guide](https://docs.lammps.org/pair_eam.html) and
`src/MANYBODY/pair_eam.cpp` in the parent checkout. Source comparisons use
the executable's metal pressure conversion; final SI stiffnesses use
160.2176634 GPa per eV/angstrom cubed.

The equilibrium lattice parameter is 3.615000 angstrom to the shown precision.
Primary stress-derived values are C11=167.265, C12=124.153, C44=76.447 and
B=138.524 GPa. The cubic anisotropy is 3.5465, giving Young moduli 61.478,
125.971 and 193.707 GPa along [100], [110] and [111]. All preset source and
force-derivative controls pass. The complete residuals and strain-amplitude
differences remain in the records, including cancellation effects in the
smallest-strain energy curvatures and finite-range EOS-fit differences.

## Physical context and limitations

Experimental context comes from the present-measurement rows in Table III
of [Overton and Gaffney (1955)](https://doi.org/10.1103/PhysRev.98.969).
The protocol records temperatures, original units and their conversion.
Static predictions differ from the 4.2-K context by about -5.07% in C11,
-0.60% in C12 and -6.54% in C44. Those material differences remain despite
much smaller matched-program residuals. No uncertainty distribution is
invented from rounded table entries.

The simulation is a static classical 0-K calculation; the reference is
ultrasonic adiabatic response. Temperature and nuclear zero-point effects
are not resolved, and the 300-K values are context rather than a
same-temperature validation. This study does not establish defect kinetics,
finite-temperature copper properties, quantum-nuclear behavior or general
accuracy of another parameterization.

## Reproduce and view

Use the arrays extra and a LAMMPS build containing MANYBODY/EAM:

```sh
python3 -m benchmarks.copper_elasticity --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --out build/copper-reproduction
```

The benchmark requires its committed program/protocol and the specified
potential digest. A differently configured executable is a new source
comparison; its version and hash are recorded.

In the browser workbench, open
`benchmarks/results/research-followup/copper/summary.json` in **Analysis** as
an **Experiment summary**. The two size-specific results contain static
configurations and measured energy/pressure values. Their step numbers are configuration indices, not
molecular-dynamics time. Units and observable names are carried by `run.json`.
The particle view fits the cell, so quantitative volume changes
must be read from the configurations and measurements rather than apparent
screen dimensions. Full data and source controls are under the same result
directory; editable plot source is [figure generator](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/generate_followup.py).
