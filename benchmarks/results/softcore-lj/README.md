# Soft-core Lennard-Jones validation

Reproduce with NumPy and the unchanged source FEP executable:

```sh
python3 -m benchmarks.softcore_lj --lmp build/reference-fep/lmp \
  --out /tmp/softcore-lj-reproduction
```

[distinct-cells/results.json](distinct-cells/results.json) records the revision and executable hash.
[reference-build.json](reference-build.json) records the build configuration
and manual/implementation hashes. The separate Release build enables FEP,
MOLECULE and KSPACE, using serial execution and KISS FFTs. Existing reference
executables and the parent source tree are unchanged.

The 244 matched source controls contain 3,028 actual frames. They cover
uniform and explicit typed activation, zero/full/intermediate interactions,
real exponents, zero/nonzero softness, raw/shifted energies, orthogonal and
tilted cells, two timesteps, and nontrivial molecular LJ weights. Twelve
additional controls within that total compare primitive-cell image sums to
3-by-3-by-3 source supercells. Primitive lattice translations stay away from
the hard cutoff surface. Raw inputs, source dumps/screens, native inputs,
observations and checkpoints are retained.

Maximum differences are 8.89e-16 for positions, 7.78e-16 for forces,
3.47e-17 for velocities, 3.34e-16 for energy and 4.78e-18 for pressure
components.
Ninety-six independent 120-digit energy/force/activation-derivative controls
and three 2,000-digit range controls agree after rounding to doubles.
Unit checks also cover all Cartesian force components, affine cell work,
weighted shifts, extremely small distances and bounded neighbor observation.

Three separate actual source audits demonstrate deactivated singular cores,
underflowing sigma/distance powers, and cancellation of tiny activation in
the core denominator. These source behaviors do not enter ordinary agreement
gates. Native follows the stated analytic law and deactivated-core limit.

Sixty-three further geometry/bath/protocol controls cover every cutoff mode.
Together with dynamic source controls they provide 322 exact complete
physical checkpoint continuations, including kinetic/rotational energies,
forces, orientations, cell, pressure, random and protocol phase. Protocol
inputs are unavailable during continuation.

The authoritative completed benchmark is in distinct-cells/. Its
[geometry audit](geometry-audit.json) verifies 122 orthogonal and 122 tilted
controls, including both geometries in every source-control family. Earlier
root-level runs are retained: their two ordinary cell branches both used an
orthogonal fixture. The implementation is unchanged by that input correction.
Final wheel CLI checks use corrected-cli/; cli/ contains earlier probes.

Source and installed wheel each pass all 2,296 tests after moving the
restart assertions into the portable test suite. The standard-library run
passes with 737 optional-dependency skips. Five old radial checkpoints and
eleven historic checkpoints continue exactly. Final point/body CLI checks
are in corrected-cli/, including deleted-input continuation and current YAML
geometry. All 294 Python modules match source, wheel and installation.
Artifact hashes and final checks are in [validation.json](validation.json).
