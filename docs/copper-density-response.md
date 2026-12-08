# Cubic symmetry and the explicit density-curvature channel

This secondary analysis interprets the small EAM term
`D = sum F''(rho)*(rho'_xy)^2`. It was motivated by the earlier exploratory
D/R split and cubic symmetry, and defined before examining the new complete
interaction estimates. It does not change the primary confirmation margins,
run endpoints or uncertainty classifications.

At an ideal static cubic FCC site, reflection symmetry cancels the density
derivative under simple xy shear: the contributions proportional to
`f'(r)*rx*ry/r` cancel. Therefore D vanishes even when the embedding function
is nonlinear. This statement concerns the ideal static configuration; it does
not set quantum zero-point displacements in real copper to zero.

Small site displacements break the cancellation. The pair contribution's
gradient with respect to its separation vector is

```text
q = f''(r)*rx*ry*rvec/r^2
    + f'(r)*((ry,rx,0)/r - rx*ry*rvec/r^3).
```

Accumulating `q dot (u_i-u_j)` over each site's neighbors defines `J*u`.
The local quadratic displacement approximation is then
`D2 = sum F''(rho_ideal)*(J*u)^2`. It uses the actual recorded displacements
and fixed ideal-lattice derivatives; no parameter is fitted to the measured D.
The approximation is local. Changes across tabulated knots, cutoffs, or large
displacements can limit it, and its residual is retained.

If the displacement covariance additionally follows classical harmonic
statistics at fixed volume, its covariance is proportional to temperature.
Under that extra assumption the mean D2 is proportional to T. Agreement of
D2 with D alone does not establish harmonic thermal statistics: the evaluated
displacements can themselves be anharmonic.

The static controls use both original copper tabulations, a 256-site cubic
cell and fixed symmetric perturbations. The ideal D vanishes to numerical
roundoff, the smallest perturbations recover the quadratic prediction, and
the prediction retains the stated density-rescaling gauge invariance.
These imposed perturbations are mathematical controls, not additional thermal
trajectories. The full finite-temperature analysis retains all 256 declared
Langevin cases from the main cohort, both sizes/models and all four corners.

The primary [800,2400) ps interval uses the exact D from the already frozen
analysis. The new outputs are D2, mean-square site displacement after removing
a uniform translation, the exact-minus-quadratic residual, temperature-doubling
residuals at each reference volume, and the four-corner density interaction.
Maximum displacements are reported without selecting or discarding frames.
Parent-level t15 intervals preserve AB/CD and exact/approximate covariance;
ratios are withheld if their denominator interval includes zero. No new
practical-margin test is imposed on this small channel.

Both D and D2 are invariant under the stated linear density-transfer and
density-rescaling transformations. The remaining regular term still includes
embedding and pair/geometric contributions. A small explicit F'' term does
not imply that embedding or electrons are unimportant, and this analysis does
not identify unique electronic or phonon mechanisms in real copper.

```bash
python -m unittest tests.test_copper_density_symmetry -v
python -m benchmarks.copper_density_symmetry --out build/copper-density-symmetry-static.json
python -m benchmarks.copper_density_response --data build/copper-precision \
  --analysis build/copper-precision-analysis --out build/copper-density-response --workers 4
```

The secondary analysis requires the complete primary cohort and checks its
source receipts and registered protocols. The physical tables, interpolation
and primary microscopic response are unchanged. Its definitions are recorded
in `benchmarks/protocols/copper-density-response-protocol.json`.
