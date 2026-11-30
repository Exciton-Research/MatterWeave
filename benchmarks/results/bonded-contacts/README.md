# Bonded forces with contact memory

Reproduce with NumPy from the repository root:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.bonded_contacts --out /tmp/bonded-contact-results
```

[Results](results.json) retain 96 additive controls and four MDR controls,
with 100 exact continuations. Twenty-four typed bonded variants cover
bonds, angles, dihedrals, impropers, Urey-Bradley and both CHARMM proper
families, including new nonlinear/Gaussian/generalized-FENE and
periodic/restricted/shifted bending and custom expression models. Each runs NVE, NVT, NPT and
Langevin with existing contact memory. Checkpoints retain coordinates,
forces, spin, radii, contact springs and bath phase.

At every frame, independently evaluating contact and pure bonded models
gives the same conservative sum as the combined models. Maximum energy
residual is `8.89e-16`, force residual zero and virial residual `1.78e-15`.
Completed force frames agree in deterministic baths. Langevin completed
forces include held random forcing, so its additive comparison uses a
separate conservative diagnostic. Restart still compares the complete
saved force and torque exactly.

Four MDR cases verify exact continuation of particle/contact memory and
prepared radii alongside a typed bond. Tests also check scalar evolution,
additive torques, both model orders and rejection of missing original
history owners at the outer force sum.

These are native composition checks; individual physical laws have
separate source benchmarks. Before the fix, nested bonded evaluation
with saved contact history raised an ownership error. Pure children now
retain state geometry and phase while the outer force sum owns and
validates contact history.
