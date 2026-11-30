# GRO coordinate/velocity interchange

Run from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=/tmp/molecule-chem/lib:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.gro --lmp build/reference-extra/lmp \
  --out /tmp/gro-reproduction
```

The format references are the GROMACS 2026.4 GRO manual and the upstream
coordinate I/O implementation, linked in docs/gro.md and reference.json.
No GROMACS executable is invoked. LAMMPS supplies physical snapshots and
its existing source/analytic checks; the GRO conversion itself is checked
against independent literal decimal fields, not a source GRO dump style.
No parent LAMMPS files were changed.

Sixty-four source-snapshot conversion controls contain 192 records. They
cross orthogonal, tilted, partially periodic and open cells; complete and
partial owner sets; three/nine position decimals; native unit scales of
one/ten; and present/absent velocities. Source inputs, raw full-precision
dumps and GRO outputs are retained. Independent 100-digit Decimal operations
check every position and present velocity field, row name and descriptive
serial. Parsed wire numbers are scaled independently after ordinary binary
reading, matching the stated native conversion convention. The box is
checked separately from fixed coordinate/velocity fields.

Maximum source-snapshot coordinate quantization was 0.0015945615620909237
native length units and velocity quantization 0.0004916464547371491 native
velocity units, both within their configured output precision/unit bounds.
Source box roundoff was zero. The largest independent Morse energy/force
check differed by 5.552e-17 on the imported physical state.

Thirty-two native trajectory controls cover point, sphere, body and mixed
geometry across eight existing ensemble settings, including changing and
tilted NPT cells. Their 288 records use twelve position decimals with length
scale ten and velocity scale 0.1. Maximum coordinate quantization was
5.000000413701855e-12, velocity quantization 4.999473057765158e-15 and box
roundoff 8.882e-16. Independent Morse checks differed by at most 2.221e-16.
These imports intentionally recover fresh point centers/velocities, not
original finite-body geometry, spin, charges, contact or ensemble phase.
Each original physical trajectory and each newly initialized point import
has its own exact checkpoint continuation.

Thirty-three independent literal controls include 32 bounded random layouts
across four precisions and two scales, plus 100001 owners crossing the
five-column serial rollover. The 6900101-byte rollover file retains labels
99999, 0, 1 at the boundary while native owner rows remain distinct.
A deleted-source staged workflow retains center velocities, cell, explicit
masses and its complete embedded protocol. All 65 original/fresh/protocol
physical checkpoint tails are exact. Ordinary format quantization is not
used as a substitute for checkpoint state.

The first benchmark setup omitted scale arguments while reading converted
records. Its independent scaling calculation also initially used the default
28-digit Decimal multiplication, which can perturb an exact binary midpoint;
all independent conversion operations now use the declared 100-digit context.
Earlier setup attempts remain in sibling gro-before-binary-unit-oracle,
gro-before-scale-options and gro-before-decimal-context. A complete successful
run before the CRLF maximum-title boundary regression remains in
 gro-before-crlf-title-boundary. Final results above were regenerated through
the finished implementation, including that header fix.

All 2040 source tests passed in 379.638 seconds and all 2040 installed-wheel
tests passed in 377.408 seconds. The standard-library run passed in 67.235
seconds with 603 NumPy-dependent skips. All 42 focused tests, 11 historical
checkpoint checks, examples, scoped style checks and repository whitespace
checks passed. Scalar/NumPy CLI fields are exactly equal; installed output
is byte-identical. Native restart from step 13 through 16 is exact. See
validation.json and cli/verification.json.
