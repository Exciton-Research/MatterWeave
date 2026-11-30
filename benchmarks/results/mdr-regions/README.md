# Curved and translating MDR wall validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.mdr_regions \
  --lmp /path/to/lmp --out benchmarks/results/mdr-regions
```

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [geometry, motion and source conventions](../../../docs/mdr-regions.md).

[results.json](results.json) retains 240 source trajectories and 38640
matched frames. Ten geometries cover Cartesian/tilted planes, inside/outside
spheres and inside/outside open cylinders along x/y/z. Three motion modes
cover fixed, linear translation and a full prescribed oscillation. Both
normal damping modes, linear-history/Mindlin sliding and zero/nonzero wall
adhesion include rolling and twisting resistance. Each starts with a gap
and develops contact, plastic memory and apparent-radius growth.
Source data, complete inputs, screens and owner/property dumps are retained.

Largest source/native differences are 8.882e-16 in position, 3.750e-14 in
velocity, 4.959e-12 in force, 3.001e-13 in spin, 1.036e-12 in torque,
1.111e-16 in radius, 8.054e-18 in pressure and 4.472e-12 in nonlocal particle
properties. Every trajectory has exact midpoint restart, including current
surface phase, contact histories and radius-dependent inertia. Additional
continuations cover plane/tilted/sphere boundaries under NVE, NVT and
nuclear Langevin, plus invariant periodic plane/cylinder directions under
selected-axis NPT.

Thirty-three independent foundation integrations check three generic
ellipses and ten surface geometries at three overlaps. The largest absolute
force error is 1.674e-10. Curved normal MDR response follows the rigid-flat
construction; the effective radius in spin resistance uses wall sphere
radius and twice the cylinder radius, matching source curvature.

A separate initially overlapping plastic-plane audit retains a 1.088e-5
initial force difference following the source harness's additional run-zero
setup. Its raw input, source screen/dump and native result remain available.
It is separate from the matched trajectory totals. The earlier failing
cylinder pilot inputs and initial-contact pilot are retained as diagnostic
artifacts; corrected curvature controls are represented by results.json.
Composite/capped surfaces, region rotation, distributed execution and
accelerated kernels were not executed.
