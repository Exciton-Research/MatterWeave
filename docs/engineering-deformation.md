# Engineering strain references and target-cell helpers

CellDeformation supports source engineering strain rates through erate, with
initial reference lengths captured explicitly. The reference stays fixed
while the current cell evolves, including protocols and checkpoint restart.

```python
from matterweave import CellDeformation

control = CellDeformation.from_state(
    initial_state,
    axial_rates=(('x','erate',.02),),
    tilt_rates=(('xy','erate',.015),))
```

For an axial component, dL_a/dt=R*L_reference,a. For xy, the tilt velocity is
R*Ly_reference; for xz and yz it is R*Lz_reference. These are constant
engineering rates relative to the captured initial box, not exponential
rates relative to the changing current length. They can be mixed with vel
or trate components from [prescribed deformation](cell-deformation.md).

Direct construction accepts explicit reference_lengths. An engineering row
without that reference fails; from_state freezes it from State.cell. Run
files containing erate automatically capture the imported/declared initial
cell when reference_lengths is absent. The resolved specification embeds
those lengths before inputs are removed. Later stages retain this reference
unless they explicitly provide a different control. Old vel/trate specs
without the new field remain readable and retain their prior physical phase.

```json
{"style":"cell_deformation", "axial_rates":[["x","erate",0.02]],
 "tilt_rates":[["xy","erate",0.015]], "reference_lengths":[8,9,10]}
```

## Reaching a specified cell

```python
from matterweave import Cell, CellDeformation

target = Cell((8.1,8.9,10.2), (.3,-.2,.1))
control = CellDeformation.to_cell(initial_state, target, duration=.25)
```

to_cell chooses constant axial/tilt velocities reaching the target after the
specified positive physical duration. The caller chooses matching run steps
or a protocol duration and removes the control when it should stop; this
helper does not install a hidden stopping clock. Periodic directions must
remain unchanged. Native cells use the source midpoint expansion and
zero-origin coordinate conventions. The helper supplies its own rates and
reference_lengths, while remap/particles/max_atoms remain available options.
An unchanged target produces an explicit zero-rate control. A required rate
that cannot be represented fails rather than silently missing its endpoint.

The implementation combines dimensional products before floating conversion.
Body sizes, velocity/rotation conventions, cached-force phase and coordinate
selection remain those of CellDeformation. All current box/tilt metadata,
pressure observation, supported baths and complete continuation remain active.

See the [point input](../examples/engineering_deformation.json),
[body input](../examples/engineering_deformation_body.json) and
[runner](../examples/engineering_deformation.py).

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[deformation manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst) and
[fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp). Source erate uses initial axial
lengths, and shear erate uses the initial perpendicular length. The target
helper is compared to centered axial final and tilt final source settings.
Source controls use units box, remap x/none and flip no. These helpers do
not add source velocity-boundary remapping, box flips, arbitrary target
origins or other time-dependent deformation styles.

The [benchmark](../benchmarks/engineering_deformation.py) and
[raw controls](../benchmarks/results/engineering-deformation/README.md) include
192 engineering-rate and 32 target-cell cases, providing 2,912 matched source
frames. Twenty-eight independent 100-digit maps check geometry. Eighteen
native geometry/bath/observation controls and three deleted-input protocols
complete 254 exact checkpoints. Five earlier deformation checkpoints also
match their previous installed wheel byte-for-byte in all available physical
and cell arrays after three continued steps.

[Volume-preserving deformation](volume-deformation.md) adds volume_axes
for one or two free dimensions, with initially captured reference lengths
and aspect ratio, supported baths and complete physical continuation.
