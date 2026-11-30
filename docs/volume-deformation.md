# Volume-preserving cell deformation

CellDeformation accepts volume_axes to preserve an explicitly captured
initial volume while one or two other axial lengths are driven. This follows
source fix deform's volume dimensions, with an unchanged reference aspect
ratio when two dimensions are free.

```python
from matterweave import CellDeformation

control = CellDeformation.from_state(
    initial_state, axial_rates=(('x','trate',.02),), volume_axes=('y','z'))
```

volume_axes selects one or two distinct x/y/z dimensions. They must not also
have prescribed axial rates, and at least one other axis must have an axial
rate. A frozen reference_lengths tuple is required; from_state captures it,
and run-file inputs capture the initial declared/imported cell when needed.
The reference volume is the product of these initial lengths. Tilt changes
can be combined with volume control because restricted-cell tilts do not
change volume.

With one free axis i, its new length is V_reference divided by the product
of the other two proposed lengths. With two free axes i,j, their lengths
retain reference ratio Li_reference/Lj_reference, and their product is
V_reference divided by the remaining proposed length. The positive square
root is computed using scaled fractional arithmetic and one refinement,
retaining finite dimensional products and near-unit changes before final
floating conversion. Required cell lengths, volume, increments and positions
must stay finite and representable. Collapse or overlapping controls fail
before returning a changed state.

```json
{"style":"cell_deformation", "axial_rates":[["x","trate",0.02]],
 "volume_axes":["y","z"], "reference_lengths":[8,9,10], "remap":"x"}
```

All other [deformation conventions](cell-deformation.md) remain active:
source x/none coordinate remapping, optional selected IDs, midpoint/origin
conversion, continuous unwrapped inactive positions, unchanged finite body
sizes/orientations during remapping, and retained pre-remap integration
force/energy/virial. Existing NVE/NVT/Langevin point/sphere/body dynamics,
variable-dt protocols, geometry output and complete checkpoints use the same
resolved reference. No original coordinate or run files are needed after
checkpointing.

This model targets a frozen geometric volume; it does not impose pressure
or add a conserved extended energy. It cannot share box control with another
cell operator, Nose-Hoover NPT, custom/registered integration or RATTLE.
Source velocity-boundary remapping and automatic box flips remain outside
the native deformation controls. Supported source comparison cases use units
box, flip no and primary-cell representatives without boundary crossings.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[deformation manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst) and
[fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp), including ONE_FROM_ONE,
ONE_FROM_TWO and TWO_FROM_ONE in apply_volume. Native uses the same initial
volume/aspect definitions with explicit embedded references and fractional
contractions before floating conversion.

The [benchmark](../benchmarks/volume_deformation.py) and
[raw controls](../benchmarks/results/volume-deformation/README.md) compare
source volume dimensions under velocity, engineering and true axial rates,
combined shear, both initial cell geometries, group/no remapping and free or
Morse dynamics. Independent 100-digit volume/affine maps check the law;
native geometry/bath/observation controls and deleted-input protocols verify
complete physical continuation.

[Periodic cell oscillation](cell-oscillation.md) adds the cell_oscillation
style with axial/tilt amplitude-period rows, captured reference geometry,
optional volume_axes and an explicit start_step/step_offset phase clock.
