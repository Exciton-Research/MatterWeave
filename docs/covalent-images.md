# Covalent energies in primitive periodic cells

`CovalentImages` / `covalent_images` evaluates complete periodic SW and
Tersoff neighbor-image environments. A cutoff can span several cells.
Different images of one physical atom remain distinct neighbors in angle
and bond-order sums, and all image forces contribute to their physical
atoms. The reported energy and cell work belong to the primitive cell.
For C/H reactive hydrocarbons, [REBOImages](rebo-images.md) supplies the
longer three-hop coordination closure required by conjugation.

```python
from matterweave import CovalentImages, StillingerWeber

model = CovalentImages(StillingerWeber.from_file("Si.sw", element="Si"))
```

```json
{"style":"covalent_images",
 "model":{"style":"tersoff_mixture", "file":"SiC.tersoff",
          "type_elements":[[1,"Si"],[2,"C"]]}}
```

The [one-atom example](../examples/covalent-images.json) uses explicit
synthetic SW coefficients and a cubic cell with six nearest image
neighbors. It includes nonzero three-body energy and cell work even
though its atomic translation force is exactly zero. Coefficients,
units, masses and chemical mappings remain explicit user inputs.

## Complete neighbor environments

Supported parents are `StillingerWeber`, `StillingerWeberMixture`,
`Tersoff`, `TersoffMixture`, `TersoffZBL`, `TersoffZBLMixture`,
`TersoffModified`, `TersoffModifiedMixture` and `ShiftedTersoff`.
This includes MOD/MOD-C constants, both radial-shift signs, element
aliases and NULL/None ignored types. Every active ordered triplet still
requires its parent coefficients. Ignored types are omitted before
building image environments, including overlapping ignored sites.

For each physical center, every image inside the parent search cutoff
has a separate neighbor identity. SW evaluates half the pair energy
for every directed center-neighbor edge, plus every unordered pair of
distinct image neighbors in its three-body term. Tersoff retains its
one-half directed pair energy and excludes only the particular neighbor
image under consideration from that bond's environment. Another image
of that same atom remains in the environment. These counting rules also
apply to images of the center itself.

All copies share their physical owner's translation force. An edge to
the center's own image has no atomic translation force and retains its
cell work. The complete work includes image translations, so primitive
pressure and affine energy derivatives remain well defined. Internal
angular forces retain rotational invariance and a symmetric work tensor.
Only physical atoms receive energies/integration states in public output.

Orthogonal, restricted triclinic, partly periodic and open cells are
supported. Reciprocal-face bounds cover all candidate translations even
for skewed cells and unwrapped coordinates. Open directions contribute
no lattice translations. The existing strict parent cutoff convention
is retained. `ShiftedTersoff` uses the full physical search radius
`parent.cutoff-shift`, with radial functions evaluated at `r+shift` and
angles evaluated at their actual geometry.

`max_images` defaults to 100000 and bounds candidate translations per
physical pair. `max_sites` also defaults to 100000 and bounds primary
atoms plus temporary directed neighbor-image entries. Neighbor images
for different centers can count separately toward that bound. These
guards limit memory/work; increasing them permits larger enumerations
without changing the energy definition.

## Composition, execution and saved models

Image enumeration is local to this interaction. Other composed models
retain their own cell/cutoff conventions. Molecular special-bond scaling
is not inferred for these many-body environments. Use the parent's
explicit type mappings for a separately fitted component; this wrapper
does not define reactive image graphs or change an electrostatic model.
[Pair/electrostatic image sums](periodic-images.md) have their own wrapper.

The scalar and NumPy engines support the complete physical force/work
through ordinary point, sphere and ellipsoid mechanics, minimization,
supported constraints, nuclear thermal/pressure controls and protocols.
Finite-particle orientation does not change a center-based covalent law.
All graph data are reconstructed from the instantaneous state; the
parent and original State are not modified. File coefficients and nested
shift/mapping choices are embedded before saving. Restart requires no
image history, extra checkpoint format or original parameter file.

EAM/ADP, MEAM, neural and reactive image environments require their own
supported implementations and are outside this covalent wrapper. Parent
limitations, fitted units and numerical conventions remain in force.
For example, the native full analytic SW support retains its documented
difference from a source tolerance-shortened cutoff, and GaN MOD alone
is only the short-range part of its fitted material model.

## Independent and source validation

The [finished benchmark](../benchmarks/results/covalent-images/README.md)
compares 83 source controls and 747 matched frames, including one-atom
NVE/NVT/NPT cells, tilted primitive cells, slabs, wires, both shift signs,
NULL overlaps and seven unchanged published parameter files. Maximum
force/energy/pressure differences are `7.11e-14` / `1.91e-14` / `1.17e-15`.

An independent cubic SW star has six neighbor images, three opposite
neighbor pairs and twelve perpendicular pairs. Its angular factor is
`3*(-1+1/3)^2 + 12*(1/3)^2 = 8/3`. An independent cubic Tersoff star
retains one opposite and four perpendicular neighbors in each directed
bond environment. Closed energies and isotropic cell derivatives agree
within `4.45e-16`, with exact zero atomic forces. Twenty models also
match ordinary minimum-image calculations in 27-fold replicated cells.
Four full Hamiltonian refinements have drift ratios `3.99983` through
`4.00038` on halving dt.

All 203 benchmark continuations are exact: 83 source controls and 120
point/sphere/ellipsoid NVE/NVT/NPT/Langevin runs. Twenty captured ordinary
nearest-image energy/force/work controls remain bit-for-bit unchanged.
Tests additionally cover Cartesian/nine affine derivatives, partial/open
replication, arbitrary IDs, lattice translations, ignored-only systems,
size limits, scope isolation and nested shifted-file protocols after
deleting original inputs.

References: LAMMPS manuals [SW](https://docs.lammps.org/pair_sw.html),
[Tersoff](https://docs.lammps.org/pair_tersoff.html),
[Tersoff/ZBL](https://docs.lammps.org/pair_tersoff_zbl.html),
[modified Tersoff](https://docs.lammps.org/pair_tersoff_mod.html),
`doc/src/Developer_par_neigh.rst`, and the corresponding
`src/MANYBODY/pair_{sw,tersoff,tersoff_zbl,tersoff_mod,tersoff_mod_c}.cpp`
implementations and full neighbor-list loops, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
