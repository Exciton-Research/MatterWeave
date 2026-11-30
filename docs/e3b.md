# Explicit three-water correction

`E3B` / `e3b` implements the two-body and three-body E3B correction to a
base water force field. E3B alone is not a complete water force field.
Compose it with the appropriate base charges, dispersion and water geometry
for the selected parametrization. The [example](../examples/e3b.json)
runs the correction alone to demonstrate its inputs and continuation.

## Energy and forces

For acceptor oxygen i and hydrogen h of donor water j, define
`f_ijh=exp(-k3*r_ijh)*S(r_ijh)`. Intramolecular legs are excluded.
The switch is one below `switch`, zero at or above `cutoff3`, and
`u^2*(3-2*u)` between them, with `u=(cutoff3-r)/(cutoff3-switch)`.
The four energy contributions are:

```text
E2 = sum over unordered O-O pairs: e2*exp(-k2*r), r < cutoff2
Ea = ea*sum_j sum_(i != k) f_ij1*f_kj2
Eb = eb*sum_i sum_(j != k),h,g f_ijh*f_kig
Ec = ec*sum_i sum_(j < k),h,g f_ijh*f_ikg
```

Indices in each three-body product denote three distinct physical waters.
Ea describes double donation, Eb donation plus acceptance, and Ec double
acceptance. Three-body contributions are exactly zero for an isolated
two-water system. The two-body term uses a sharp, unshifted cutoff, as in
the source. Its default exponential tail at 5.2 Angstrom is small.
No implicit cutoff energy shift, force shift or molecular weight applies.

Forces differentiate both exponential and switching factors. Every
O-H leg acts on its acceptor oxygen and donor hydrogen. The complete
virial uses those same physical separations and forces. `components(state)`
returns the four energies under keys `e2`, `ea`, `eb`, `ec`.

Native evaluates explicit products of distinct neighbor legs. This avoids
subtracting nearly equal whole-star sums. Logarithms combine coefficient
and kernel magnitudes before exponentiation, preserving finite products
when an unscaled kernel underflows. The factored cubic switch retains
the last representable tail inside the cutoff. An active nonzero radial
force at overlapping sites fails; an unused three-body leg does not.

## Water identity, images and parameters

Each `waters` row contains three native particle IDs in oxygen, hydrogen,
hydrogen order. Rows are disjoint; all IDs must exist. Explicit rows allow
arbitrary nonnegative IDs and additional non-water particles. Hydrogen
coordinates unwrap relative to their owning oxygen before building legs.
`E3B.waters_from_state(state, oxygen_type=1)` infers O, O+1, O+2 ID rows,
validating their presence and uniqueness. JSON accepts either explicit
`waters` or numeric `oxygen_type`, which resolves to explicit rows when
the run is read. This inference requires consecutive native water IDs.

Required input is `waters`. Defaults are raw 2015 coefficients in kJ/mol
and Angstrom: `ea=150`, `eb=-1005`, `ec=1880`, `e2=453000`, `k3=1.907`,
`k2=4.872`, `switch=5`, `cutoff3=cutoff2=5.2`. All explicit parameters use
the caller's consistent units. Strengths may be signed, decay constants
and switch are nonnegative, cutoffs are positive, and switch cannot
exceed cutoff3. A zero switching width gives a sharp three-body cutoff.
Native also accepts switch zero; the source treats zero Rs as missing.

The default uses nearest O-O images and requires a sufficiently large
cell for its molecular neighbor range. Set `images=True` or wrap in
`PeriodicImages` for complete periodic molecular sums, including skewed
and partly periodic cells. Tokens distinguish translated physical waters,
so a primitive one-water cell contains genuine three-water contributions
from its periodic copies. Self-image O-O terms contribute cell work with
no net primary oxygen force. E3B does not use SpecialBonds or
ImageSpecialBonds weights; the latter are rejected on its wrapper.

The neighbor search covers `max(cutoff2, cutoff3+actual_max_OH_length)`.
No nominal bond-length allowance or fixed neighbor allocation is needed.
`search` accepts the standard native choices, `max_images=100000` bounds
image candidates, and `max_terms=10000000` bounds active three-body products.
Limits fail explicitly and can be increased by the caller.

## Presets and continued dynamics

`E3B.from_preset(waters, preset=2015, units='real')` supports 2011 and 2015.
JSON accepts `preset` and `units` with either water-selection form. The
2011 raw strengths are 1745.7, -4565, 7606.8 and 2349000; its decay and
cutoff parameters match 2015. Preset 2008 is unsupported in the inspected
source and native model. The literal source energy/length multipliers are:

| Units | Energy multiplier | Length multiplier |
| --- | --- | --- |
| real | 1/4.184 | 1 |
| metal | .103653271 | 1 |
| si | 1.660578e-21 | 1e-10 |
| cgs | 1.660578e-14 | 1e-8 |

These are source preset conventions, including its literal metal factor;
they are not an independently inferred general unit conversion. Preset
arguments resolve to explicit coefficients. Native checkpoints retain all
water IDs, parameters and image controls, with no source file dependency.
Point, sphere and body runs support NVE, NVT, isotropic NPT and Langevin
continuation. E3B adds no rotational torque at an individual particle site.

## Source range difference and validation

The source computes O-H contacts behind an O-O bound of cutoff3+bondL,
but requests an O-O neighbor cutoff of max(cutoff2,cutoff3). With cutoffs
5.2, skin .3, O-O distance 5.6 and an inward .9 hydrogen displacement,
an active O-H leg is absent from the source neighbor list. A three-water
audit gives source energy `-2.9762335791617545e-5` and complete native
energy `-3.133025397437887e-5`. An independent 100-digit calculation with
the source's 5.5 O-O reach reproduces its energy within `1.36e-20`.
The OPENMP variant inherits the same neighbor cutoff and contact bound.
Matched controls use a 1.1 neighbor skin to cover all active contacts.
Source files and raw audit results are retained unchanged.

The [benchmark](../benchmarks/e3b.py) and
[archive](../benchmarks/results/e3b/README.md) contain 79 matched controls,
691 source frames and 63 exact native continuations. They cover separate
and combined terms, two/three/four waters, multiple switching widths,
orthogonal and skewed primitive cells, NVE/NVT/NPT, all four source
component energies, and both presets in four unit systems. Reduced-unit
maximum energy/force/pressure differences are `4.44e-15`, `6.28e-15` and
`3.00e-14`. Unit-scaled preset energy/force/virial differences are at most
`2.21e-11`, with the raw dimensional values preserved in the archive.

Forty-eight independent 100-digit star-sum controls have maximum scaled
error `3.02e-16`. An underflow-rescued three-body energy `1.409522495e-51`
agrees within `1.71e-14` relative error. Twelve additional native particle/
bath cases continue exactly. NVE timestep refinement gives drift ratios
`3.99992` to `3.99995`. Unit tests check every Cartesian force, all nine
affine cell changes for each term, molecular wrapping, primitive/supercell
energy equality, arbitrary IDs, cutoff tails, unused overlaps, both JSON
forms and continued staged runs after deleting the input.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_e3b.rst),
[serial implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_e3b.cpp), and
[OPENMP implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_e3b_omp.cpp).
