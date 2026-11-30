# Shift covalent bond lengths

`ShiftedTersoff(pair, shift)` applies the source Tersoff `shift` convention
to an existing `Tersoff`, `TersoffMixture`, `TersoffZBL`,
`TersoffZBLMixture`, `TersoffModified` or `TersoffModifiedMixture` model.

```python
from matterweave import ShiftedTersoff, TersoffZBLMixture

base = TersoffZBLMixture.from_file('SiC.tersoff.zbl',
    type_elements=((1,'Si'),(2,'C'),(3,None)))
potential = ShiftedTersoff(base, -.1)
```

Every radial function uses `r+shift`; actual center vectors define the
bond angles, force directions and cell work. This includes radial
cutoffs, exponentials, environment weights, nuclear screening, Fermi
switches and MOD-C constant work. A negative shift extends the physical
cutoff and moves a radial feature outward. A positive shift moves it
inward. All evaluated shifted distances must remain positive.

The search radius is `pair.cutoff-shift`, which must be positive and
obey the minimum-image half-face bound. The native search always covers
the full shifted analytic support, independent of a neighbor skin.
The source returns its original unshifted neighbor radius, so source
comparisons keep negative shifts within the configured neighbor skin.
No source absolute-value continuation through nonpositive shifted
lengths is inferred. Zero shift preserves the ordinary model exactly.
Nested shifts and unrelated model types are rejected.

Run files use `shifted_tersoff` with an embedded `pair` and `shift`:

```json
{"style":"shifted_tersoff", "shift":-0.1,
 "pair":{"style":"tersoff_modified", "file":"Si.tersoff.mod", "element":"Si"}}
```

Nested file paths are resolved against the run file. Coefficients and
the shift are embedded before saving, so checkpoints and staged protocols
need no original model or run file. Ignored mappings on the wrapped
model retain their ordinary [NULL behavior](covalent-null.md).
Conservative minimization and native NVE/NVT/NPT interfaces are supported.

The [benchmark](../benchmarks/shifted_tersoff.py) compares both shift signs
through unchanged source Tersoff, Tersoff/ZBL, MOD and MOD-C, including
mixed GaN short-range coefficients, aliases, ignored particles and
outer-support pairs. Dimer controls independently compare radial energy
and force at `r+shift` while requiring cell work about the actual radius.
Tests check Cartesian/cell derivatives, zero-shift equality and exact
file-independent pressure continuation.
[Measurements and reproduction](../benchmarks/results/shifted-tersoff/README.md).

References consulted: local `doc/src/pair_tersoff.rst`,
`pair_tersoff_zbl.rst`, `pair_tersoff_mod.rst`,
`src/MANYBODY/pair_tersoff.cpp` shift branches, `init_one`,
`attractive` and the corresponding ZBL/MOD overrides at revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
