# Named types in LAMMPS data files

The native data reader supports `Atom Type Labels`, `Bond Type Labels`,
`Angle Type Labels`, `Dihedral Type Labels` and `Improper Type Labels`.
Each section maps declared numeric types to case-sensitive names. Atom,
mass and topology rows can mix numeric types and names from the matching
kind. The simulation still uses numeric types internally.

```text
Atom Type Labels

1 C
2 H

Bond Type Labels

1 C-H

Masses

C 12.011
H 1.008
```

The runnable [data file](../examples/type-labels.data) and
[run file](../examples/type-labels.json) show explicitly selected harmonic
bonds. Names identify coefficient types; they do not assign elements,
units, masses or a chemical model automatically.

```python
from matterweave import read_lammps_data

data = read_lammps_data("type-labels.data")
print(data.type_labels["atom"][1])       # C
print(data.type_number("bond", "C-H"))   # 1
selected = data.rows("Bonds", types=["C-H"])
```

`type_labels` and its nested numeric-to-name tables are read-only.
`type_number` accepts the singular kind `atom`, `bond`, `angle`,
`dihedral` or `improper`, and a mapped name or positive Python integer.
`rows` accepts names or integers in its topology type selection. Run
files can use `"topology":{"types":["C-H"]}` with an imported system.
`mass_by_type` overrides can also use atom names; using a number and
its name twice is a duplicate override and is rejected.

## Definitions, ordering and characters

Each supplied kind must map every declared type exactly once, including
unused types. Numeric IDs and names must both be unique within that
kind. The same name may occur in different kinds. Missing or unknown
names fail explicitly; native import never guesses a type from spelling.
Maps must precede their corresponding atom/topology rows and all mass
or coefficient sections, following the pinned source reader's ordering
checks. Duplicate label sections and incomplete maps are rejected.

Names may contain printable ASCII punctuation, including brackets,
parentheses, internal `#` and quote characters. They cannot begin with
a digit, `#` or `*`, and cannot contain whitespace. Data-file quote
characters are literal; these rows do not run the LAMMPS input-script
quote parser. For label, atom, mass and topology rows a comment begins
at a whitespace-delimited token starting with `#`. Thus `C#1` remains
one name while `C # comment` contains a name followed by a comment.
Header and coefficient sections retain their source convention of
starting a comment at the first `#` anywhere in the line.

Native import additionally accepts named type fields in coefficient
sections, including both `PairIJ` fields and all eight Class II cross
sections. They are resolved to numeric strings before the caller selects
the coefficient convention. This is a native extension: the pinned
source `read_data` coefficient parser requires numeric indices there.
Use numeric coefficient indices for a data file shared with that source.
Because its coefficient-comment convention is retained, labels containing
an internal `#` cannot be used in coefficient rows; use their numbers.

Names do not change the existing coefficient conversions. Harmonic
factors, angular units, mixing rules and imported exclusions remain
explicit. General triclinic rotation, image flags, original atom IDs,
finite-body orientations and density-derived masses retain their normal
[data-file conventions](system-import.md).

## Saved simulations and validation

Import expands named types, selected topology and coefficients into the
same numeric simulation specification as numeric data. Protocols and
checkpoints embed that specification, so continuation does not reopen
the data file or require a label map. The descriptive label tables remain
available on the Python import result; State and Frame retain numeric
types. This feature does not execute `labelmap` commands, infer molecular
interactions from label spellings, merge multiple data files or accept
named types in unrelated native JSON coefficient tables.

The [finished benchmark](../benchmarks/results/type-labels/README.md)
compares 18 general-cell readers with unchanged source `write_data`
output, covering all eight native atom styles, mixed point/body flags,
two rotated bases and literal hash/quote/bracket names. Analytic rotated
coordinates agree within `1.78e-15`. Two molecular trajectories cover
all five type kinds, named masses, harmonic bonds/angles/impropers,
OPLS torsions and Coulomb exclusions over 26 matched frames. Maximum
force/energy differences are `1.20e-13` / `6.00e-15`; independent spring
energies agree exactly. All 30 continuations are exact. The source
coefficient-label rejection is archived separately from the matched
source-compatible controls.

References: LAMMPS manuals
[type labels](https://docs.lammps.org/Howto_type_labels.html),
[labelmap](https://docs.lammps.org/labelmap.html),
[read_data](https://docs.lammps.org/read_data.html), and implementations
`src/read_data.cpp` (`typelabels`, `parse_coeffs`), `src/atom.cpp`
(atom/topology/mass rows), `src/label_map.cpp` and `src/utils.cpp`
(`is_type`), revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026). The manuals cite Gissinger et al., J. Phys. Chem. B
128, 3282-3297 (2024).
