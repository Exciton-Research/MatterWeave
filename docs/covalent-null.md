# Ignore selected types in covalent models

`StillingerWeberMixture`, `TersoffMixture`, `TersoffZBLMixture` and
`TersoffModifiedMixture` accept `None` in `type_elements`, corresponding
to source `NULL` pair mappings. JSON uses `null`.

```python
from matterweave import TersoffZBLMixture

potential = TersoffZBLMixture.from_file('SiC.tersoff.zbl',
    type_elements=((1,'Si'),(2,'C'),(3,'Si'),(4,None)))
```

An ignored type contributes no central energy, does not enter any active
atom's environment, and receives zero force and work from that model.
It may coincide with an active center because the excluded pair is never
evaluated. Other models may act on it. Its mass and velocity still
contribute to global kinetic energy, temperature and pressure, and it
participates in the chosen integrator and global baths.

Multiple active native types can map to one element. Each active ordered
element triplet still requires coefficients; excluded types need none.
At least one mapped element must be active, although an individual
configuration may contain only ignored particles. Missing particle-type
mappings and unknown element symbols remain errors. Mappings are
embedded in run files and checkpoints along with model coefficients.

The [benchmark](../benchmarks/covalent_null.py) checks unchanged source
SW, Tersoff, Tersoff/ZBL, MOD and MOD-C with an ignored center initially
overlapping an active atom, active aliases and static/NVE/NVT/selected-axis
NPT. A source zero overlay completes the ignored pair coefficients.
Independent controls compare against physically deleting the ignored
particle, require exact active energy/forces/work, and verify free drift
and exact checkpoint continuation.
[Measurements and reproduction](../benchmarks/results/covalent-null/README.md).
The corresponding local pair manuals and `pair_sw.cpp`, `pair_tersoff.cpp`,
`pair_tersoff_zbl.cpp`, `pair_tersoff_mod.cpp` and `pair_hybrid_overlay.cpp`
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
