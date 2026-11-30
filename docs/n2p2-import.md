# Import trained n2p2 neural models

`NeuralNetworkPotential.from_n2p2(directory, type_elements=(), cflength=1,
cfenergy=1)` reads `input.nn`, `scaling.data` and `weights.ZZZ.data`.
The supported model is a short-range `nnp_type 0` with symmetry functions
2, 3, 9, 12, 13, 20, 21, 22, 23, 24 and 25, covering every short-range
descriptor family in pinned n2p2 v2.2.0. No n2p2 library is needed at runtime.

```python
from matterweave import NeuralNetworkPotential

potential = NeuralNetworkPotential.from_n2p2(
    'trained-model', type_elements=((1,'H'),(2,'O')),
    cflength=1., cfenergy=1.)
```

A run file can use

```json
{"style":"neural_network", "file":"trained-model", "format":"n2p2",
 "type_elements":[[1,"H"],[2,"O"]], "cflength":1, "cfenergy":1}
```

`file` can also point directly to `input.nn`. Explicit type-to-element
mapping is recommended. The default assigns types 1,2,... in atomic-number
order, following n2p2's internal element order rather than the written
`elements` line. Multiple native types may map to one element. `None`/JSON
`null` excludes a type from both central networks and neighbor descriptors.
Excluded types have zero neural energy and force and can receive other
native interactions.

## Preserved model conventions

The reader reproduces the source descriptor sorting before interpreting
statistics or connection weights. All five scaling choices are supported:
none, centering, min/max scaling, scaled centering and sigma scaling.
`scale_min_short`/`scale_max_short`, `element_nodes_short` and
`normalize_nodes` are retained. Weight counts and optional connection
metadata are validated; incomplete or inconsistent models fail explicitly.

Per-element descriptor lists are converted into a shared native feature
pool. Scaling is folded into first-layer weights/biases, including sums
over aliased neighbor types. Consequently `symmetry_values` reports the
converted raw feature pool, rather than n2p2's per-element scaled array.
`atomic_energies` retains the corresponding total-energy decomposition.

Weighted functions 12/13 and 23/24/25 sum over all active chemical species.
They multiply radial terms by neighbor atomic number and angular terms
by the product of the two neighbor atomic numbers. The reader expands
them into the corresponding resolved-species functions (2/3 or 20/21/22)
and folds these factors into the first network layer before inference.
Scaling and neuron normalization still use the original per-element
source descriptor count. Aliased native types receive the same atomic
number factor once per physical neighbor; NULL types are absent.

Data-set normalization (`mean_energy`, `conv_energy`, `conv_length`) and
typed `atom_energy` offsets are included. The source's coordinate and
descriptor rescaling by `conv_length` cancels in the physical descriptor;
`cflength` still converts native lengths to model lengths. Returned energies
include `network/conv_energy + mean_energy + atom_energy`, divided by
`cfenergy`. Use conversion factors appropriate for the trained model's
units. Masses remain explicit simulation input.

Every source cutoff type 0 through 8 is supported:

| Type | Native `cutoff_function` |
| --- | --- |
| 0 | `hard` |
| 1 | `cosine` |
| 2 | `tanh` (unnormalized cube) |
| 3 | `tanh_normalized` |
| 4 | `exponential` |
| 5,6,7,8 | `poly1`, `poly2`, `poly3`, `poly4` |

The dimensionless `cutoff_alpha` gives the inner plateau for cosine and
core cutoffs; the source tanh cutoffs ignore that parameter. Layer
activation letters `l,t,s,p,r,g,c,S,e,h` map to linear, tanh, sigmoid,
softplus, ReLU, Gaussian, cosine, reverse sigmoid, negative exponential
and square. Native `activations` rows explicitly select a name per layer
and particle type; omitted rows retain tanh-hidden/linear-output defaults.
Sigmoid/softplus retain the source's saturation thresholds. Hard cutoffs
and ReLU keep their inherent nonsmooth boundaries.

All converted parameters are embedded in native checkpoints, including
activations, cutoffs, unit conversion and excluded types. The original
directory can be removed after a run is loaded. Extrapolation-warning
counters are not reconstructed. Charge networks and other training-framework formats require
their own model support; they are rejected rather than silently reinterpreted.

## Direct reference validation

The [benchmark](../benchmarks/n2p2_import.py) runs the same trained files
through unchanged LAMMPS HDNNP linked with pinned n2p2 v2.2.0. Four water
models and Cu2S cover normalized tanh and polynomial/softplus networks.
Synthetic files isolate every cutoff/activation, all scaling modes,
element-specific widths, neuron normalization, units, aliases and NULL
types. NVE/NVT/selected-axis NPT continuations are exact within native runs.
[Results, file hashes and reproduction](../benchmarks/results/n2p2-import/README.md).
Additional [compact controls](../benchmarks/results/compact-neural-networks/README.md)
cover published Anisole, Ethylbenzene and DMABN models and all compact subtypes.
[Weighted controls](../benchmarks/results/weighted-neural-networks/README.md)
cover all five weighted descriptor families, all global cutoffs and compact
subtypes, plus independent atomic-number sums and energy derivatives.

The pinned n2p2 interface rejects multiple atom-type aliases for one element.
Those source controls use canonical element types with identical physical
species, masses and coordinates. Source NULL types use a zero overlay to
complete its pair coefficients. The measured source differences retain
these documented setup conventions.

References consulted are n2p2 v2.2.0 `Mode.cpp`, `ElementMap.cpp`,
`SymFncExpRad.cpp`, `SymFncExpAngn.cpp`, `SymFncExpAngw.cpp`,
`SymFncCompRad.cpp`, `SymFncCompAngn.cpp`, `SymFncCompAngw.cpp`,
`SymFncBaseComp.cpp`, `SymFncBaseCompAng.cpp`, `CompactFunction.h`, `CoreFunction.h`,
their `Weighted` descriptor counterparts,
`SymFnc.cpp`, `CutoffFunction.cpp`, `NeuralNetwork.cpp` and
`libnnpif/LAMMPS/InterfaceLammps.cpp` from the
[official source archive](https://github.com/CompPhysVienna/n2p2/tree/v2.2.0).
The local LAMMPS HDNNP wrapper/manual and CMake download checksum were
consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
