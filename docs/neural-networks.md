# Native atomic neural-network energies

`NeuralNetworkPotential` (`neural_network`) evaluates typed atomic
symmetry functions followed by a dense network for each central type.
It computes conservative forces and cell work through analytic reverse
chain rules. The runtime needs only the Python standard library.

```python
from matterweave import NeuralNetworkPotential

potential = NeuralNetworkPotential(
    symmetry_functions=((2,1,.5,.1,2.5),),
    networks=((1, (
        (((.7,),), (.2,)),       # one tanh hidden neuron
        (((.4,),), (-.0789501280899616,)),  # one linear output
    )),))
```

These synthetic weights demonstrate the format. Predictive simulation of
a material requires an appropriately trained and validated parameter set.
No training procedure or fitted material weights are inferred.

## Descriptor rows

The default cosine cutoff is `fc(r)=(1+cos(pi*r/rc))/2` below `rc`, zero above.
`cutoff_function` also selects hard, tanh, normalized tanh, exponential or
polynomial cutoffs. `cutoff_alpha` gives the inner plateau where applicable;
see the [n2p2 conventions](n2p2-import.md).
Rows use the n2p2 function numbering:

| Type | Row |
| --- | --- |
| 2, radial | `(2,neighbor_type,eta,radial_shift,cutoff)` |
| 3, narrow angular | `(3,neighbor_type_1,neighbor_type_2,eta,lambda,zeta,cutoff[,radial_shift])` |
| 9, wide angular | Same angular fields, starting with `9` |
| 20, compact radial | `(20,neighbor_type,left,right,subtype)` |
| 21, compact narrow angular | `(21,neighbor_type_1,neighbor_type_2,left,right,angle_left,angle_right,subtype)` |
| 22, compact wide angular | Same compact angular fields, starting with `22` |

Type 2 sums `exp(-eta*(r-rs)^2)*fc(r)` over matching neighbors.
Angular rows sum once over unordered matching neighbor pairs, with factor
`2^(1-zeta)*(1+lambda*cos(theta))^zeta`. Type 3 multiplies Gaussian/cutoff
terms for all three triangle sides; type 9 uses only the two center-neighbor
sides. Optional angular shifts apply to each Gaussian side. `eta>=0`,
`lambda=+/-1`, `zeta>=1` and positive cutoffs are required. The zeta bound
keeps the angular energy differentiable at collinear endpoints.

Compact descriptors use a bump on the open radial interval `(left,right)`.
For `x=abs((2*r-left-right)/(right-left))`, its value is the selected core
polynomial `p1`, `p2`, `p3`, `p4`, or `exp(1-1/(1-x*x))` (`e`). It is zero
outside the interval. Negative left bounds allow a peak at zero distance.
An `a` suffix on a polynomial replaces `x` by `(2-x)*x` in the radial
core. Angular bumps use the same core without that transformation, with
angles and bounds in degrees. Type 21 multiplies radial bumps for all
three sides; type 22 uses only the two center-neighbor sides. They do not
use the global cutoff function. Angular bounds fit within `[0,180]` or
are centered on 0 or 180 with width at most 360 degrees. Exact collinear
triplets are omitted, matching n2p2 v2.2.0; endpoint-centered angular bumps
therefore retain the source's discontinuity at exact collinearity.

Descriptors are invariant to translation, rotation and permutations within
a species. `symmetry_values(state)` returns raw per-site descriptor rows
in declared order. All central types share that order. Neighbors use the
existing minimum-image geometry; angular neighbor-neighbor distances are
formed from the same center's image vectors. Cutoffs retain the native
half-face restriction. [PeriodicImages](neural-images.md) provides complete
neural image environments and matching per-site diagnostics in primitive
cells. Molecular exclusion weighting remains outside this model.

## Network and model files

Each `networks` row is `(particle_type,layers)`. Each layer contains
`(weights,biases)`, with one output-by-input weight row per bias. Hidden
layers default to tanh; the final layer defaults to one linear output.
`activations=((type,(name,...)),...)` can select a function for each layer,
including sigmoid, softplus, ReLU, Gaussian, cosine and the other
[imported activations](n2p2-import.md). A single linear layer is also accepted.
Dimensions and all finite coefficients are checked.

Inputs are `(G-centers)/scales`, defaulting to zero centers and unit scales.
Scales are positive and have one value per descriptor. Atomic energies are
`energy_offsets[type]+energy_scale*network_output`, with a positive common
energy scale and optional typed offsets. Units are explicit and unchanged.
`atomic_energies(state)` gives the same decomposition used for total energy.

`NeuralNetworkPotential.from_file(path)` reads a version-1 JSON object with
these constructor fields plus `"version":1`. A run file can use
`{"style":"neural_network","file":"model.json"}`. The model is embedded
in checkpoints, so the weight file is not needed for continuation. This is
a native model format. `from_n2p2` separately reads supported trained
short-range n2p2 settings, statistics and connection files, preserving
their ordering, scaling and unit conventions. See the
[reader scope and direct HDNNP validation](n2p2-import.md). Other
training-framework files need conversion to the native descriptor order,
normalization and network layout.

Conservative minimization, NVE/NVT/NPT, staged protocols and exact restart
use the ordinary native interfaces. The implementation evaluates a scalar
analytic graph; it is not a distributed or GPU neural backend.

## Validation and references

The [benchmark](../benchmarks/neural_network.py) compares exactly equivalent
radial network functions with unchanged source Lepton under NVE/NVT/selected
NPT. Linear radial atomic networks are pair additive, and nonlinear
two-site tanh networks have a closed pair expression. These controls validate
identical energy/force/work functions without representing them as a source
HDNNP file comparison. Two-species angular networks separately check analytic
descriptors, force/cell derivatives, symmetries, fixed-duration energy
refinement and file-independent continuation.
[Measurements and reproduction](../benchmarks/results/neural-networks/README.md).
Compact descriptors additionally have independent polynomial/geometry,
force and cell derivative checks, and direct trained HDNNP comparisons;
see [compact controls](../benchmarks/compact_neural_network.py).

The descriptor conventions follow the primary
[n2p2 function definitions](https://compphysvienna.github.io/n2p2/api/symmetry_function_types.html)
and [descriptor overview](https://compphysvienna.github.io/n2p2/topics/descriptors.html).
The corresponding `SymFncExpRad`, `SymFncExpAngn` and `NeuralNetwork`
source implementations were consulted in the project's
[source documentation](https://compphysvienna.github.io/n2p2/doxygen/NeuralNetwork_8cpp_source.html).
Local LAMMPS `doc/src/pair_hdnnp.rst`, `pair_lepton.rst`,
`src/ML-HDNNP/pair_hdnnp.cpp` and `src/LEPTON/pair_lepton.cpp` were consulted
at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
