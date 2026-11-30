"""Atomic symmetry functions and dense neural energies with analytic forces."""

from dataclasses import dataclass,field
from itertools import combinations
import json
from math import fsum,isfinite,tanh
from pathlib import Path

from .core import Evaluation,particle_type
from .differentiation import Scalar,clamp,dot,exp,reverse,sqrt,switch,value
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer


def _tanh(x):
    v = value(x)
    if not isfinite(v):
        raise ValueError('neural-network activation exceeds the finite range')
    t = tanh(v)
    return x.unary(t,1-t*t) if isinstance(x,Scalar) else t


def _feature(row,neighbors,types):
    kind = row[0]
    if kind == 2:
        _,label,eta,shift,cutoff = row
        return sum(exp(-eta*(r-shift)**2)*switch(r,0.,cutoff)
                   for j,_,r in neighbors if types[j] == label and value(r) < cutoff)
    _,first,second,eta,lam,zeta,cutoff,shift = row
    result = 0.
    for (j,left,r),(k,right,s) in combinations(neighbors,2):
        if (tuple(sorted((types[j],types[k]))) != (first,second)
                or value(r) >= cutoff or value(s) >= cutoff):
            continue
        cosine = clamp(dot(left,right)/(r*s),-1.,1.)
        radial = (r-shift)**2+(s-shift)**2
        cut = switch(r,0.,cutoff)*switch(s,0.,cutoff)
        if kind == 3:
            difference = tuple(a-b for a,b in zip(left,right))
            squared = dot(difference,difference)
            if value(squared) >= cutoff*cutoff:
                continue
            distance = sqrt(squared)
            radial += (distance-shift)**2
            cut = cut*switch(distance,0.,cutoff)
        result += (2**(1-zeta))*(1+lam*cosine)**zeta*exp(-eta*radial)*cut
    return result


@dataclass(frozen=True)
class NeuralNetworkPotential(_VirialPotential):
    """Behler radial/narrow/wide angular descriptors with typed dense networks.

    Functions use numeric types 2,3,9. A network row is (particle_type,
    layers), where each layer is (output-by-input weights, biases).
    Hidden layers use tanh and the single output is linear.
    """

    symmetry_functions: tuple
    networks: tuple
    centers: tuple = ()
    scales: tuple = ()
    energy_scale: float = 1.
    energy_offsets: tuple = ()
    cutoff: float = field(init=False)
    _networks: object = field(init=False,repr=False,compare=False)
    _offsets: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        functions,labels = [],set()
        for spec in self.symmetry_functions:
            row = tuple(spec)
            if not row or type(row[0]) is not int or row[0] not in (2,3,9):
                raise ValueError('neural symmetry functions require type 2, 3 or 9')
            kind = row[0]
            if kind == 2:
                if len(row) != 5:
                    raise ValueError('type 2 requires neighbor type, eta, radial shift and cutoff')
                label = particle_type(row[1])
                labels.add(label)
                eta,shift,cutoff = row[2:]
                _number(eta,'symmetry eta',nonnegative=True)
                _number(shift,'symmetry radial shift')
                _number(cutoff,'symmetry cutoff',positive=True)
                functions.append((2,label,float(eta),float(shift),float(cutoff)))
            else:
                if len(row) not in (7,8):
                    raise ValueError('angular functions require two neighbor types, eta, lambda, zeta, cutoff and optional shift')
                first,second = sorted(map(particle_type,row[1:3]))
                labels.update((first,second))
                eta,lam,zeta,cutoff = row[3:7]
                shift = row[7] if len(row) == 8 else 0.
                _number(eta,'symmetry eta',nonnegative=True)
                _number(lam,'symmetry lambda')
                _number(zeta,'symmetry zeta',positive=True)
                _number(cutoff,'symmetry cutoff',positive=True)
                _number(shift,'symmetry radial shift')
                if lam not in (-1.,1.) or zeta < 1.:
                    raise ValueError('angular symmetry functions require lambda +/-1 and zeta at least one')
                functions.append((kind,first,second,float(eta),float(lam),float(zeta),float(cutoff),float(shift)))
        if not functions:
            raise ValueError('neural networks require at least one symmetry function')
        networks = {}
        for row in self.networks:
            if len(row) != 2:
                raise ValueError('a network requires a particle type and dense layers')
            label = particle_type(row[0])
            if label in networks:
                raise ValueError('duplicate neural-network particle type')
            width,layers = len(functions),[]
            for layer in row[1]:
                if len(layer) != 2:
                    raise ValueError('neural layers require weights and biases')
                weights,biases = tuple(tuple(r) for r in layer[0]),tuple(layer[1])
                if not weights or len(weights) != len(biases) or any(len(r) != width for r in weights):
                    raise ValueError('neural layer weights and biases have inconsistent dimensions')
                for v in (*biases,*(v for r in weights for v in r)):
                    _number(v,'neural weight/bias')
                layers.append((tuple(tuple(map(float,r)) for r in weights),tuple(map(float,biases))))
                width = len(weights)
            if not layers or width != 1:
                raise ValueError('each atomic network must have one linear output')
            networks[label] = tuple(layers)
        if not networks or labels-set(networks):
            raise ValueError('neural networks must cover all descriptor neighbor types')
        for name,default in (('centers',0.),('scales',1.)):
            values = tuple(getattr(self,name))
            if not values:
                values = (default,)*len(functions)
            if len(values) != len(functions):
                raise ValueError('neural normalization must match the descriptor count')
            for v in values:
                _number(v,'neural '+name,positive=name == 'scales')
            object.__setattr__(self,name,tuple(map(float,values)))
        _number(self.energy_scale,'neural energy scale',positive=True)
        offsets = {}
        for row in self.energy_offsets:
            if len(row) != 2:
                raise ValueError('neural energy offsets require type/value rows')
            label = particle_type(row[0])
            if label not in networks or label in offsets:
                raise ValueError('duplicate or unknown neural energy-offset type')
            _number(row[1],'neural energy offset')
            offsets[label] = float(row[1])
        object.__setattr__(self,'symmetry_functions',tuple(functions))
        object.__setattr__(self,'networks',tuple(sorted(networks.items())))
        object.__setattr__(self,'energy_offsets',tuple(sorted(offsets.items())))
        object.__setattr__(self,'_networks',networks)
        object.__setattr__(self,'_offsets',offsets)
        object.__setattr__(self,'cutoff',max(row[4] if row[0] == 2 else row[6] for row in functions))

    @classmethod
    def from_file(cls,path):
        try:
            data = json.loads(Path(path).read_text())
        except (OSError,ValueError) as exc:
            raise ValueError('cannot read neural-network JSON model: '+str(exc)) from exc
        if not isinstance(data,dict) or type(data.get('version')) is not int or data.pop('version') != 1:
            raise ValueError('neural-network model requires version 1')
        try:
            return cls(**data)
        except (TypeError,ValueError,IndexError) as exc:
            raise ValueError('invalid neural-network model: '+str(exc)) from exc

    def _graph(self,state,derivatives):
        if set(state.types)-self._networks.keys():
            raise ValueError('neural network is missing a particle type')
        tape,leaves,neighbors = [],[],[[] for _ in state.ids]
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if squared == 0:
                raise ValueError('neural-network particle centers overlap')
            coordinates = tuple(Scalar(float(d),tape) for d in delta) if derivatives else tuple(map(float,delta))
            radius = sqrt(dot(coordinates,coordinates))
            leaves.append((i,j,delta,coordinates))
            neighbors[i].append((j,tuple(-d for d in coordinates),radius))
            neighbors[j].append((i,coordinates,radius))
        atomic,descriptors = [],[]
        for label,local in zip(state.types,neighbors):
            features = [_feature(row,local,state.types) for row in self.symmetry_functions]
            descriptors.append(tuple(map(value,features)))
            values = [(v-center)/scale for v,center,scale in zip(features,self.centers,self.scales)]
            layers = self._networks[label]
            for index,(weights,biases) in enumerate(layers):
                values = [bias+sum(w*x for w,x in zip(row,values)) for row,bias in zip(weights,biases)]
                if index != len(layers)-1:
                    values = [_tanh(x) for x in values]
            atomic.append(self.energy_scale*values[0]+self._offsets.get(label,0.))
        if any(not isfinite(value(v)) for v in atomic):
            raise ValueError('neural atomic energy exceeds the finite range')
        return atomic,leaves,tuple(descriptors)

    def symmetry_values(self,state):
        """Return unscaled descriptor rows in the declared function order."""
        return self._graph(state,False)[2]

    def atomic_energies(self,state):
        """Return the same per-site energy decomposition used in evaluate."""
        return tuple(map(value,self._graph(state,False)[0]))

    def _evaluate(self,state,tally):
        atomic,leaves,_ = self._graph(state,True)
        reverse(sum(atomic))
        forces = [[0.,0.,0.] for _ in state.ids]
        lower = [0.,0.,0.] if tally is not None else None
        for i,j,delta,coordinates in leaves:
            force = tuple(-d.gradient for d in coordinates)
            for a in range(3):
                forces[i][a] += force[a]
                forces[j][a] -= force[a]
            if tally is not None:
                _add_outer(tally,delta,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += delta[a]*force[b]
        if any(not isfinite(v) for row in forces for v in row):
            raise ValueError('neural forces exceed the finite range')
        return Evaluation(fsum(value(v) for v in atomic),tuple(map(tuple,forces)),
                          virial_lower=tuple(lower) if lower is not None else None)
