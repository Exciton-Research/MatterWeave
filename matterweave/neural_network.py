"""Atomic symmetry functions and dense neural energies with analytic forces."""

from dataclasses import dataclass,field
from itertools import combinations
import json
from math import acos,cos,exp as math_exp,fsum,isfinite,log1p,pi,sin,tanh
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


_ACTIVATIONS = ('linear','tanh','sigmoid','softplus','relu','gaussian','cosine',
                'reverse_sigmoid','negative_exp','square')
_CUTOFFS = ('hard','cosine','tanh','tanh_normalized','exponential','poly1','poly2','poly3','poly4')
_COMPACT = ('p1','p2','p3','p4','p1a','p2a','p3a','p4a','e')


def _activate(x,kind):
    if kind == 'linear':
        return x
    if kind == 'tanh':
        return _tanh(x)
    v = value(x)
    if not isfinite(v):
        raise ValueError('neural-network activation exceeds the finite range')
    if kind in ('sigmoid','reverse_sigmoid'):
        t = (1. if v > 35. else 0. if v < -35. else 1/(1+math_exp(-v)))
        result,derivative = (t,t*(1-t)) if kind == 'sigmoid' else (1-t,-t*(1-t))
    elif kind == 'softplus':
        result = v if v > 35. else 0. if v < -35. else log1p(math_exp(v))
        derivative = 1. if v > 35. else 0. if v < -35. else 1/(1+math_exp(-v))
    elif kind == 'relu':
        result,derivative = (v,1.) if v > 0 else (0.,0.)
    elif kind == 'gaussian':
        result = math_exp(-.5*v*v)
        derivative = -v*result
    elif kind == 'cosine':
        result,derivative = cos(v),-sin(v)
    elif kind == 'negative_exp':
        result = math_exp(-v)
        derivative = -result
    else:
        result,derivative = v*v,2*v
    return x.unary(result,derivative) if isinstance(x,Scalar) else result


def _cutoff(r,cutoff,kind,alpha):
    if value(r) >= cutoff:
        return 0.
    if kind == 'hard':
        return 1.
    if kind == 'cosine':
        return switch(r,alpha*cutoff,cutoff)
    if kind in ('tanh','tanh_normalized'):
        t = _tanh(1-r/cutoff)**3
        return t if kind == 'tanh' else t/(tanh(1.)**3)
    if value(r) <= alpha*cutoff:
        return 1.
    x = (r-alpha*cutoff)/(cutoff-alpha*cutoff)
    if value(x) >= 1.:
        return 0.
    if kind == 'exponential':
        return exp(1-1/(1-x*x))
    if kind == 'poly1':
        return 1+x*x*(2*x-3)
    if kind == 'poly2':
        return 1+x**3*((15-6*x)*x-10)
    if kind == 'poly3':
        return 1+x**4*(x*(x*(20*x-70)+84)-35)
    return 1+x**5*(x*(x*((315-70*x)*x-540)+420)-126)


def _compact(x,left,right,subtype):
    if value(x) <= left or value(x) >= right:
        return 0.
    t = (2*x-left-right)/(right-left)
    t = -t if value(t) < 0 else t
    if subtype.endswith('a'):
        t = (2-t)*t
    return _cutoff(t,1.,'exponential' if subtype == 'e' else 'poly'+subtype[1],0.)


def _compact_feature(row,neighbors,types):
    kind = row[0]
    if kind == 20:
        _,label,left,right,subtype = row
        return sum(_compact(r,left,right,subtype) for j,_,r in neighbors if types[j] == label)
    _,first,second,left,right,angle_left,angle_right,subtype = row
    result = 0.
    for (j,a,r),(k,b,s) in combinations(neighbors,2):
        if (tuple(sorted((types[j],types[k]))) != (first,second)
                or not left < value(r) < right or not left < value(s) < right):
            continue
        cosine = dot(a,b)/(r*s)
        # The n2p2 compact descriptors explicitly omit collinear triplets.
        if not -1. < value(cosine) < 1.:
            continue
        theta = acos(value(cosine))
        angle = cosine.unary(theta,-1/(1-value(cosine)**2)**.5) if isinstance(cosine,Scalar) else theta
        # Asymmetry modifies only the radial core in the source model.
        angular = _compact(angle,angle_left*pi/180,angle_right*pi/180,subtype.rstrip('a'))
        radial = _compact(r,left,right,subtype)*_compact(s,left,right,subtype)
        if kind == 21:
            difference = tuple(x-y for x,y in zip(a,b))
            squared = dot(difference,difference)
            if value(squared) <= max(0.,left)**2 or value(squared) >= right*right:
                continue
            radial *= _compact(sqrt(squared),left,right,subtype)
        result += radial*angular
    return result


def _feature(row,neighbors,types,cutoff_function='cosine',cutoff_alpha=0.):
    fc = lambda r,rc:_cutoff(r,rc,cutoff_function,cutoff_alpha)
    kind = row[0]
    if kind in (20,21,22):
        return _compact_feature(row,neighbors,types)
    if kind == 2:
        _,label,eta,shift,cutoff = row
        return sum(exp(-eta*(r-shift)**2)*fc(r,cutoff)
                   for j,_,r in neighbors if types[j] == label and value(r) < cutoff)
    _,first,second,eta,lam,zeta,cutoff,shift = row
    result = 0.
    for (j,left,r),(k,right,s) in combinations(neighbors,2):
        if (tuple(sorted((types[j],types[k]))) != (first,second)
                or value(r) >= cutoff or value(s) >= cutoff):
            continue
        cosine = clamp(dot(left,right)/(r*s),-1.,1.)
        radial = (r-shift)**2+(s-shift)**2
        cut = fc(r,cutoff)*fc(s,cutoff)
        if kind == 3:
            difference = tuple(a-b for a,b in zip(left,right))
            squared = dot(difference,difference)
            if value(squared) >= cutoff*cutoff:
                continue
            distance = sqrt(squared)
            radial += (distance-shift)**2
            cut = cut*fc(distance,cutoff)
        result += (2**(1-zeta))*(1+lam*cosine)**zeta*exp(-eta*radial)*cut
    return result


@dataclass(frozen=True)
class NeuralNetworkPotential(_VirialPotential):
    """Behler radial/narrow/wide angular descriptors with typed dense networks.

    Functions use numeric types 2,3,9,20,21,22. A network row is (particle_type,
    layers), where each layer is (output-by-input weights, biases).
    Defaults are tanh hidden layers and one linear output. Typed activation
    rows can explicitly select other supported layer functions.
    """

    symmetry_functions: tuple
    networks: tuple
    centers: tuple = ()
    scales: tuple = ()
    energy_scale: float = 1.
    energy_offsets: tuple = ()
    activations: tuple = ()
    cutoff_function: str = 'cosine'
    cutoff_alpha: float = 0.
    excluded_types: tuple = ()
    cutoff: float = field(init=False)
    _networks: object = field(init=False,repr=False,compare=False)
    _offsets: object = field(init=False,repr=False,compare=False)
    _activations: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if self.cutoff_function not in _CUTOFFS:
            raise ValueError('unknown neural descriptor cutoff function')
        _number(self.cutoff_alpha,'neural cutoff alpha',nonnegative=True)
        if self.cutoff_alpha >= 1:
            raise ValueError('neural cutoff alpha must be less than one')
        functions,labels = [],set()
        for spec in self.symmetry_functions:
            row = tuple(spec)
            if not row or type(row[0]) is not int or row[0] not in (2,3,9,20,21,22):
                raise ValueError('neural symmetry functions require type 2, 3, 9, 20, 21 or 22')
            kind = row[0]
            if kind in (20,21,22):
                expected = 5 if kind == 20 else 8
                if len(row) != expected:
                    raise ValueError('compact functions require neighbor types, radial/angle bounds and subtype')
                neighbors = (particle_type(row[1]),) if kind == 20 else tuple(sorted(map(particle_type,row[1:3])))
                labels.update(neighbors)
                bounds,subtype = row[1+len(neighbors):-1],row[-1]
                left,right = bounds[:2]
                for v in bounds:
                    _number(v,'compact symmetry boundary')
                if left >= right or right <= 0 or subtype not in _COMPACT:
                    raise ValueError('compact functions require increasing radial bounds, positive cutoff and valid subtype')
                if kind != 20:
                    al,ar = bounds[2:]
                    center = (al+ar)/2
                    if al >= ar or ar-al > 360 or (al < 0 and center != 0) or (ar > 180 and center != 180):
                        raise ValueError('compact angular bounds must fit [0,180] or center on 0/180 degrees')
                functions.append((kind,*neighbors,*map(float,bounds),subtype))
            elif kind == 2:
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
                raise ValueError('each atomic network must have one output')
            networks[label] = tuple(layers)
        if not networks or labels-set(networks):
            raise ValueError('neural networks must cover all descriptor neighbor types')
        excluded = tuple(map(particle_type,self.excluded_types))
        if len(set(excluded)) != len(excluded) or set(excluded) & set(networks):
            raise ValueError('neural excluded types must be distinct and have no atomic network')
        object.__setattr__(self,'excluded_types',tuple(sorted(excluded)))
        activations = {t:('tanh',)*(len(layers)-1)+('linear',) for t,layers in networks.items()}
        supplied = {}
        for row in self.activations:
            if len(row) != 2:
                raise ValueError('neural activations require particle-type/layer-name rows')
            label = particle_type(row[0])
            names = tuple(row[1])
            if label not in networks or label in supplied or len(names) != len(networks[label]):
                raise ValueError('neural activation types and layer counts must match networks')
            if any(name not in _ACTIVATIONS for name in names):
                raise ValueError('unknown neural-network layer activation')
            supplied[label] = names
            activations[label] = names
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
        object.__setattr__(self,'activations',tuple(sorted(supplied.items())))
        object.__setattr__(self,'_activations',activations)
        object.__setattr__(self,'cutoff',max(row[3] if row[0] == 20 else row[4] if row[0] in (2,21,22) else row[6]
                                           for row in functions))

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

    @classmethod
    def from_n2p2(cls,path,*,type_elements=(),cflength=1.,cfenergy=1.):
        """Import supported short-range n2p2 settings, statistics and weights."""
        from .n2p2 import read_n2p2
        try:
            return cls(**read_n2p2(path,type_elements=type_elements,cflength=cflength,cfenergy=cfenergy))
        except (OSError,TypeError,ValueError,IndexError,KeyError,OverflowError) as exc:
            raise ValueError('invalid n2p2 model: '+str(exc)) from exc

    def _graph(self,state,derivatives):
        if set(state.types)-self._networks.keys()-set(self.excluded_types):
            raise ValueError('neural network is missing a particle type')
        tape,leaves,neighbors = [],[],[[] for _ in state.ids]
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if state.types[i] in self.excluded_types or state.types[j] in self.excluded_types:
                continue
            if squared == 0:
                raise ValueError('neural-network particle centers overlap')
            coordinates = tuple(Scalar(float(d),tape) for d in delta) if derivatives else tuple(map(float,delta))
            radius = sqrt(dot(coordinates,coordinates))
            leaves.append((i,j,delta,coordinates))
            neighbors[i].append((j,tuple(-d for d in coordinates),radius))
            neighbors[j].append((i,coordinates,radius))
        atomic,descriptors = [],[]
        for label,local in zip(state.types,neighbors):
            if label in self.excluded_types:
                atomic.append(0.)
                descriptors.append((0.,)*len(self.symmetry_functions))
                continue
            features = [_feature(row,local,state.types,self.cutoff_function,self.cutoff_alpha) for row in self.symmetry_functions]
            descriptors.append(tuple(map(value,features)))
            values = [(v-center)/scale for v,center,scale in zip(features,self.centers,self.scales)]
            layers = self._networks[label]
            for index,(weights,biases) in enumerate(layers):
                values = [bias+sum(w*x for w,x in zip(row,values)) for row,bias in zip(weights,biases)]
                values = [_activate(x,self._activations[label][index]) for x in values]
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
            if i != j:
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
