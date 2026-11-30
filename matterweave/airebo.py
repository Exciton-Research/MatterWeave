"""Native adaptive reactive hydrocarbons: AIREBO, Morse and bond-centric fits."""

from dataclasses import dataclass
from math import exp as real_exp,isfinite,sqrt as real_sqrt

from .differentiation import Scalar,clamp,cross,dot,exp,sqrt,switch,value
from .neighbors import neighbor_pairs
from .pressure import _add_outer
from .rebo import REBO,_Environment,_finite,_nested,_read_file
from .rebo_splines import _Hermite


class _AdaptiveEnvironment(_Environment):
    def __init__(self,state,labels,parameters,cutoff):
        p = parameters
        radial = max(p.p('rcmax',a,b) for a,b in ((0,0),(0,1),(1,1)))
        super().__init__(state,labels,p,radial)
        self.long_pairs = []
        self.connections = {}
        self.direct_energy = 0.
        self.direct_forces = [[0.,0.,0.] for _ in state.ids]
        self.direct_virial = [0.]*6
        if not p.lj:
            return
        for i,j,delta,squared in self._long_candidates(state,cutoff):
            pair_weight = self._pair_weight(i,j)
            if not pair_weight:
                continue
            a,b = labels[i],labels[j]
            if a is None or b is None or squared >= (p.cutoff_scale*p.p('sigma',a,b))**2:
                continue
            if squared == 0.:
                raise ValueError('AIREBO does not allow overlapping included atoms')
            distance = real_sqrt(squared)
            connection = self.connection(i,j,delta,distance)
            if value(connection) == 1.:
                continue
            if distance >= p.p('rcLJmax',a,b) and not isinstance(connection,Scalar):
                radial_energy,derivative = self.radial_pair(distance,a,b)
                coefficient = pair_weight*(1.-connection)
                self.direct_energy += coefficient*radial_energy
                force = tuple(-coefficient*derivative*x/distance for x in delta)
                self._add_pair_force(i,j,force)
                _add_outer(self.direct_virial,delta,force)
                continue
            if (i,j) not in self.vectors:
                vector = tuple(Scalar(x,self.tape) for x in delta)
                r = sqrt(dot(vector,vector))
                self.leaves.append((i,j,delta,vector))
                self.vectors[i,j],self.vectors[j,i] = vector,tuple(-x for x in vector)
                self.radii[i,j] = self.radii[j,i] = r
                self.weights[i,j] = self.weights[j,i] = 0.
            self.long_pairs.append((i,j))
            self.connections[i,j] = connection

    def _pair_weight(self,i,j):
        return 1.

    def _long_candidates(self,state,cutoff):
        return neighbor_pairs(state,cutoff)

    def _add_pair_force(self,i,j,force):
        for axis in range(3):
            self.direct_forces[i][axis] += force[axis]
            self.direct_forces[j][axis] -= force[axis]

    def _coherent(self,i,j,path,expected=None):
        expected = self.vectors[i,j] if expected is None else expected
        return all(abs(sum(value(self.vectors[a,b][axis]) for a,b in path)-value(expected[axis])) < 1e-8
                   for axis in range(3))

    def connection(self,i,j,expected=None,distance=None):
        best = self.weights.get((i,j),0.)
        distance = value(self.radii[i,j]) if distance is None else distance
        if distance >= 3.*max(self.p.p('rcmax',a,b) for a,b in ((0,0),(0,1),(1,1))):
            return best
        if value(best) == 1.:
            return best
        for k in self.neighbors[i]:
            if k == j:
                continue
            first = self.weights[i,k]
            if value(first) <= value(best):
                continue
            if j in self.neighbors[k]:
                candidate = first*self.weights[k,j]
                if value(candidate) > value(best) and self._coherent(i,j,((i,k),(k,j)),expected):
                    best = candidate
                    if value(best) == 1.:
                        return best
            for m in self.neighbors[k]:
                if m == i or m == j:
                    continue
                middle = first*self.weights[k,m]
                if value(middle) <= value(best) or j not in self.neighbors[m]:
                    continue
                candidate = middle*self.weights[m,j]
                if value(candidate) > value(best) and self._coherent(i,j,((i,k),(k,m),(m,j)),expected):
                    best = candidate
                    if value(best) == 1.:
                        return best
        return best

    def radial_pair(self,r,a,b):
        p = self.p
        if p.morse:
            x = real_exp(-p.p('alphaM',a,b)*(r-p.p('reqM',a,b)))
            radial = p.p('epsilonM',a,b)*x*(x-2.)
            derivative = 2.*p.p('epsilonM',a,b)*p.p('alphaM',a,b)*x*(1.-x)
        else:
            sixth = (p.p('sigma',a,b)/r)**6
            radial = 4.*p.p('epsilon',a,b)*sixth*(sixth-1.)
            derivative = 24.*p.p('epsilon',a,b)*sixth*(1.-2.*sixth)/r
        lo,hi = p.cutoff_min*p.p('sigma',a,b),p.cutoff_scale*p.p('sigma',a,b)
        t = (r-lo)/(hi-lo)
        if t <= 0.:
            return radial,derivative
        if t >= 1.:
            return 0.,0.
        fc,dfc = 1.-t*t*(3.-2.*t),6.*(t*t-t)/(hi-lo)
        return radial*fc,derivative*fc+radial*dfc

    def add_direct(self,forces,tally):
        for force,extra in zip(forces,self.direct_forces):
            for axis in range(3):
                force[axis] += extra[axis]
        if tally is not None:
            for k,x in enumerate(self.direct_virial):
                tally[k] += x

    def long_energy(self,pairs=None):
        total = 0.
        p = self.p
        for i,j in self.long_pairs if pairs is None else pairs:
            a,b = self.labels[i],self.labels[j]
            r = self.radii[i,j]
            connectivity = 1.-self.connections[i,j]
            if value(connectivity) == 0.:
                continue
            if p.morse:
                exponential = exp(-p.p('alphaM',a,b)*(r-p.p('reqM',a,b)))
                radial = p.p('epsilonM',a,b)*exponential*(exponential-2.)
            else:
                sixth = (p.p('sigma',a,b)/r)**6
                radial = 4.*p.p('epsilon',a,b)*sixth*(sixth-1.)
            radial *= switch(r,p.cutoff_min*p.p('sigma',a,b),p.cutoff_scale*p.p('sigma',a,b),cubic=True)
            inner = switch(r,p.p('rcLJmin',a,b),p.p('rcLJmax',a,b),cubic=True)
            bond_switch = 0.
            if value(inner) > 0.:
                order = self.bond_order(i,j,modified_length=p.p('rcmin',a,b))
                bond_switch = switch(order,p.p('bLJmin',a,b),p.p('bLJmax',a,b),cubic=True)
            total += connectivity*radial*(1.-inner+inner*bond_switch)
        return total

    def torsion_energy(self,pairs=None):
        total = 0.
        p = self.p
        for i,j in self.pairs if pairs is None else pairs:
            if self.labels[i] != 0 or self.labels[j] != 0:
                continue
            vector,r = self.vectors[i,j],self.radii[i,j]
            for k in self.neighbors[i]:
                if k == j:
                    continue
                vi,ri = self.vectors[i,k],self.radii[i,k]
                ci = clamp(dot(vector,vi)/(r*ri),-1.,1.)
                if 1.-value(ci)**2 <= 1e-18:
                    continue
                wi = self.weights[i,k]*(1.-switch(ci,-1.,-.995,cubic=True))
                if value(wi) == 0.:
                    continue
                ni = cross(tuple(-x for x in vector),vi)
                for l in self.neighbors[j]:
                    if l == i or l == k:
                        continue
                    vj,rj = self.vectors[j,l],self.radii[j,l]
                    cj = clamp(-dot(vector,vj)/(r*rj),-1.,1.)
                    if 1.-value(cj)**2 <= 1e-18:
                        continue
                    wj = self.weights[j,l]*(1.-switch(cj,-1.,-.995,cubic=True))
                    if value(wj) == 0.:
                        continue
                    nj = cross(vector,vj)
                    cosine = dot(ni,nj)/sqrt(dot(ni,ni)*dot(nj,nj))
                    key = ('epsilonT_CCCC' if self.labels[k] == self.labels[l] == 0
                           else 'epsilonT_HCCH' if self.labels[k] == self.labels[l] == 1 else 'epsilonT_CCCH')
                    epsilon = p.data[key]
                    torsion = 256.*epsilon/405.*(.5*(1.-cosine))**5-epsilon/10.
                    total += self.weights[i,j]*wi*wj*torsion
        return total

    def energy(self):
        total = super().energy()
        if self.p.lj:
            total += self.long_energy()
        if self.p.torsion:
            total += self.torsion_energy()
        return total+self.direct_energy


@dataclass(frozen=True)
class AIREBO(REBO):
    """AIREBO with screened intermolecular interactions and explicit torsion."""

    cutoff_scale: float = 3.
    lj: bool = True
    torsion: bool = True
    cutoff_min: object = None

    _header = '# AIREBO '
    _rebo_fit = False
    _environment = _AdaptiveEnvironment
    _morse = False
    _bond_centered = False

    def __post_init__(self):
        super().__post_init__()
        scale = _finite(self.cutoff_scale)
        inner = max(0.,scale-.84) if self.cutoff_min is None else _finite(self.cutoff_min)
        if scale <= 0. or not 0. <= inner < scale:
            raise ValueError('AIREBO requires 0 <= cutoff_min < cutoff_scale')
        if type(self.lj) is not bool or type(self.torsion) is not bool:
            raise ValueError('AIREBO lj and torsion switches must be true or false')
        p = self._parameters
        for a,b in ((0,0),(0,1),(1,1)):
            if p.p('rcLJmin',a,b) <= 0. or p.p('rcLJmax',a,b) <= p.p('rcLJmin',a,b):
                raise ValueError('AIREBO inner radial switching intervals must have positive width')
            if p.p('bLJmax',a,b) <= p.p('bLJmin',a,b):
                raise ValueError('AIREBO bond-order switching intervals must have positive width')
            if self._morse and any(p.p(name,a,b) <= 0. for name in ('epsilonM','alphaM','reqM')):
                raise ValueError('AIREBO-M requires positive well depths, decay rates and equilibrium separations')
        if any(p.data[name] < 0. for name in ('epsilonT_CCCC','epsilonT_CCCH','epsilonT_HCCH')):
            raise ValueError('AIREBO torsion amplitudes must be nonnegative')
        p.cutoff_scale,p.cutoff_min,p.lj,p.torsion,p.morse = scale,inner,self.lj,self.torsion,self._morse
        cutoff = max(self.cutoff,max(scale*p.p('sigma',a,b) for a,b in ((0,0),(0,1),(1,1)))) if self.lj else self.cutoff
        if not isfinite(cutoff):
            raise ValueError('AIREBO cutoff exceeds the finite range')
        object.__setattr__(self,'cutoff_scale',scale)
        object.__setattr__(self,'cutoff_min',inner)
        object.__setattr__(self,'cutoff',cutoff)

    @classmethod
    def from_file(cls,path,*,type_elements=(),cutoff_scale=3.,lj=True,torsion=True,cutoff_min=None):
        parameters,angular,domains,remaining = _read_file(path,cls._header,len(cls._extra_names))
        options = dict(type_elements=type_elements,cutoff_scale=cutoff_scale,lj=lj,torsion=torsion,cutoff_min=cutoff_min)
        if cls._bond_centered:
            if not remaining:
                raise ValueError('AIREBO-BC requires its additional half-grid coordination knots')
            raw_count = _finite(remaining[0])
            if raw_count != int(raw_count) or not 0. <= raw_count <= 49. or len(remaining) != 1+3*int(raw_count):
                raise ValueError('invalid AIREBO-BC knot count')
            knots,seen = [0.]*49,set()
            for start in range(1,len(remaining),3):
                a,b,f = map(_finite,remaining[start:start+3])
                if a != int(a) or b != int(b) or not 0. <= a <= 6. or not 0. <= b <= 6. or (a,b) in seen:
                    raise ValueError('AIREBO-BC requires distinct integer knot indices between 0 and 6')
                seen.add((a,b))
                knots[int(a)*7+int(b)] = f
            options['bond_knots'] = tuple(knots)
        elif remaining:
            # Stock AIREBO may read a BC file's shared conventional sections.
            if cls._morse:
                raise ValueError('unexpected values after AIREBO-M coefficient sections')
        return cls(parameters,angular,domains,**options)


@dataclass(frozen=True)
class AIREBOMorse(AIREBO):
    """AIREBO-M with a screened intermolecular Morse interaction."""

    _header = '# AIREBO-M '
    _morse = True
    _extra_names = tuple(name+'_'+pair for name in ('epsilonM','alphaM','reqM') for pair in ('CC','CH','HH'))


@dataclass(frozen=True)
class AIREBOBC(AIREBO):
    """Bond-centric AIREBO with half-integer C-C coordination spline knots."""

    bond_knots: tuple = ()

    _bond_centered = True

    def __post_init__(self):
        super().__post_init__()
        knots = _nested(self.bond_knots)
        if len(knots) != 49 or any(isinstance(x,tuple) for x in knots):
            raise ValueError('AIREBO-BC requires 49 finite half-grid coordination knot values')
        self._parameters.bond_spline = _Hermite((7,7),{(i,j):knots[7*i+j] for i in range(7) for j in range(7)})
        object.__setattr__(self,'bond_knots',knots)
