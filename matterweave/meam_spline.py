"""Native spline MEAM with species-dependent angular density and analytic forces."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path

from .core import Evaluation, particle_type
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer


class _Spline:
    """Clamped cubic spline on arbitrary increasing knots; linear extrapolation."""

    def __init__(self,spec):
        if len(spec) != 4:
            raise ValueError('spline specification requires x knots, y knots and two endpoint slopes')
        x,y,d0,d1 = spec
        x,y = tuple(map(float,x)),tuple(map(float,y))
        if len(x) < 2 or len(x) != len(y) or not all(map(isfinite,x+y+(d0,d1))):
            raise ValueError('spline requires matching finite knots and endpoint slopes')
        if any(b <= a for a,b in zip(x,x[1:])):
            raise ValueError('spline knot coordinates must increase strictly')
        self.spec = (x,y,float(d0),float(d1))
        n = len(x)
        h = [b-a for a,b in zip(x,x[1:])]
        chord = [(b-a)/width for a,b,width in zip(y,y[1:],h)]
        diagonal = [2*h[0]]+[2*(h[i-1]+h[i]) for i in range(1,n-1)]+[2*h[-1]]
        rhs = [6*(chord[0]-d0)]+[6*(chord[i]-chord[i-1]) for i in range(1,n-1)]+[6*(d1-chord[-1])]
        for i in range(1,n):
            ratio = h[i-1]/diagonal[i-1]
            diagonal[i] -= ratio*h[i-1]
            rhs[i] -= ratio*rhs[i-1]
        second = [0.]*n
        second[-1] = rhs[-1]/diagonal[-1]
        for i in range(n-2,-1,-1):
            second[i] = (rhs[i]-h[i]*second[i+1])/diagonal[i]
        if not all(map(isfinite,second)):
            raise ValueError('spline curvature exceeds the finite range')
        self.second = tuple(second)

    def at(self,value):
        x,y,d0,d1 = self.spec
        if value <= x[0]:
            return y[0]+d0*(value-x[0]),d0
        if value >= x[-1]:
            return y[-1]+d1*(value-x[-1]),d1
        i = bisect_right(x,value)-1
        h = x[i+1]-x[i]
        a = (x[i+1]-value)/h
        b = 1-a
        lo,hi = self.second[i:i+2]
        energy = a*y[i]+b*y[i+1]+h*h/6*((a*a*a-a)*lo+(b*b*b-b)*hi)
        derivative = (y[i+1]-y[i])/h+h/6*((3*b*b-1)*hi-(3*a*a-1)*lo)
        return energy,derivative


@dataclass(frozen=True)
class SplineMEAM(_VirialPotential):
    """E=sum(phi_ij)+sum(U_i(n_i)-U_i(0)); n has pair and angular terms.

    Each spline is (x_knots,y_knots,left_slope,right_slope). pair and angular
    use upper-triangular order (0,0),(0,1),...,(1,1),(1,2),... . Radial and
    density functions belong to the neighbor species, embedding to the center.
    """

    elements: tuple
    pair: tuple
    density: tuple
    embedding: tuple
    radial: tuple
    angular: tuple
    type_elements: tuple = ()

    def __post_init__(self):
        elements = tuple(self.elements)
        if not elements or any(not isinstance(e,str) or not e for e in elements) or len(set(elements)) != len(elements):
            raise ValueError('spline MEAM requires distinct nonempty element names')
        n = len(elements)
        for name in ('pair','density','embedding','radial','angular'):
            curves = tuple(_Spline(row) for row in getattr(self,name))
            if len(curves) != (n*(n+1)//2 if name in ('pair','angular') else n):
                raise ValueError('spline MEAM needs all element functions and symmetric pair/angular functions')
            object.__setattr__(self,name,tuple(c.spec for c in curves))
            object.__setattr__(self,'_'+name,curves)
        cutoff = max(s.spec[0][-1] for name in ('_pair','_density','_radial') for s in getattr(self,name))
        if not isfinite(cutoff) or cutoff <= 0:
            raise ValueError('spline MEAM requires a positive finite radial cutoff')
        mapping = tuple(self.type_elements) or tuple(enumerate(elements,1))
        labels,normalized = {},[]
        for label,element in mapping:
            label = particle_type(label)
            if element == 'NULL':
                element = None
            if label in labels or (element is not None and element not in elements):
                raise ValueError('spline MEAM requires distinct type mappings to file elements or NULL')
            labels[label] = None if element is None else elements.index(element)
            normalized.append((label,element))
        if not any(value is not None for value in labels.values()):
            raise ValueError('spline MEAM requires at least one included element mapping')
        object.__setattr__(self,'elements',elements)
        object.__setattr__(self,'type_elements',tuple(normalized))
        object.__setattr__(self,'_labels',labels)
        object.__setattr__(self,'cutoff',cutoff)
        object.__setattr__(self,'_zero',tuple(s.at(0.)[0] for s in self._embedding))

    @classmethod
    def from_file(cls,path,*,element=None,type_elements=()):
        lines = Path(path).read_text(encoding='ascii').splitlines()
        if not lines:
            raise ValueError('empty spline MEAM file')
        records = [line.split('#',1)[0].strip() for line in lines[1:]]
        records = iter(line for line in records if line)
        try:
            first = next(records)
            modern = first.split()[0] == 'meam/spline'
            if modern:
                names = first.split()
                if len(names) < 3 or int(names[1]) != len(names)-2:
                    raise ValueError('spline MEAM header must list its elements')
                if element is not None:
                    raise ValueError('multicomponent spline files use file element names, not element')
                elements = tuple(names[2:])
                pending = None
            else:
                elements = (element or 'X',)
                pending = first
            def read_spline():
                nonlocal pending
                if modern:
                    if next(records) != 'spline3eq':
                        raise ValueError('unsupported spline MEAM spline format')
                    count = int(next(records))
                else:
                    count = int(pending if pending is not None else next(records))
                    pending = None
                if count < 2:
                    raise ValueError('a cubic spline requires at least two knots')
                slopes = tuple(float(v.replace('D','e').replace('d','e')) for v in next(records).split())
                if len(slopes) != 2:
                    raise ValueError('spline MEAM needs two endpoint slopes')
                if not modern:
                    next(records)  # Historical flags are descriptive; slopes define the boundary.
                x,y = [],[]
                for _ in range(count):
                    row = tuple(float(v.replace('D','e').replace('d','e')) for v in next(records).split())
                    if len(row) != 3 or not all(map(isfinite,row)):
                        raise ValueError('spline MEAM knots require three finite columns')
                    x.append(row[0])
                    y.append(row[1])  # The supplied curvature column is recomputed from slopes.
                return (tuple(x),tuple(y),*slopes)
            n = len(elements)
            pair = tuple([read_spline() for _ in range(n*(n+1)//2)])
            density = tuple([read_spline() for _ in elements])
            embedding = tuple([read_spline() for _ in elements])
            radial = tuple([read_spline() for _ in elements])
            angular = tuple([read_spline() for _ in range(n*(n+1)//2)])
            if next(records,None) is not None:
                raise ValueError('unexpected data after spline MEAM functions')
        except StopIteration as exc:
            raise ValueError('incomplete spline MEAM file') from exc
        return cls(elements,pair,density,embedding,radial,angular,type_elements=type_elements)

    def _index(self,a,b):
        lo,hi = min(a,b),max(a,b)
        n = len(self.elements)
        return lo*n-lo*(lo-1)//2+hi-lo

    def _evaluate(self,state,tally):
        try:
            types = [self._labels[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('particle type has no spline MEAM element mapping') from exc
        n = len(state.ids)
        centers = getattr(state,'_meam_centers',n)
        owners = getattr(state,'_meam_owners',None)
        neighbors = [[] for _ in range(n)]
        rho,derivatives = [0.]*n,[0.]*n
        pairs = []
        candidates = state._meam_pairs if owners is not None else neighbor_pairs(state,self.cutoff)
        for i,j,delta,squared in candidates:
            a,b = types[i],types[j]
            if a is None or b is None:
                continue
            if squared == 0:
                raise ValueError('spline MEAM particles overlap')
            r = sqrt(squared)
            rhoi,drhoi = self._density[a].at(r)
            rhoj,drhoj = self._density[b].at(r)
            fi,dfi = self._radial[a].at(r)
            fj,dfj = self._radial[b].at(r)
            rho[i] += rhoj
            rho[j] += rhoi
            neighbors[i].append((j,r,tuple(-d/r for d in delta),fj,dfj))
            neighbors[j].append((i,r,tuple(d/r for d in delta),fi,dfi))
            value,slope = self._pair[self._index(a,b)].at(r)
            weight = 1. if j<centers else .5
            pairs.append((i,j,delta,r,drhoi,drhoj,weight*value,weight*slope))
        energy,forces = 0.,[[0.,0.,0.] for _ in range(n)]
        for i,adjacent in enumerate(neighbors[:centers]):
            if types[i] is None:
                continue
            triples = []
            value = rho[i]
            for q,(j,rj,ej,fj,dfj) in enumerate(adjacent):
                for k,rk,ek,fk,dfk in adjacent[:q]:
                    cosine = sum(a*b for a,b in zip(ej,ek))
                    g,dg = self._angular[self._index(types[j],types[k])].at(cosine)
                    value += fj*fk*g
                    triples.append((j,k,rj,rk,ej,ek,fj,dfj,fk,dfk,cosine,g,dg))
            embedding,du = self._embedding[types[i]].at(value)
            energy += embedding-self._zero[types[i]]
            derivatives[i] = du
            for j,k,rj,rk,ej,ek,fj,dfj,fk,dfk,cosine,g,dg in triples:
                prefactor = du*fj*fk*dg
                radial_j = -du*g*fk*dfj+prefactor*cosine/rj
                radial_k = -du*g*fj*dfk+prefactor*cosine/rk
                force_j = tuple(a*radial_j-b*prefactor/rj for a,b in zip(ej,ek))
                force_k = tuple(b*radial_k-a*prefactor/rk for a,b in zip(ej,ek))
                if owners is None:
                    for axis in range(3):
                        forces[j][axis] += force_j[axis]
                        forces[k][axis] += force_k[axis]
                        forces[i][axis] -= force_j[axis]+force_k[axis]
                else:
                    for neighbor,addition in ((j,force_j),(k,force_k)):
                        a,b=owners[i],owners[neighbor]
                        if a!=b:
                            for axis in range(3):
                                forces[b][axis]+=addition[axis];forces[a][axis]-=addition[axis]
                if tally is not None:
                    _add_outer(tally,tuple(rj*x for x in ej),force_j)
                    _add_outer(tally,tuple(rk*x for x in ek),force_k)
        for i,j,delta,r,drhoi,drhoj,value,slope in pairs:
            energy += value
            radial = -(derivatives[i]*drhoj+derivatives[j]*drhoi+slope)/r
            addition = tuple(radial*d for d in delta)
            a,b = (i,j) if owners is None else (owners[i],owners[j])
            if a!=b:
                for axis,v in enumerate(addition):
                    forces[a][axis] += v
                    forces[b][axis] -= v
            if tally is not None:
                _add_outer(tally,delta,addition)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):
            raise ValueError('spline MEAM energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))
