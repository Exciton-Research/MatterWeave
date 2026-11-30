"""Typed atom-to-plane distance restraints with conservative cell work."""

from dataclasses import dataclass
from math import fsum,hypot,isfinite
from numbers import Integral

from .core import Evaluation,particle_type
from .improper_models import _cross,_dot
from .interactions import _number
from .potentials import _VirialPotential
from .pressure import _add_outer


def _plane_distance(arms):
    a,b,c=arms
    u=tuple(y-x for x,y in zip(a,b));v=tuple(y-x for x,y in zip(a,c))
    ru,rv=hypot(*u),hypot(*v)
    if not min(ru,rv)>0 or not all(map(isfinite,(ru,rv))):
        raise ValueError('distance improper requires three distinct plane sites')
    u=tuple(x/ru for x in u);v=tuple(x/rv for x in v)
    normal=_cross(u,v);s=hypot(*normal)
    if not s:raise ValueError('distance improper requires a defined plane')
    normal=tuple(x/s for x in normal)
    d=-_dot(a,normal)
    tangent=tuple(-x-d*n for x,n in zip(a,normal))
    gb=tuple((x/s)/ru for x in _cross(v,tangent))
    gc=tuple((x/s)/rv for x in _cross(tangent,u))
    ga=tuple(-n-x-y for n,x,y in zip(normal,gb,gc))
    return d,(ga,gb,gc)


class _DistanceImpropers(_VirialPotential):
    def __post_init__(self):
        params={};coefficients=[]
        for row in self.coefficients:
            if len(row)!=3:raise ValueError('distance improper coefficients require type and two parameters')
            label=particle_type(row[0])
            if label in params:raise ValueError('duplicate distance improper coefficient type')
            for v in row[1:]:_number(v,'distance improper coefficient')
            if self.squared_target:
                for v in row[1:]:_number(v,'squared-distance stiffness and target',nonnegative=True)
            values=tuple(map(float,row[1:]));params[label]=values;coefficients.append((label,*values))
        topology=[];seen=set()
        for row in self.impropers:
            if len(row)!=5:raise ValueError('typed distance impropers require four particle IDs followed by a type')
            ids=row[:4];label=particle_type(row[4])
            if any(isinstance(i,bool) or not isinstance(i,Integral) for i in ids) or len(set(ids))!=4:
                raise ValueError('distance improper topology requires four distinct integer particle IDs')
            ids=tuple(map(int,ids));key=(ids[0],*sorted(ids[1:]))
            if key in seen:raise ValueError('duplicate distance improper topology')
            if label not in params:raise ValueError('missing distance improper coefficients')
            seen.add(key);topology.append((*ids,label))
        object.__setattr__(self,'coefficients',tuple(coefficients))
        object.__setattr__(self,'impropers',tuple(topology));object.__setattr__(self,'_params',params)

    def _evaluate(self,state,tally):
        lookup={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        for *ids,label in self.impropers:
            try:i,j,k,l=(lookup[pid] for pid in ids)
            except KeyError as exc:raise ValueError('unknown distance improper particle ID') from exc
            first,second=self._params[label]
            if (not first and self.squared_target) or (not first and not second):continue
            arms=tuple(state.displacement(n,i) for n in (j,k,l))
            d,gradients=_plane_distance(arms)
            if self.squared_target:
                gap=d*d-second;energy=first*gap*gap;slope=4*first*d*gap
            else:
                square=d*d;energy=square*(first+second*square);slope=2*d*(first+2*second*square)
            energies.append(energy)
            for n,arm,gradient in zip((j,k,l),arms,gradients):
                addition=tuple(-slope*g for g in gradient)
                for a,f in enumerate(addition):forces[n][a]+=f;forces[i][a]-=f
                if tally is not None:_add_outer(tally,arm,addition)
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):
            raise ValueError('distance improper energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class DistanceImpropers(_DistanceImpropers):
    """First atom to the plane of the other three: K2*d^2+K4*d^4."""
    impropers: tuple = ()
    coefficients: tuple = ()
    squared_target=False


@dataclass(frozen=True)
class SquaredDistanceImpropers(_DistanceImpropers):
    """First atom to the other three, matching source sqdistharm: K*(d^2-d0sq)^2.

    The target coefficient is the squared distance, not its square root.
    The pinned source uses the first atom as center despite its manual's
    fourth-atom convention. Native rows and data imports preserve source order.
    """
    impropers: tuple = ()
    coefficients: tuple = ()
    squared_target=True
