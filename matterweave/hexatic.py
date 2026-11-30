"""Projected complex bond order for hexagonal and other planar symmetries."""

from dataclasses import dataclass
from heapq import nsmallest
from math import fsum,hypot
from numbers import Integral

from .interactions import _number
from .structure import _edges,_group


@dataclass(frozen=True)
class HexaticOrder:
    ids: tuple
    degree: int
    values: tuple
    neighbor_counts: tuple

    @property
    def rows(self):return tuple((z.real,z.imag) for z in self.values)

    @property
    def magnitudes(self):return tuple(abs(z) for z in self.values)


def _unit_power(phase,degree):
    # Integer squaring preserves exact Cartesian phases, including very
    # large odd powers of -1, and avoids amplitude drift in unit powers.
    value=1.+0.j
    while degree:
        if degree&1:value*=phase;value/=abs(value)
        degree>>=1
        if degree:phase*=phase;phase/=abs(phase)
    return value


def hexatic_order(state,cutoff,*,degree=6,neighbors=6,ids=None,images=False,special_bonds=None,
                  search='auto',max_images=100000,max_pairs=1000000):
    """Average exp(i*degree*theta) using full 3D distances and projected xy angles.

    Bond direction is center minus neighbor, matching source hexorder/atom.
    neighbors=None or zero uses all cutoff neighbors. Empty, insufficient
    and unselected neighborhoods give zero. Degree zero is direction
    independent; other degrees fail on a zero xy projection.
    """
    _number(cutoff,'hexatic cutoff',positive=True);cutoff=float(cutoff)
    if isinstance(degree,bool) or not isinstance(degree,Integral) or not 0<=degree<=2147483647:raise ValueError('hexatic degree must be a nonnegative 32-bit integer')
    degree=int(degree)
    if neighbors is not None:
        if isinstance(neighbors,bool) or not isinstance(neighbors,Integral) or neighbors<0:raise ValueError('hexatic neighbor count must be nonnegative or None')
        neighbors=int(neighbors) or None
    centers=_group(state,ids);stars=[[] for _ in state.ids]
    for i,j,delta,radius in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
        if state.ids[i] in centers:stars[i].append((radius,state.ids[j],delta))
        if state.ids[j] in centers:stars[j].append((radius,state.ids[i],tuple(-v for v in delta)))
    values=[];counts=[]
    for star in stars:
        counts.append(len(star))
        if not star or (neighbors is not None and len(star)<neighbors):values.append(0.j);continue
        selected=nsmallest(neighbors,star) if neighbors is not None else sorted(star);counts[-1]=len(selected);terms=[]
        for _,_,vector in selected:
            if not degree:terms.append(1.+0.j);continue
            radius=hypot(vector[0],vector[1])
            if not radius:raise ValueError('hexatic direction is undefined for a zero xy bond projection')
            phase=complex(vector[0]/radius,vector[1]/radius);phase/=abs(phase);terms.append(_unit_power(phase,degree))
        values.append(complex(fsum(z.real for z in terms)/len(terms),fsum(z.imag for z in terms)/len(terms)))
    return HexaticOrder(tuple(state.ids),degree,tuple(values),tuple(counts))
