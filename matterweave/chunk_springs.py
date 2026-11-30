"""Conservative springs tethering fixed chunks to captured unwrapped mass centers."""

from dataclasses import dataclass
from fractions import Fraction
from math import fsum,isfinite

from .chunk_correlations import ChunkReference,chunk_reference,_sum
from .core import Evaluation
from .interactions import _number
from .mass_means import mass_mean,_ratio
from .mass_rotation import _product
from .potentials import _VirialPotential
from .structure import _positive_integer


def _outer(stiffness,delta,anchor,offset):
    try:return _sum((_product(-stiffness,delta,anchor),_product(-stiffness,delta,offset)))
    except ValueError:
        try:result=float(-Fraction(stiffness)*Fraction(delta)*(Fraction(anchor)+Fraction(offset)))
        except OverflowError as exc:raise ValueError('chunk spring position virial is not representable') from exc
        if not isfinite(result):raise ValueError('chunk spring position virial is not finite')
        return result


@dataclass(frozen=True)
class ChunkSprings(_VirialPotential):
    """U=K*sum(|C-C0|**2)/2 with mass-weighted owner forces.

    Capture fixed groups through from_state. Reference IDs and masses remain
    fixed; extra State owners are permitted and receive no spring force.
    Default external virial is excluded, matching source spring/chunk.
    virial_mode='position' includes full affine work about the fixed origin.
    """
    stiffness: float
    reference: object
    virial_mode: str = 'none'
    max_atoms: int = 1000000
    max_chunks: int = 1000000

    def __post_init__(self):
        _number(self.stiffness,'chunk spring stiffness')
        atom_limit=_positive_integer(self.max_atoms,'max_atoms');chunk_limit=_positive_integer(self.max_chunks,'max_chunks');reference=ChunkReference.from_dict(self.reference,max_atoms=atom_limit,max_chunks=chunk_limit) if isinstance(self.reference,dict) else self.reference
        if not isinstance(reference,ChunkReference):raise ValueError('chunk springs require a captured ChunkReference')
        if len(reference.chunks)>chunk_limit or sum(len(chunk.ids) for chunk in reference.chunks)>atom_limit:raise ValueError('chunk spring reference exceeds its owner or chunk limit')
        if self.virial_mode not in ('none','position'):raise ValueError('chunk spring virial_mode must be none or position')
        object.__setattr__(self,'stiffness',float(self.stiffness));object.__setattr__(self,'reference',reference);object.__setattr__(self,'max_atoms',atom_limit);object.__setattr__(self,'max_chunks',chunk_limit)

    @classmethod
    def from_state(cls,state,assignments,*,stiffness,chunks=None,ids=None,
                     virial_mode='none',max_atoms=1000000,max_chunks=1000000):
        reference=chunk_reference(state,assignments,chunks=chunks,ids=ids,max_atoms=max_atoms,max_chunks=max_chunks)
        return cls(stiffness,reference,virial_mode,max_atoms,max_chunks)

    def _evaluate(self,state,tally):
        lookup={pid:i for i,pid in enumerate(state.ids)};forces=[(0.,)*3]*len(state.ids);energies=[];components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=[[] for pair in components] if tally is not None and self.virial_mode=='position' else None
        for before in self.reference.chunks:
            if not before.ids:continue
            if any(pid not in lookup for pid in before.ids):raise ValueError('chunk spring reference contains missing owner IDs')
            indices=tuple(lookup[pid] for pid in before.ids);masses=tuple(state.masses[i] for i in indices)
            if masses!=before.masses:raise ValueError('chunk spring owner masses changed from the reference')
            if not self.stiffness:continue
            anchor=state.positions[max(indices,key=lambda i:state.masses[i])];offsets=tuple(tuple(v-a for v,a in zip(state.positions[i],anchor)) for i in indices)
            if any(not isfinite(v) for row in offsets for v in row):anchor=(0.,)*3;offsets=tuple(state.positions[i] for i in indices)
            offset=mass_mean(offsets,masses);delta=tuple(_sum((a,-b,c,-d)) for a,b,c,d in zip(anchor,before.anchor,offset,before.offset));energies.extend(_product(.5,self.stiffness,v,v) for v in delta)
            scale=max(masses);normalized=fsum(m/scale for m in masses)
            try:total=fsum(masses)
            except OverflowError:total=None
            denominator=(total,) if total is not None and isfinite(total) else (scale,normalized)
            for i,mass in zip(indices,masses):forces[i]=tuple(_ratio((-self.stiffness,v,mass),denominator) for v in delta)
            if moments is not None:
                for values,(a,b) in zip(moments,components):values.append(_outer(self.stiffness,delta[b],anchor[a],offset[a]))
        lower=None
        if moments is not None:
            values=tuple(_sum(row) for row in moments)
            for k,value in enumerate(values[:6]):tally[k]+=value
            lower=values[6:]
        return Evaluation(_sum(energies),tuple(forces),virial_lower=lower)
