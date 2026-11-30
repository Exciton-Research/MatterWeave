"""Particle-ID displacement moments and velocity correlations on unwrapped states."""

from dataclasses import dataclass,replace
from math import fsum,hypot,isfinite
from numbers import Integral

from .core import vector
from .gyration import _mean
from .structure import _group,_positive_integer


def _indices(state,ids,max_atoms):
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
    if len(indices)>limit:raise ValueError('correlation group exceeds max_atoms')
    return indices


def _weights(masses):
    scale=max(masses,default=1.);total=fsum(m/scale for m in masses)
    return tuple((m/scale)/total for m in masses)


def _finite(rows,message):
    if any(not isfinite(v) for row in rows for v in row):raise ValueError(message)
    return rows


@dataclass(frozen=True)
class Displacements:
    """Primary particle IDs, displacement vectors and their magnitudes."""
    ids: tuple
    vectors: tuple
    magnitudes: tuple

    @property
    def rows(self):
        return tuple((*row,radius) for row,radius in zip(self.vectors,self.magnitudes))


def displacements(state,reference,*,ids=None,remove_com=False,max_atoms=1000000):
    """Unwrapped displacements by particle ID, zero outside the chosen group."""
    if type(remove_com) is not bool:raise ValueError('correlation remove_com must be a boolean')
    indices=_indices(state,ids,max_atoms);lookup={pid:i for i,pid in enumerate(reference.ids)}
    if any(state.ids[i] not in lookup for i in indices):raise ValueError('selected particle has no reference snapshot')
    rows=_finite(tuple(tuple(a-b for a,b in zip(state.positions[i],reference.positions[lookup[state.ids[i]]])) for i in indices),'displacements are not representable')
    if remove_com:
        masses=tuple(state.masses[i] for i in indices)
        if any(state.masses[i]!=reference.masses[lookup[state.ids[i]]] for i in indices):raise ValueError('COM drift removal requires unchanged particle masses')
        drift=_mean(rows,_weights(masses));rows=_finite(tuple(tuple(v-d for v,d in zip(row,drift)) for row in rows),'COM-corrected displacements are not representable')
    selected=dict(zip(indices,rows));output=tuple(selected.get(i,(0.,)*3) for i in range(len(state.ids)));radii=tuple(hypot(*row) for row in output)
    if not all(map(isfinite,radii)):raise ValueError('displacement magnitudes are not representable')
    return Displacements(tuple(state.ids),output,radii)


def _moments(rows):
    count=len(rows);scale=max((abs(v) for row in rows for v in row),default=0.);normalized=tuple(tuple(v/scale for v in row) for row in rows) if scale else rows
    components=tuple(fsum(row[k]*row[k] for row in normalized)/count if count else 0. for k in range(3));second=fsum(components);fourth=fsum(fsum(v*v for v in row)**2 for row in normalized)/count if count else 0.
    return scale,components,second,fourth


def _msd(rows):
    scale,components,second,fourth=_moments(rows);result=tuple((v*scale)*scale for v in (*components,second))
    if not all(map(isfinite,result)):raise ValueError('mean squared displacement is not representable')
    return result


def mean_squared_displacement(state,reference,*,ids=None,remove_com=False,max_atoms=1000000):
    """Unweighted x/y/z and total mean squared displacements in source order."""
    indices=_indices(state,ids,max_atoms);result=displacements(state,reference,ids=ids,remove_com=remove_com,max_atoms=max_atoms)
    return _msd(tuple(result.vectors[i] for i in indices))


def non_gaussian_displacement(state,reference,*,ids=None,remove_com=False,max_atoms=1000000):
    """Mean r^2, mean r^4 and 3*mean(r^4)/(5*mean(r^2)^2)-1.

    Empty or zero-displacement groups return a zero non-Gaussian value.
    The dimensionless ratio is evaluated before restoring length units.
    """
    indices=_indices(state,ids,max_atoms);result=displacements(state,reference,ids=ids,remove_com=remove_com,max_atoms=max_atoms);scale,components,second,fourth=_moments(tuple(result.vectors[i] for i in indices));r2=(second*scale)*scale;r4=(((fourth*scale)*scale)*scale)*scale;parameter=.6*fourth/(second*second)-1 if second else 0.
    if not all(map(isfinite,(r2,r4,parameter))):raise ValueError('non-Gaussian displacement moments are not representable')
    return r2,r4,parameter


def velocity_autocorrelation(state,reference,*,ids=None,remove_com=False,max_atoms=1000000):
    """Unweighted x/y/z and total current/reference velocity correlations."""
    if type(remove_com) is not bool:raise ValueError('correlation remove_com must be a boolean')
    indices=_indices(state,ids,max_atoms);lookup={pid:i for i,pid in enumerate(reference.ids)}
    if any(state.ids[i] not in lookup for i in indices):raise ValueError('selected particle has no reference snapshot')
    current=tuple(state.velocities[i] for i in indices);original=tuple(reference.velocities[lookup[state.ids[i]]] for i in indices)
    if remove_com:
        masses=tuple(state.masses[i] for i in indices)
        if any(state.masses[i]!=reference.masses[lookup[state.ids[i]]] for i in indices):raise ValueError('COM drift removal requires unchanged particle masses')
        weights=_weights(masses);first=_mean(current,weights);second=_mean(original,weights);current=_finite(tuple(tuple(v-c for v,c in zip(row,first)) for row in current),'centered velocities are not representable');original=_finite(tuple(tuple(v-c for v,c in zip(row,second)) for row in original),'centered velocities are not representable')
    first=max((abs(v) for row in current for v in row),default=0.);second=max((abs(v) for row in original for v in row),default=0.);count=len(indices);components=tuple(fsum((a[k]/first)*(b[k]/second) for a,b in zip(current,original))/count if count and first and second else 0. for k in range(3));result=tuple((v*first)*second for v in (*components,fsum(components)))
    if not all(map(isfinite,result)):raise ValueError('velocity correlation is not representable')
    return result


@dataclass(frozen=True)
class DisplacementTracker:
    """Explicit persistent MSD reference, including running-average sample count."""
    ids: tuple
    masses: tuple
    positions: tuple
    remove_com: bool = False
    average: bool = False
    samples: int = 0

    def __post_init__(self):
        ids=tuple(self.ids);masses=tuple(map(float,self.masses));positions=tuple(vector(row) for row in self.positions)
        if any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=len(ids):raise ValueError('displacement reference requires unique integer particle IDs')
        if len(ids)!=len(masses) or len(ids)!=len(positions) or any(not isfinite(m) or m<=0 for m in masses):raise ValueError('displacement reference requires matching positive masses and finite positions')
        if type(self.remove_com) is not bool or type(self.average) is not bool:raise ValueError('displacement reference flags must be boolean')
        if isinstance(self.samples,bool) or not isinstance(self.samples,Integral) or not 0<=self.samples<2**63:raise ValueError('displacement reference sample count is invalid')
        object.__setattr__(self,'ids',tuple(map(int,ids)));object.__setattr__(self,'masses',masses);object.__setattr__(self,'positions',positions);object.__setattr__(self,'samples',int(self.samples))

    @classmethod
    def capture(cls,state,*,ids=None,remove_com=False,average=False,max_atoms=1000000):
        indices=_indices(state,ids,max_atoms);masses=tuple(state.masses[i] for i in indices);positions=tuple(state.positions[i] for i in indices)
        if type(remove_com) is not bool or type(average) is not bool:raise ValueError('displacement reference flags must be boolean')
        if remove_com:
            center=_mean(positions,_weights(masses));positions=tuple(tuple(v-c for v,c in zip(row,center)) for row in positions)
        return cls(tuple(state.ids[i] for i in indices),masses,positions,remove_com,average)

    def sample(self,state):
        lookup={pid:i for i,pid in enumerate(state.ids)}
        if set(self.ids)-set(lookup):raise ValueError('tracked particle is missing from the current state')
        if any(state.masses[lookup[pid]]!=mass for pid,mass in zip(self.ids,self.masses)):raise ValueError('tracked particle mass has changed')
        positions=tuple(state.positions[lookup[pid]] for pid in self.ids)
        if self.remove_com:
            center=_mean(positions,_weights(self.masses));positions=_finite(tuple(tuple(v-c for v,c in zip(row,center)) for row in positions),'centered tracked positions are not representable')
        count=self.samples+1;reference=self.positions
        if self.average:reference=positions if not self.samples else tuple(tuple(a+(b-a)/count for a,b in zip(old,new)) for old,new in zip(reference,positions))
        result=_msd(_finite(tuple(tuple(a-b for a,b in zip(row,origin)) for row,origin in zip(positions,reference)),'tracked displacements are not representable'))
        return replace(self,positions=reference,samples=count),result

    def to_dict(self):
        return dict(ids=self.ids,masses=self.masses,positions=self.positions,remove_com=self.remove_com,average=self.average,samples=self.samples)

    @classmethod
    def from_dict(cls,data):
        if not isinstance(data,dict) or set(data)!={'ids','masses','positions','remove_com','average','samples'}:raise ValueError('invalid saved displacement reference')
        return cls(**data)
