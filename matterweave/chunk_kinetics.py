"""Per-chunk translational temperature, COM energy and internal energy."""

from dataclasses import dataclass
from math import fsum,isfinite
from numbers import Integral

from .force_moments import _rows
from .gyration import _centered
from .interactions import _number
from .kinetic_analysis import _moment,_sum,_temperature
from .structure import _group,_positive_integer


_COMPONENTS=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))


def _labels(values,count=None,limit=None):
    result=[]
    for value in values:
        if limit is not None and len(result)>=limit:raise ValueError('chunk count exceeds max_chunks')
        if count is not None and len(result)>=count:raise ValueError('chunk assignments require one label per particle')
        if isinstance(value,bool) or not isinstance(value,Integral) or value<0:raise ValueError('chunk labels must be nonnegative integers')
        result.append(int(value))
    if count is not None and len(result)!=count:raise ValueError('chunk assignments require one label per particle')
    return tuple(result)


def _partition(state,assignments,chunks,ids,max_atoms,max_chunks):
    selected=_group(state,ids);limit=_positive_integer(max_atoms,'max_atoms');chunk_limit=_positive_integer(max_chunks,'max_chunks')
    if len(selected)>limit:raise ValueError('chunk group exceeds max_atoms')
    labels=_labels(assignments,len(state.ids));chunk_labels=tuple(sorted(set(labels)-{0})) if chunks is None else _labels(chunks,limit=chunk_limit)
    if len(chunk_labels)>chunk_limit:raise ValueError('chunk count exceeds max_chunks')
    if 0 in chunk_labels or len(set(chunk_labels))!=len(chunk_labels):raise ValueError('explicit chunk labels must be distinct and positive')
    if set(labels)-{0}-set(chunk_labels):raise ValueError('particle assignment has an undefined chunk label')
    members={label:[] for label in chunk_labels};chosen=[]
    for i,(pid,label) in enumerate(zip(state.ids,labels)):
        if pid in selected and label:members[label].append(i);chosen.append(pid)
    return labels,chunk_labels,members,tuple(chosen)


@dataclass(frozen=True)
class ChunkTemperature:
    label: int
    ids: tuple
    count: int
    mass: float
    center_velocity: tuple
    lab_energy: float
    com_energy: float
    internal_energy: float
    energy: float
    degrees_of_freedom: float
    temperature: float
    tensor: tuple


@dataclass(frozen=True)
class ChunkKinetics:
    ids: tuple
    assignments: tuple
    chunks: tuple
    thermal_velocities: tuple
    energy: float
    degrees_of_freedom: float
    temperature: float
    tensor: tuple


def chunk_kinetics(state,assignments,*,chunks=None,ids=None,remove_com=False,bias=None,
                   axes=None,dimension=3,atom_dof=None,chunk_dof=0.,boltzmann=1.,
                   max_atoms=1000000,max_chunks=1000000):
    """Source temp/chunk moments for arbitrary supplied nonnegative labels.

    Label zero excludes an owner. Default chunk labels include positive
    assignments outside the selected group, retaining their empty chunks.
    Explicit chunks can additionally retain unoccupied labels. Constraints
    and COM/bias removal do not automatically change atom_dof/chunk_dof.
    """
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('chunk kinetic dimension must be two or three')
    if type(remove_com) is not bool:raise ValueError('remove_com must be a boolean')
    axes=tuple(k<dimension for k in range(3)) if axes is None else tuple(axes)
    if len(axes)!=3 or any(not isinstance(v,(bool,Integral)) or v not in (0,1) for v in axes) or dimension==2 and axes[2]:raise ValueError('chunk kinetic axes require valid dimensional zero/one flags')
    atom_dof=dimension if atom_dof is None else atom_dof
    for value,name in ((atom_dof,'chunk degrees per atom'),(chunk_dof,'chunk degrees per chunk')):_number(value,name)
    _number(boltzmann,'Boltzmann constant',positive=True);labels,chunk_labels,members,chosen=_partition(state,assignments,chunks,ids,max_atoms,max_chunks)
    offsets=((0.,)*3,)*len(state.ids) if bias is None else _rows(bias,len(state.ids),'chunk kinetic bias');thermal=[(0.,)*3]*len(state.ids)
    records=[]
    for label in chunk_labels:
        indices=members[label];masses=tuple(state.masses[i] for i in indices);mass=_sum(masses);velocities=tuple(tuple(v-b if active else 0. for v,b,active in zip(state.velocities[i],offsets[i],axes)) for i in indices)
        if any(not isfinite(v) for row in velocities for v in row):raise ValueError('chunk biased velocity is not representable')
        scale=max(masses,default=1.);total=fsum(m/scale for m in masses);weights=tuple((m/scale)/total for m in masses);center,internal=_centered(velocities,weights);rows=internal if remove_com else velocities
        for i,row in zip(indices,rows):thermal[i]=row
        tensor=tuple(_sum(_moment(m,row[a],row[b]) for m,row in zip(masses,rows)) for a,b in _COMPONENTS);energy=_sum(.5*v for v in tensor[:3]);lab_energy=_sum(.5*_moment(m,v,v) for m,row in zip(masses,velocities) for v in row);internal_energy=_sum(.5*_moment(m,v,v) for m,row in zip(masses,internal) for v in row);com_energy=_sum(.5*_moment(mass,v,v) for v in center);dof=float(atom_dof)*len(indices)+float(chunk_dof)
        if not isfinite(dof):raise ValueError('chunk degrees of freedom are not representable')
        temperature=_sum(_temperature(v,dof,boltzmann) for v in tensor[:3]) if dof>0 else 0.
        records.append(ChunkTemperature(label,tuple(state.ids[i] for i in indices),len(indices),mass,center,lab_energy,com_energy,internal_energy,energy,dof,temperature,tensor))
    tensor=tuple(_sum(record.tensor[k] for record in records) for k in range(6));energy=_sum(.5*v for v in tensor[:3]);dof=float(atom_dof)*len(chosen)+float(chunk_dof)*len(records)
    if not isfinite(dof) or dof<0 and chosen:raise ValueError('global chunk degrees of freedom must be nonnegative for contributing owners')
    temperature=_sum(_temperature(v,dof,boltzmann) for v in tensor[:3]) if dof>0 else 0.
    return ChunkKinetics(tuple(chosen),labels,tuple(records),tuple(thermal),energy,dof,temperature,tensor)
