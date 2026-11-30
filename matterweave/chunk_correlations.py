"""Fixed-reference chunk COM displacements and velocity correlations."""

from dataclasses import asdict,dataclass
from fractions import Fraction
from math import fsum,isfinite
from numbers import Integral
from sys import float_info

from .chunk_kinetics import _partition
from .core import vector
from .finite_kinetics import _ratio
from .interactions import _number
from .mass_rotation import _product
from .structure import _positive_integer


def _sum(values):
    values=tuple(values)
    try:result=fsum(values)
    except OverflowError:
        try:result=float(sum((Fraction(v) for v in values),Fraction(0)))
        except OverflowError as exc:raise ValueError('chunk correlation moment is not representable') from exc
    if not isfinite(result):raise ValueError('chunk correlation moment is not finite')
    return result


def _weighted(rows,masses):
    scale=max(masses);total=fsum(m/scale for m in masses)
    # Form each dimensional weighted term before rounding an extreme
    # dimensionless mass ratio to zero.
    result=[]
    for k in range(3):
        values=tuple(row[k] for row in rows)
        if all(v==values[0] for v in values):result.append(values[0]);continue
        terms=tuple(_ratio((m,v),(scale,total)) for m,v in zip(masses,values))
        if any(v and abs(term)<float_info.min for v,term in zip(values,terms)):
            numerator=sum((Fraction(m)*Fraction(v) for m,v in zip(masses,values)),Fraction(0));denominator=sum((Fraction(m) for m in masses),Fraction(0));result.append(float(numerator/denominator))
        else:result.append(_sum(terms))
    return tuple(result)


@dataclass(frozen=True)
class ChunkReferenceEntry:
    label: int
    ids: tuple
    masses: tuple
    anchor: tuple
    offset: tuple
    velocity: tuple

    def __post_init__(self):
        if isinstance(self.label,bool) or not isinstance(self.label,Integral) or self.label<=0:raise ValueError('chunk reference label must be a positive integer')
        ids=tuple(self.ids);masses=tuple(self.masses)
        if any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=len(ids) or ids!=tuple(sorted(ids)):raise ValueError('chunk reference IDs must be distinct sorted integers')
        if len(masses)!=len(ids):raise ValueError('chunk reference masses do not match IDs')
        for mass in masses:_number(mass,'chunk reference mass',positive=True)
        object.__setattr__(self,'label',int(self.label));object.__setattr__(self,'ids',tuple(map(int,ids)));object.__setattr__(self,'masses',tuple(map(float,masses)))
        for name in ('anchor','offset','velocity'):
            row=tuple(vector(getattr(self,name)))
            for value in row:_number(value,'chunk reference '+name)
            object.__setattr__(self,name,tuple(map(float,row)))
        if not ids and any(v for name in ('anchor','offset','velocity') for v in getattr(self,name)):raise ValueError('empty chunk reference vectors must be zero')
        self.center

    @property
    def center(self):return tuple(_sum((a,b)) for a,b in zip(self.anchor,self.offset))


@dataclass(frozen=True)
class ChunkReference:
    step: int
    chunks: tuple

    def __post_init__(self):
        if isinstance(self.step,bool) or not isinstance(self.step,Integral) or self.step<0:raise ValueError('chunk reference step must be a nonnegative integer')
        chunks=tuple(self.chunks);labels=set();owners=set()
        for chunk in chunks:
            if not isinstance(chunk,ChunkReferenceEntry) or chunk.label in labels:raise ValueError('chunk reference needs distinct labeled entries')
            if owners.intersection(chunk.ids):raise ValueError('a chunk reference owner cannot belong to multiple chunks')
            labels.add(chunk.label);owners.update(chunk.ids)
        object.__setattr__(self,'step',int(self.step));object.__setattr__(self,'chunks',chunks)

    def to_dict(self):
        return dict(format='matterweave.chunk-reference',version=1,step=self.step,chunks=[asdict(chunk) for chunk in self.chunks])

    @classmethod
    def from_dict(cls,value,*,max_atoms=1000000,max_chunks=1000000):
        atom_limit=_positive_integer(max_atoms,'max_atoms');chunk_limit=_positive_integer(max_chunks,'max_chunks')
        if not isinstance(value,dict) or set(value)!=set(('format','version','step','chunks')) or value.get('format')!='matterweave.chunk-reference' or type(value.get('version')) is not int or value['version']!=1:raise ValueError('invalid chunk reference format')
        entries=[];count=0
        try:
            for data in value['chunks']:
                if len(entries)>=chunk_limit:raise ValueError('chunk reference exceeds max_chunks')
                if not isinstance(data,dict) or set(data)!=set(('label','ids','masses','anchor','offset','velocity')):raise ValueError('invalid chunk reference entry')
                count+=len(data['ids'])
                if count>atom_limit:raise ValueError('chunk reference exceeds max_atoms')
                entries.append(ChunkReferenceEntry(**data))
            return cls(value['step'],tuple(entries))
        except (TypeError,OverflowError) as exc:raise ValueError('invalid chunk reference data') from exc


@dataclass(frozen=True)
class ChunkCorrelations:
    step: int
    reference_step: int
    labels: tuple
    displacements: tuple
    mean_squared_displacements: tuple
    velocity_autocorrelations: tuple


def chunk_reference(state,assignments,*,chunks=None,ids=None,max_atoms=1000000,max_chunks=1000000):
    """Capture immutable labeled COM/VCM references with fixed owner/mass identity.

    A stable owner anchor and local COM offset are retained separately so
    later small collective displacements survive a common large origin.
    No inertia, kinetic energy or total dimensional mass is required.
    """
    labels,chunk_labels,members,chosen=_partition(state,assignments,chunks,ids,max_atoms,max_chunks);entries=[];zero=(0.,)*3
    for label in chunk_labels:
        indices=tuple(sorted(members[label],key=lambda i:state.ids[i]));owners=tuple(state.ids[i] for i in indices);masses=tuple(state.masses[i] for i in indices)
        if not indices:entries.append(ChunkReferenceEntry(label,(),(),zero,zero,zero));continue
        anchor=state.positions[indices[0]];offsets=tuple(tuple(v-a for v,a in zip(state.positions[i],anchor)) for i in indices)
        if any(not isfinite(v) for row in offsets for v in row):anchor=zero;offsets=tuple(state.positions[i] for i in indices)
        offset=_weighted(offsets,masses);velocity=_weighted(tuple(state.velocities[i] for i in indices),masses);entries.append(ChunkReferenceEntry(label,owners,masses,anchor,offset,velocity))
    return ChunkReference(state.step,tuple(entries))


def chunk_correlations(state,assignments,reference,*,chunks=None,ids=None,max_atoms=1000000,max_chunks=1000000):
    """Chunk COM squared displacements and VCM products against an explicit reference.

    Entries match by positive chunk label, independent of owner storage or
    explicit chunk order. Changed labels, membership or masses are rejected.
    MSD/VACF rows are x, y, z components followed by their total; MSD uses
    squared COM displacement, not a mean of individual squared displacements.
    """
    if not isinstance(reference,ChunkReference):raise ValueError('chunk correlations require a ChunkReference')
    if chunks is None:chunks=tuple(chunk.label for chunk in reference.chunks)
    current=chunk_reference(state,assignments,chunks=chunks,ids=ids,max_atoms=max_atoms,max_chunks=max_chunks);lookup={chunk.label:chunk for chunk in reference.chunks}
    if set(lookup)!=set(chunk.label for chunk in current.chunks):raise ValueError('chunk correlation labels changed from the reference')
    displacements=[];msd=[];vacf=[]
    for chunk in current.chunks:
        before=lookup[chunk.label]
        if chunk.ids!=before.ids or chunk.masses!=before.masses:raise ValueError('chunk correlation owners or masses changed from the reference')
        delta=tuple(_sum((a,-b,c,-d)) for a,b,c,d in zip(chunk.anchor,before.anchor,chunk.offset,before.offset));squares=tuple(_product(v,v) for v in delta);correlation=tuple(_product(a,b) for a,b in zip(chunk.velocity,before.velocity));displacements.append(delta);msd.append((*squares,_sum(squares)));vacf.append((*correlation,_sum(correlation)))
    return ChunkCorrelations(state.step,reference.step,tuple(chunk.label for chunk in current.chunks),tuple(displacements),tuple(msd),tuple(vacf))
