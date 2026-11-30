"""Chunk labels from particle types, explicit molecule IDs and numeric properties."""

from dataclasses import dataclass
from numbers import Integral

from .chunk_values import _row
from .region_kinetics import region_particle_ids
from .structure import _group,_positive_integer


@dataclass(frozen=True)
class PropertyChunks:
    ids: tuple
    assignments: tuple
    original_labels: tuple
    counts: tuple
    style: str

    @property
    def labels(self):return tuple(range(1,len(self.original_labels)+1))


def property_chunks(state,values=None,*,style=None,type_count=None,compress=False,
                      limit=None,limit_mode='max',limit_order='after',discard='yes',
                      ids=None,region=None,step=None,max_atoms=1000000,max_chunks=100000):
    """Derive current nonspatial chunks with explicit limit/compression order.

    Defaults to particle types without values, otherwise numeric properties.
    Molecule IDs are supplied explicitly, e.g. from imported molecule_ids.
    Numeric values truncate toward zero; nonpositive IDs are out of range.
    Before-order limits act on original IDs, after-order on compressed IDs.
    Empty padding from an exact compressed limit has original label None.
    """
    atom_limit=_positive_integer(max_atoms,'max_atoms');chunk_limit=_positive_integer(max_chunks,'max_chunks');style=('type' if values is None else 'values') if style is None else style
    if style not in ('type','molecule','values'):raise ValueError('property chunk style must be type, molecule or values')
    if type(compress) is not bool or discard not in ('yes','no'):raise ValueError('invalid property chunk compression or discard setting')
    if limit_mode not in ('max','exact') or limit_order not in ('before','after'):raise ValueError('invalid property chunk limit mode or order')
    if limit is not None:
        if isinstance(limit,bool) or not isinstance(limit,Integral) or limit<0:raise ValueError('property chunk limit must be a nonnegative integer')
        limit=int(limit)
    cap=None if not limit else limit
    if cap is not None and limit_mode=='exact' and cap>chunk_limit:raise ValueError('exact property chunk count exceeds max_chunks')
    if style=='type':
        if values is not None:raise ValueError('type chunks use State types without supplied values')
        declared=max(state.types) if type_count is None else _positive_integer(type_count,'type_count')
        if declared<max(state.types):raise ValueError('type_count cannot omit an occupied State type')
        raw=state.types
    else:
        if type_count is not None:raise ValueError('type_count requires type chunks')
        if values is None:raise ValueError('molecule and property chunks require one value per owner')
        collected=[]
        for value in values:
            if len(collected)>=len(state.ids):raise ValueError('property chunks require one value per owner')
            if style=='molecule':
                if isinstance(value,bool) or not isinstance(value,Integral) or value<0:raise ValueError('molecule IDs must be nonnegative integers')
                label=int(value)
            elif isinstance(value,Integral):label=int(value)
            else:
                row,scalar=_row(value,1)
                if not scalar:raise ValueError('property chunk labels require scalar values')
                label=int(row[0])
            collected.append(label)
        if len(collected)!=len(state.ids):raise ValueError('property chunks require one value per owner')
        raw=tuple(collected);declared=None
    selected=_group(state,ids) if region is None else frozenset(region_particle_ids(state,region,ids=ids,step=step,max_atoms=atom_limit))
    if len(selected)>atom_limit:raise ValueError('property chunk group exceeds max_atoms')
    base=declared if declared is not None else max((raw[i] for i,pid in enumerate(state.ids) if pid in selected),default=0);base=max(1,base)
    if not compress:
        count=(cap if limit_mode=='exact' else min(base,cap)) if cap is not None else base
        if count>chunk_limit:raise ValueError('property chunk count exceeds max_chunks')
        assigned=tuple((label if 1<=label<=count else count if discard=='no' else 0) if pid in selected else 0 for pid,label in zip(state.ids,raw));originals=tuple(range(1,count+1))
    else:
        before=min(base,cap) if cap is not None and limit_order=='before' else base;prepared=tuple((label if 1<=label<=before else before if discard=='no' else 0) if pid in selected else 0 for pid,label in zip(state.ids,raw));populated=tuple(sorted(set(prepared)-{0}));count=len(populated)
        if cap is not None:count=cap if limit_mode=='exact' else min(count,cap)
        if count>chunk_limit:raise ValueError('property chunk count exceeds max_chunks')
        lookup={label:i+1 for i,label in enumerate(populated[:count])};assigned=tuple(lookup.get(label,count if discard=='no' and label else 0) for label in prepared);originals=populated[:count]+(None,)*max(0,count-len(populated))
    population=[0]*len(originals)
    for label in assigned:
        if label:population[label-1]+=1
    chosen=tuple(pid for pid,label in zip(state.ids,assigned) if label)
    return PropertyChunks(chosen,assigned,originals,tuple(population),style)
