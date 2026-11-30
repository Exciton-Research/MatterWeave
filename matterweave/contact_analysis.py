"""Geometric sphere contacts and synchronous under-coordination pruning."""

from dataclasses import dataclass
from math import isfinite,nextafter
from numbers import Integral

from .core import particle_type
from .interactions import _number
from .structure import _edges,_group,_positive_integer
from .special_bonds import SpecialBonds,ImageSpecialBonds


def _settings(state,images,special_bonds,search,max_images,max_pairs):
    if type(images) is not bool:raise ValueError('contact images must be a boolean')
    if search not in ('auto','all','cell'):raise ValueError('contact search must be auto, all or cell')
    _positive_integer(max_images,'max_images');_positive_integer(max_pairs,'max_pairs')
    if isinstance(special_bonds,ImageSpecialBonds):
        if not images:raise ValueError('image contact topology requires images=True')
        special_bonds._validate_state(state)
    elif special_bonds is not None:
        if not isinstance(special_bonds,SpecialBonds):raise ValueError('contact topology requires SpecialBonds or ImageSpecialBonds')
        if images:raise ValueError('complete contact images require ImageSpecialBonds')
        special_bonds._validate_ids(state.ids)


def _radius_bound(state):
    if state.radii is None:raise ValueError('sphere contact analysis requires particle radii')
    bound=2*max(state.radii,default=0.)
    if not isfinite(bound):raise ValueError('sphere contact radius sum is not representable')
    return bound


def _cutoff_definition(state,cutoff,type_cutoffs,indices):
    table=None
    if cutoff is not None and type_cutoffs is not None:raise ValueError('choose a uniform contact cutoff or typed cutoffs')
    if cutoff is not None:_number(cutoff,'contact cutoff',nonnegative=True);bound=float(cutoff)
    elif type_cutoffs is not None:
        table={}
        for row in type_cutoffs:
            if len(row)!=3:raise ValueError('contact cutoff rows require two types and a distance')
            first,second=particle_type(row[0]),particle_type(row[1]);_number(row[2],'typed contact cutoff',nonnegative=True);key=tuple(sorted((first,second)))
            if key in table:raise ValueError('duplicate typed contact cutoff')
            table[key]=float(row[2])
        kinds=sorted({state.types[i] for i in indices})
        if any((first,second) not in table for first in kinds for second in kinds if first<=second):raise ValueError('every selected type pair requires a contact cutoff')
        bound=max(table.values(),default=0.)
    else:bound=_radius_bound(state)
    return bound,table


def contact_numbers(state,*,ids=None,neighbor_ids=None,images=False,special_bonds=None,
                    search='auto',max_images=100000,max_pairs=1000000):
    """Count overlapping or exactly touching spheres, zero outside ids.

    Neighbor membership is independent of the center group. Full periodic
    images retain physical contact copies, including translated self sites.
    Both-zero molecular factors exclude a contact; nonzero factors retain
    the whole count. Geometry is independent of the active force model.
    """
    _settings(state,images,special_bonds,search,max_images,max_pairs);centers=_group(state,ids);neighbors=_group(state,neighbor_ids);bound=_radius_bound(state);counts=[0]*len(state.ids)
    if not bound:return tuple(counts)
    radius=nextafter(bound,float('inf'))
    if not isfinite(radius):raise ValueError('contact cutoff has no finite inclusive neighbor bound')
    for i,j,delta,length in _edges(state,radius,images,special_bonds,search,max_images,max_pairs):
        if length>state.radii[i]+state.radii[j]:continue
        if state.ids[i] in centers and state.ids[j] in neighbors:counts[i]+=1
        if state.ids[j] in centers and state.ids[i] in neighbors:counts[j]+=1
    return tuple(counts)


@dataclass(frozen=True)
class RattlerAnalysis:
    """Removed flags, contact degrees, removal waves and convergence state."""
    ids: tuple
    selected_ids: tuple
    flags: tuple
    initial_counts: tuple
    remaining_counts: tuple
    removal_rounds: tuple
    rounds: int
    converged: bool

    @property
    def count(self):
        return sum(self.flags)

    @property
    def survivors(self):
        selected=set(self.selected_ids)
        return tuple(pid for pid,flag in zip(self.ids,self.flags) if pid in selected and not flag)


def rattler_analysis(state,minimum_contacts=4,*,cutoff=None,type_cutoffs=None,ids=None,
                     max_iterations=None,images=False,special_bonds=None,search='auto',
                     max_images=100000,max_pairs=1000000,max_terms=1000000):
    """Remove under-coordinated selected sites in simultaneous waves.

    Default contacts use strict distance < sum of sphere radii, matching
    source rattlers/atom radius. Scalar cutoff or explicit symmetric rows
    (type_i,type_j,cutoff) instead select type-style distances. Zero typed
    cutoffs disable those edges. max_iterations=None reaches the fixed
    point; a positive bound returns a partial result with converged=False
    when another removal wave is available. Outside-group sites remain zero.
    """
    if isinstance(minimum_contacts,bool) or not isinstance(minimum_contacts,Integral) or minimum_contacts<0:raise ValueError('minimum contacts must be a nonnegative integer')
    if max_iterations is not None:max_iterations=_positive_integer(max_iterations,'max_iterations')
    max_terms=_positive_integer(max_terms,'max_terms');_settings(state,images,special_bonds,search,max_images,max_pairs);selected=_group(state,ids);indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected);bound,table=_cutoff_definition(state,cutoff,type_cutoffs,indices)
    adjacency=[{} for pid in state.ids];work=0
    if bound:
        for i,j,delta,length in _edges(state,bound,images,special_bonds,search,max_images,max_pairs):
            if state.ids[i] not in selected or state.ids[j] not in selected:continue
            work+=1
            if work>max_terms:raise ValueError('rattler graph work exceeds max_terms')
            distance=table[tuple(sorted((state.types[i],state.types[j])))] if table is not None else bound if cutoff is not None else state.radii[i]+state.radii[j]
            if length>=distance:continue
            adjacency[i][j]=adjacency[i].get(j,0)+1;adjacency[j][i]=adjacency[j].get(i,0)+1
    degrees=[sum(row.values()) for row in adjacency];initial=tuple(degrees);removed=[0]*len(state.ids);rounds=[None]*len(state.ids);batch=[i for i in indices if degrees[i]<minimum_contacts];wave=0
    while batch and (max_iterations is None or wave<max_iterations):
        wave+=1
        for i in batch:removed[i]=1;rounds[i]=wave
        following=set()
        for i in batch:
            for j,multiplicity in adjacency[i].items():
                work+=1
                if work>max_terms:raise ValueError('rattler pruning work exceeds max_terms')
                if removed[j]:continue
                degrees[j]-=multiplicity
                if degrees[j]<minimum_contacts:following.add(j)
            degrees[i]=0
        batch=sorted(following)
    return RattlerAnalysis(tuple(state.ids),tuple(state.ids[i] for i in indices),tuple(removed),initial,tuple(degrees),tuple(rounds),wave,not batch)
