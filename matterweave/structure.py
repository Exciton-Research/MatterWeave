"""Snapshot coordination, centrosymmetry and partial radial distributions."""

from dataclasses import dataclass
from heapq import nsmallest
from itertools import combinations
from math import fsum,hypot,isfinite,pi
from numbers import Integral
import re
from sys import float_info

from .core import particle_type
from .interactions import _number
from .neighbors import neighbor_pairs,_check_box
from .special_bonds import SpecialBonds,ImageSpecialBonds,_pair_weight


def _positive_integer(value,name):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<=0:raise ValueError(name+' must be a positive integer')
    return int(value)


def _group(state,ids):
    if ids is None:return frozenset(state.ids)
    try:ids=tuple(ids)
    except TypeError as exc:raise ValueError('analysis group requires particle IDs') from exc
    if any(isinstance(v,bool) or not isinstance(v,Integral) for v in ids) or len(set(ids))!=len(ids) or set(ids)-set(state.ids):raise ValueError('analysis group requires distinct known particle IDs')
    return frozenset(map(int,ids))


def _types(state,selection):
    present=frozenset(state.types)
    if selection is None:return present
    if isinstance(selection,Integral) and not isinstance(selection,bool):return frozenset((particle_type(selection),))
    if isinstance(selection,str):
        if not re.fullmatch(r'[0-9]*\*[0-9]*',selection):raise ValueError('type selection requires an integer, explicit types or a numeric wildcard')
        first,last=selection.split('*');low=int(first) if first else 1;high=int(last) if last else max(present,default=1)
        if low<1 or high<low:raise ValueError('type wildcard requires positive ordered bounds')
        return frozenset(t for t in present if low<=t<=high)
    try:return frozenset(particle_type(t) for t in selection)
    except (TypeError,ValueError) as exc:raise ValueError('type selection requires positive integer types') from exc


def _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
    _number(cutoff,'analysis cutoff',positive=True);cutoff=float(cutoff);max_images=_positive_integer(max_images,'max_images');max_pairs=_positive_integer(max_pairs,'max_pairs')
    if type(images) is not bool:raise ValueError('images must be a boolean')
    if search not in ('auto','all','cell'):raise ValueError('analysis search must be auto, all or cell')
    special=None;view=state
    if isinstance(special_bonds,ImageSpecialBonds):
        if not images:raise ValueError('image molecular topology requires images=True')
        special_bonds._validate_state(state)
    elif special_bonds is not None:
        if not isinstance(special_bonds,SpecialBonds):raise ValueError('analysis molecular topology requires SpecialBonds or ImageSpecialBonds')
        if images:raise ValueError('complete images require ImageSpecialBonds for molecular topology')
        special_bonds._validate_ids(state.ids);special=special_bonds
    if images:
        from .periodic_images import _ImageState
        view=_ImageState(state,max_images,special_bonds if isinstance(special_bonds,ImageSpecialBonds) else None)
    if (not images or state.cell is None or not any(state.cell.periodic)) and not float_info.min<=cutoff*cutoff<float('inf'):
        _check_box(state,cutoff)
        candidates=((i,j,state.displacement(i,j),None) for i,j in combinations(range(len(state.ids)),2))
    else:candidates=neighbor_pairs(view,cutoff,search)
    count=0
    for i,j,delta,_ in candidates:
        radius=hypot(*delta)
        if radius>=cutoff:continue
        # Nonzero special factors retain a whole neighbor; counts are not
        # multiplied by the fractional energy/force weights.
        if not _pair_weight(view,special,i,j,delta) and not _pair_weight(view,special,i,j,delta,coul=True):continue
        count+=1
        if count>max_pairs:raise ValueError('analysis pair count exceeds max_pairs')
        yield i,j,delta,radius


def coordination_numbers(state,cutoff,*,type_sets=None,ids=None,neighbor_ids=None,images=False,
                         special_bonds=None,search='auto',max_images=100000,max_pairs=1000000):
    """Neighbor counts in primary particle order, optionally one column per type set.

    One column returns a tuple of integers; multiple columns return rows.
    Centers outside ids have zero output. Neighbor selection is independent.
    Cutoff is strict, and every nonexcluded neighbor contributes one.
    """
    _number(cutoff,'analysis cutoff',positive=True);cutoff=float(cutoff)
    centers=_group(state,ids);neighbors=_group(state,neighbor_ids)
    try:selections=(None,) if type_sets is None else tuple(type_sets)
    except TypeError as exc:raise ValueError('coordination requires a sequence of type selections') from exc
    if not selections:raise ValueError('coordination requires at least one type selection')
    types=tuple(_types(state,v) for v in selections);counts=[[0]*len(types) for _ in state.ids]
    for i,j,_,_ in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
        for a,b in ((i,j),(j,i)):
            if state.ids[a] in centers and state.ids[b] in neighbors:
                for col,selected in enumerate(types):counts[a][col]+=int(state.types[b] in selected)
    return tuple(row[0] for row in counts) if len(types)==1 else tuple(map(tuple,counts))


def centrosymmetry(state,cutoff,neighbors=12,*,axes=False,ids=None,images=False,special_bonds=None,
                   search='auto',max_images=100000,max_pairs=1000000,max_terms=1000000):
    """Sum the N/2 smallest pair-sum squares among the N closest neighbors.

    This is the source centrosymmetry definition; neighbor pairs may share
    a vertex. Insufficient neighborhoods return zero. Axes add nine vector
    components to each scalar, using deterministic ties and zero normals
    for degenerate directions. Values have dimensions of length squared.
    """
    _number(cutoff,'analysis cutoff',positive=True);cutoff=float(cutoff)
    if isinstance(neighbors,str):
        if neighbors not in ('fcc','bcc'):raise ValueError('centrosymmetry lattice must be fcc, bcc or a positive even integer')
        neighbors=12 if neighbors=='fcc' else 8
    neighbors=_positive_integer(neighbors,'centrosymmetry neighbor count');max_terms=_positive_integer(max_terms,'max_terms')
    if neighbors%2:raise ValueError('centrosymmetry neighbor count must be even')
    if neighbors*(neighbors-1)//2>max_terms:raise ValueError('centrosymmetry combinations exceed max_terms')
    if type(axes) is not bool:raise ValueError('axes must be a boolean')
    centers=_group(state,ids);stars=[[] for _ in state.ids]
    for i,j,delta,radius in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
        if state.ids[i] in centers:stars[i].append((radius,state.ids[j],tuple(-d for d in delta)))
        if state.ids[j] in centers:stars[j].append((radius,state.ids[i],delta))
    result=[]
    def unit(row):
        length=hypot(*row)
        return tuple(v/length for v in row) if length else (0.,0.,0.)
    for star in stars:
        if len(star)<neighbors:result.append((0.,)*10 if axes else 0.);continue
        closest=nsmallest(neighbors,star);terms=[]
        for (_,_,a),(_,_,b) in combinations(closest,2):
            length=hypot(*(x+y for x,y in zip(a,b)));value=length*length
            if not isfinite(value):raise ValueError('centrosymmetry exceeds the finite range')
            terms.append((value,tuple(x-y for x,y in zip(a,b))))
        smallest=nsmallest(max(neighbors//2,2) if axes else neighbors//2,terms);value=fsum(row[0] for row in smallest[:neighbors//2])
        if not isfinite(value):raise ValueError('centrosymmetry exceeds the finite range')
        if axes:
            first=unit(smallest[0][1]);second=unit(smallest[1][1]) if len(smallest)>1 else (0.,)*3
            normal=unit((first[1]*second[2]-first[2]*second[1],first[2]*second[0]-first[0]*second[2],first[0]*second[1]-first[1]*second[0]));result.append((value,*first,*second,*normal))
        else:result.append(value)
    return tuple(result)


@dataclass(frozen=True)
class RadialDistribution:
    """Bin rows and partial type selections for a single snapshot."""
    radii: tuple
    values: tuple
    coordination: tuple
    counts: tuple
    type_pairs: tuple
    center_counts: tuple
    neighbor_counts: tuple
    overlap_counts: tuple

    @property
    def rows(self):
        """Source-compatible rows: r, g1, coordination1, g2, coordination2, ... ."""
        return tuple((r,*(v for pair in zip(g,c) for v in pair)) for r,g,c in zip(self.radii,self.values,self.coordination))


def radial_distribution(state,cutoff,bins=100,*,type_pairs=None,ids=None,dimension=3,images=False,
                        special_bonds=None,search='auto',max_images=100000,max_pairs=1000000,max_values=1000000):
    """Partial g(r), cumulative coordination and ordered raw counts.

    Uniform radial bins use the entire cell's volume (or xy area in 2D).
    Normalization removes identical primary particles from ideal pair
    counts. Both centers and neighbors belong to ids. Empty populations
    produce zero g/coordination, while their raw counts remain available.
    """
    _number(cutoff,'RDF cutoff',positive=True);cutoff=float(cutoff)
    bins=_positive_integer(bins,'RDF bins');max_values=_positive_integer(max_values,'max_values')
    if isinstance(dimension,bool) or not isinstance(dimension,Integral) or dimension not in (2,3):raise ValueError('RDF dimension must be two or three')
    if state.cell is None:raise ValueError('radial distributions require a cell for density normalization')
    if dimension==2 and (state.cell.periodic[2] or state.cell.tilts[1:]!=(0.,0.) or any(p[2]!=state.positions[0][2] for p in state.positions)):
        raise ValueError('two-dimensional RDF requires a flat xy system without z periodicity or tilt')
    group=_group(state,ids)
    try:selections=((None,None),) if type_pairs is None else tuple(tuple(row) for row in type_pairs)
    except TypeError as exc:raise ValueError('RDF requires pairs of type selections') from exc
    if not selections or any(len(row)!=2 for row in selections):raise ValueError('RDF requires central and neighbor type selections')
    if bins*len(selections)>max_values:raise ValueError('RDF output size exceeds max_values')
    selected=tuple((_types(state,a),_types(state,b)) for a,b in selections)
    ci=tuple(sum(pid in group and t in a for pid,t in zip(state.ids,state.types)) for a,b in selected);cj=tuple(sum(pid in group and t in b for pid,t in zip(state.ids,state.types)) for a,b in selected);overlap=tuple(sum(pid in group and t in a and t in b for pid,t in zip(state.ids,state.types)) for a,b in selected)
    hist=[[0]*len(selected) for _ in range(bins)]
    # Consuming the edge generator validates every geometry option, even
    # for empty groups and all-zero histogram populations.
    for i,j,_,r in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
        if state.ids[i] not in group or state.ids[j] not in group:continue
        index=min(int((r/cutoff)*bins),bins-1)
        for col,(a,b) in enumerate(selected):
            hist[index][col]+=int(state.types[i] in a and state.types[j] in b)+int(state.types[j] in a and state.types[i] in b)
    volume=state.cell.lengths[0]*state.cell.lengths[1] if dimension==2 else state.cell.volume
    _number(volume,'RDF normalization volume or area',positive=True);_number(cutoff,'RDF cutoff',positive=True)
    width=cutoff/bins
    if not width:raise ValueError('RDF bin width lies outside the finite range')
    radii=[];values=[];coord=[];running=[0]*len(selected)
    for index,row in enumerate(hist):
        lower=index*width;upper=(index+1)*width
        shell=(4*pi/3*width*(upper*upper+upper*lower+lower*lower) if dimension==3 else pi*width*(upper+lower));fraction=shell/volume
        if not 0.<fraction<float('inf'):raise ValueError('RDF shell fraction lies outside the finite range')
        g=[];c=[]
        for col,count in enumerate(row):
            running[col]+=count;ideal=ci[col]*cj[col]-overlap[col]
            value=count/(fraction*ideal) if ideal else 0.
            if not isfinite(value):raise ValueError('RDF value exceeds the finite range')
            g.append(value);c.append(running[col]/ci[col] if ideal else 0.)
        radii.append((index+.5)*width);values.append(tuple(g));coord.append(tuple(c))
    return RadialDistribution(tuple(radii),tuple(values),tuple(coord),tuple(map(tuple,hist)),tuple((tuple(sorted(a)),tuple(sorted(b))) for a,b in selected),ci,cj,overlap)
