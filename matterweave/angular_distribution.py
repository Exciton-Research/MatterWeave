"""Unordered neighbor-angle histograms with typed radial shells and source units."""

from dataclasses import dataclass
from itertools import combinations
from math import atan2,fsum,hypot,isfinite,nextafter,pi

from .interactions import _number
from .structure import _edges,_group,_types,_positive_integer


@dataclass(frozen=True)
class AngularDistribution:
    """Bin centers, probability densities, cumulative angles and exact counts."""
    coordinates: tuple
    probabilities: tuple
    coordination: tuple
    counts: tuple
    center_counts: tuple
    type_sets: tuple
    shells: tuple
    ordinate: str

    @property
    def rows(self):
        return tuple((x,*(v for pair in zip(pdf,cumulative) for v in pair)) for x,pdf,cumulative in zip(self.coordinates,self.probabilities,self.coordination))


def angular_distribution(state,cutoff=None,*,bins=36,triples=None,ordinate='degree',ids=None,
                         images=False,special_bonds=None,search='auto',max_images=100000,
                         max_pairs=1000000,max_terms=1000000,max_values=1000000):
    """Angle PDF and cumulative angles per center, in source ADF conventions.

    Default cutoff requests all types with both shells [0,cutoff]. Explicit
    triples contain (I_types,J_types,K_types,J_inner,J_outer,K_inner,K_outer)
    and replace cutoff. All three members must belong to ids. Shell bounds
    are inclusive, while ordinate bins exclude their upper endpoint:
    degree/radian omit exactly antiparallel bonds, cosine omits parallel
    bonds. An unordered physical neighbor pair is counted at most once.
    """
    bins=_positive_integer(bins,'bins');max_terms=_positive_integer(max_terms,'max_terms');max_values=_positive_integer(max_values,'max_values')
    if ordinate not in ('degree','radian','cosine'):raise ValueError('angular ordinate must be degree, radian or cosine')
    if triples is None:
        _number(cutoff,'angular distribution cutoff',positive=True);triples=((None,None,None,0.,float(cutoff),0.,float(cutoff)),)
    elif cutoff is not None:raise ValueError('choose a default angular cutoff or explicit shell triples')
    try:triples=tuple(triples)
    except TypeError as exc:raise ValueError('angular distributions require shell triples') from exc
    if not triples or bins*len(triples)>max_values:raise ValueError('angular distribution output exceeds max_values or has no triples')
    definitions=[]
    for row in triples:
        if len(row)!=7:raise ValueError('angular shell triples require three type selections and four radii')
        center,first,second=(_types(state,selection) for selection in row[:3]);radii=tuple(row[3:])
        for radius in radii:_number(radius,'angular shell radius',nonnegative=True)
        lower1,upper1,lower2,upper2=map(float,radii)
        if upper1<=lower1 or upper2<=lower2:raise ValueError('angular shells require ordered inner and outer radii')
        definitions.append((center,first,second,lower1,upper1,lower2,upper2))
    outer=max(max(row[4],row[6]) for row in definitions);radius=nextafter(outer,float('inf'))
    if not isfinite(radius):raise ValueError('angular outer radius has no finite inclusive neighbor bound')
    group=_group(state,ids);stars=[[] for _ in state.ids]
    for i,j,delta,length in _edges(state,radius,images,special_bonds,search,max_images,max_pairs):
        if length>outer or state.ids[i] not in group or state.ids[j] not in group:continue
        stars[i].append((state.types[j],length,tuple(-v for v in delta)));stars[j].append((state.types[i],length,delta))
    populations=tuple(sum(pid in group and kind in row[0] for pid,kind in zip(state.ids,state.types)) for row in definitions);histogram=[[0]*len(definitions) for k in range(bins)];terms=0
    for pid,kind,star in zip(state.ids,state.types,stars):
        if pid not in group:continue
        for column,(centers,first,second,lower1,upper1,lower2,upper2) in enumerate(definitions):
            if kind not in centers:continue
            candidates=[]
            for other,length,vector in star:
                a=other in first and lower1<=length<=upper1;b=other in second and lower2<=length<=upper2
                if a or b:candidates.append((a,b,length,vector))
            terms+=len(candidates)*(len(candidates)-1)//2
            if terms>max_terms:raise ValueError('angular pair comparisons exceed max_terms')
            for (a1,b1,r1,v1),(a2,b2,r2,v2) in combinations(candidates,2):
                if not (a1 and b2 or a2 and b1):continue
                if not r1 or not r2:raise ValueError('angular distribution has an undefined angle at overlap')
                u=tuple(v/r1 for v in v1);v=tuple(x/r2 for x in v2);cosine=max(-1.,min(1.,fsum(a*b for a,b in zip(u,v))))
                if ordinate=='cosine':position=(cosine+1)*bins/2
                else:
                    cross=(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]);angle=atan2(hypot(*cross),cosine)
                    if angle==pi:continue
                    position=min(bins-1.,angle*bins/pi)
                index=int(position)
                if 0<=index<bins:histogram[index][column]+=1
    width=(180. if ordinate=='degree' else pi if ordinate=='radian' else 2.)/bins;origin=-1. if ordinate=='cosine' else 0.;coordinates=tuple(origin+(k+.5)*width for k in range(bins));totals=tuple(sum(row[column] for row in histogram) for column in range(len(definitions)));cumulative=[0]*len(definitions);pdf=[];coordination=[]
    for row in histogram:
        pdf.append(tuple(count/(width*total) if total else 0. for count,total in zip(row,totals)));cumulative=[a+b for a,b in zip(cumulative,row)];coordination.append(tuple(count/population if population else 0. for count,population in zip(cumulative,populations)))
    type_sets=tuple(tuple(tuple(sorted(types)) for types in row[:3]) for row in definitions);shells=tuple(row[3:] for row in definitions)
    return AngularDistribution(coordinates,tuple(pdf),tuple(coordination),tuple(map(tuple,histogram)),populations,type_sets,shells,ordinate)
