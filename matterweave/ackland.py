"""Ackland-Jones angular histograms and source-compatible crystal classes."""

from bisect import bisect_right
from dataclasses import dataclass
from heapq import nsmallest
from itertools import combinations
from math import fsum,sqrt

from .structure import _edges,_group,_positive_integer


_BOUNDS=(-.945,-.915,-.755,-.195,.195,.245,.795)


def _classify(chi,n0,n1,legacy):
    denominator=chi[5]+chi[6]-chi[4];cp=abs(1-chi[6]/24);fcc=.61*(abs(chi[0]+chi[1]-6)+chi[2])/6;hcp=(abs(chi[0]-3)+abs(sum(chi[:4])-9))/12
    if legacy:
        bcc=.35*chi[4]/denominator if denominator else (float('inf') if chi[4] else float('nan'))
        if chi[0]==7:bcc=0.
        elif chi[0]==6:fcc=0.
        elif chi[0]<=3:hcp=0.
        if chi[7]:return 0
        if chi[4]<3:return 4 if 11<=n1<=13 else 0
        if bcc<=cp:return 1 if n1>=11 else 0
        return (2 if fcc<hcp else 3) if 11<=n1<=12 else 0
    if chi[7] or n0<11:return 0
    if chi[0]==7:return 1
    if chi[0]==6:return 2
    if chi[0]==3:return 3
    bcc=.35*chi[4]/denominator if denominator else cp+1
    # The source's all-deviations >= .1 assignment is overwritten by the
    # following branch. Preserve its resulting decisions explicitly.
    if chi[4]<3 and n1==12:return 4
    if bcc<=cp and 10<n1<13:return 1
    if n0>12:return 0
    return 2 if fcc<hcp else 3


@dataclass(frozen=True)
class AcklandAnalysis:
    """Primary classes, radial shells and eight-bin angular histograms."""
    ids: tuple
    patterns: tuple
    neighbor_counts: tuple
    inner_counts: tuple
    outer_counts: tuple
    reference_distances: tuple
    histograms: tuple
    legacy: bool

    @property
    def labels(self):
        names=('unknown','bcc','fcc','hcp','icosahedral')
        return tuple(names[pattern] for pattern in self.patterns)


def ackland_analysis(state,cutoff,*,legacy=False,ids=None,images=False,special_bonds=None,
                     search='auto',max_images=100000,max_pairs=1000000,max_terms=1000000):
    """Source Ackland classes: unknown=0, BCC=1, FCC=2, HCP=3, ICO=4.

    cutoff specifies the source's force cutoff. Groups select centers;
    all nonexcluded neighbor types contribute to their shells. n0/n1
    shells use 1.45/1.55 times the mean square of six nearest distances
    (all available distances when fewer than six). Unselected rows are
    zero. Distinct periodic copies retain their physical directions.
    """
    if type(legacy) is not bool:raise ValueError('Ackland legacy must be a boolean')
    max_terms=_positive_integer(max_terms,'max_terms');selected=_group(state,ids);stars=[[] for _ in state.ids]
    for i,j,delta,radius in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):
        if state.ids[i] in selected:stars[i].append((radius,tuple(-v for v in delta)))
        if state.ids[j] in selected:stars[j].append((radius,delta))
    patterns=[];counts=[];inner=[];outer=[];distances=[];histograms=[];terms=0
    for pid,star in zip(state.ids,stars):
        nearest=nsmallest(6,(radius for radius,vector in star));scale=max(nearest,default=0.);mean=fsum((r/scale)**2 for r in nearest)/len(nearest) if scale else 0.;reference=scale*sqrt(mean);n0=[];n1=0
        for radius,vector in star:
            if not scale or radius>=sqrt(1.55)*scale:continue
            ratio=(radius/scale)**2
            if ratio<1.55*mean:
                n1+=1
                if ratio<1.45*mean:n0.append((radius,vector))
        terms+=len(n0)*(len(n0)-1)//2
        if terms>max_terms:raise ValueError('Ackland angular comparisons exceed max_terms')
        directions=[tuple(v/r for v in vector) for r,vector in n0 if r];chi=[0]*8
        for first,second in combinations(directions,2):chi[bisect_right(_BOUNDS,fsum(a*b for a,b in zip(first,second)))]+=1
        patterns.append(_classify(chi,len(n0),n1,legacy) if pid in selected else 0);counts.append(len(star));inner.append(len(n0));outer.append(n1);distances.append(reference);histograms.append(tuple(chi))
    return AcklandAnalysis(tuple(state.ids),tuple(patterns),tuple(counts),tuple(inner),tuple(outer),tuple(distances),tuple(histograms),legacy)
