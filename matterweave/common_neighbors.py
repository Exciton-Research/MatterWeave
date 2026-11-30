"""Geometric common-neighbor signatures and local crystal classification."""

from dataclasses import dataclass
from itertools import combinations
from math import hypot

from .interactions import _number
from .structure import _edges,_group,_positive_integer


@dataclass(frozen=True)
class CommonNeighborAnalysis:
    """Primary particle patterns, shell sizes and physical-neighbor signatures."""
    ids: tuple
    patterns: tuple
    neighbor_counts: tuple
    signatures: tuple

    @property
    def labels(self):
        names=('unselected','fcc','hcp','bcc','icosahedral','unknown')
        return tuple(names[value] for value in self.patterns)


def common_neighbor_analysis(state,cutoff,*,ids=None,images=False,search='auto',max_images=100000,
                             max_pairs=1000000,max_terms=1000000):
    """Classify geometric shells as FCC=1, HCP=2, BCC=3, ICO=4 or unknown=5.

    Centers outside ids have pattern zero. Every physical cutoff neighbor
    participates, regardless of type or molecular exclusions. Signatures
    give (owner ID, displacement from center, (common,bonds,max,min)) for
    each neighbor in candidate 12/14-site shells. Other shell sizes have
    empty signatures. Full image environments retain distinct copies.
    """
    _number(cutoff,'common-neighbor cutoff',positive=True);cutoff=float(cutoff);max_terms=_positive_integer(max_terms,'max_terms');centers=_group(state,ids);stars=[[] for _ in state.ids]
    for i,j,delta,radius in _edges(state,cutoff,images,None,search,max_images,max_pairs):
        if state.ids[i] in centers:stars[i].append((radius,state.ids[j],tuple(-v for v in delta)))
        if state.ids[j] in centers:stars[j].append((radius,state.ids[i],delta))
    patterns=[];signatures=[];counts=[];terms=0
    for pid,star in zip(state.ids,stars):
        counts.append(len(star));rows=[];pattern=0 if pid not in centers else 5
        if len(star) in (12,14):
            ordered=sorted(star)
            for index,(_,owner,vector) in enumerate(ordered):
                common=[]
                for other,(_,other_owner,other_vector) in enumerate(ordered):
                    if other==index:continue
                    terms+=1
                    if terms>max_terms:raise ValueError('common-neighbor comparisons exceed max_terms')
                    if hypot(*(a-b for a,b in zip(vector,other_vector)))<cutoff:common.append(other_vector)
                degrees=[0]*len(common);bonds=0
                for (a,first),(b,second) in combinations(enumerate(common),2):
                    terms+=1
                    if terms>max_terms:raise ValueError('common-neighbor comparisons exceed max_terms')
                    if hypot(*(x-y for x,y in zip(first,second)))<cutoff:degrees[a]+=1;degrees[b]+=1;bonds+=1
                rows.append((owner,vector,(len(common),bonds,max(degrees,default=0),min(degrees,default=0))))
            types=[row[2] for row in rows]
            if len(star)==12:
                if types.count((4,2,1,1))==12:pattern=1
                elif types.count((4,2,1,1))==6 and types.count((4,2,2,0))==6:pattern=2
                elif types.count((5,5,2,2))==12:pattern=4
            elif types.count((4,4,2,2))==6 and types.count((6,6,2,2))==8:pattern=3
        patterns.append(pattern);signatures.append(tuple(rows))
    return CommonNeighborAnalysis(tuple(state.ids),tuple(patterns),tuple(counts),tuple(signatures))
