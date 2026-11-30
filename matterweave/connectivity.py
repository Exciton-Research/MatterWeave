"""Exact integer component labels from cutoff and explicit bond graphs."""

from numbers import Integral

from .structure import _edges,_group,_positive_integer
from .special_bonds import SpecialBonds,ImageSpecialBonds


def _bonds(state,bonds,max_bonds):
    max_bonds=_positive_integer(max_bonds,'max_bonds');available=set(state.ids)
    if isinstance(bonds,ImageSpecialBonds):bonds._validate_state(state);rows=((a,b) for a,b,*_ in bonds.bonds);images=True
    elif isinstance(bonds,SpecialBonds):bonds._validate_ids(state.ids);rows=bonds.bonds;images=False
    else:rows=bonds;images=False
    edges=set();bonded=set()
    try:
        for index,row in enumerate(rows):
            if index>=max_bonds:raise ValueError('connectivity bond count exceeds max_bonds')
            if len(row)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in row):raise ValueError('connectivity bonds require two integer particle IDs')
            a,b=map(int,row)
            if a not in available or b not in available:raise ValueError('connectivity bond contains an unknown particle ID')
            if a==b and not images:raise ValueError('ordinary connectivity bonds require distinct particle IDs')
            edges.add(tuple(sorted((a,b))));bonded.update((a,b))
    except TypeError as exc:raise ValueError('connectivity requires a sequence of bond pairs') from exc
    return tuple(sorted(edges)),frozenset(bonded)


class _Components:
    def __init__(self,selected):self.parent={pid:pid for pid in selected}

    def root(self,pid):
        parent=self.parent
        while parent[pid]!=pid:parent[pid]=parent[parent[pid]];pid=parent[pid]
        return pid

    def join(self,a,b):
        if a not in self.parent or b not in self.parent:return
        first,second=self.root(a),self.root(b)
        if first!=second:self.parent[max(first,second)]=min(first,second)

    def labels(self,state,eligible=None):
        return tuple(self.root(pid) if pid in self.parent and (eligible is None or pid in eligible) else None for pid in state.ids)


def cluster_ids(state,cutoff,*,ids=None,images=False,special_bonds=None,search='auto',max_images=100000,max_pairs=1000000):
    """Minimum-ID labels of cutoff-connected components; None outside ids.

    Selected singletons retain their own IDs. Labels use exact integers,
    including native particle ID zero. Fractional pair weights retain an
    edge; pairs excluded in both channels are omitted.
    """
    graph=_Components(_group(state,ids))
    for i,j,_,_ in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):graph.join(state.ids[i],state.ids[j])
    return graph.labels(state)


def fragment_ids(state,bonds,*,ids=None,single=False,max_bonds=1000000):
    """Minimum-ID labels of explicit bond components.

    single=False suppresses particles with no bonds in the full supplied
    topology. A selected site bonded only to an unselected site retains
    its own label, following source fragment/atom group semantics.
    """
    if type(single) is not bool:raise ValueError('single must be a boolean')
    edges,bonded=_bonds(state,bonds,max_bonds);graph=_Components(_group(state,ids))
    for a,b in edges:graph.join(a,b)
    return graph.labels(state,None if single else bonded)


def aggregate_ids(state,cutoff,bonds,*,ids=None,images=False,special_bonds=None,search='auto',
                  max_images=100000,max_pairs=1000000,max_bonds=1000000):
    """Minimum-ID labels after joining explicit bonds and cutoff edges."""
    edges,_=_bonds(state,bonds,max_bonds);graph=_Components(_group(state,ids))
    for a,b in edges:graph.join(a,b)
    for i,j,_,_ in _edges(state,cutoff,images,special_bonds,search,max_images,max_pairs):graph.join(state.ids[i],state.ids[j])
    return graph.labels(state)
