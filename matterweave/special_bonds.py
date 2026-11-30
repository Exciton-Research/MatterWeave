"""Topology-based weights for short-range pair forces."""

from dataclasses import dataclass, field
from numbers import Integral, Real
from types import MappingProxyType


@dataclass(frozen=True)
class SpecialBonds:
    """Weight nonbonded pairs at shortest bond distances one, two, and three."""

    bonds: tuple[tuple[int, int], ...]
    lj: tuple[float, float, float]
    coul: tuple[float, float, float] = (1., 1., 1.)
    _weights: MappingProxyType = field(init=False, repr=False, compare=False)
    _coul_weights: MappingProxyType = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        weights = tuple(self.lj)
        if len(weights) != 3 or any(isinstance(w, bool) or not isinstance(w, Real)
                                    or not 0 <= w <= 1 for w in weights):
            raise ValueError("special_bonds lj requires three weights between zero and one")
        weights = tuple(map(float, weights))
        coul = tuple(self.coul)
        if len(coul) != 3 or any(isinstance(w, bool) or not isinstance(w, Real)
                                 or not 0 <= w <= 1 for w in coul):
            raise ValueError('special_bonds coul requires three weights between zero and one')
        coul = tuple(map(float, coul))
        neighbors = {}
        bonds = []
        for a, b in self.bonds:
            if any(isinstance(i, bool) or not isinstance(i, Integral) for i in (a, b)):
                raise ValueError("special bond endpoints must be integer particle IDs")
            a, b = sorted((int(a), int(b)))
            if a == b or b in neighbors.get(a, ()):
                raise ValueError("special bonds must connect distinct particles once")
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
            bonds.append((a, b))

        # Traverse one shell at a time. In a ring, the first visit determines
        # the weight even if longer paths connect the same pair.
        factors, coul_factors = {}, {}
        for start in neighbors:
            seen = {start}
            frontier = {start}
            for weight, coul_weight in zip(weights, coul):
                frontier = {end for node in frontier for end in neighbors[node]} - seen
                if not frontier:
                    break
                seen.update(frontier)
                if weight != 1:
                    for end in frontier:
                        factors[start, end] = weight
                if coul_weight != 1:
                    for end in frontier:
                        coul_factors[start, end] = coul_weight
        object.__setattr__(self, "bonds", tuple(sorted(bonds)))
        object.__setattr__(self, "lj", weights)
        object.__setattr__(self, "coul", coul)
        object.__setattr__(self, "_weights", MappingProxyType(factors))
        object.__setattr__(self, "_coul_weights", MappingProxyType(coul_factors))

    def _validate_ids(self, ids):
        available = ids if isinstance(ids, range) else set(ids)
        for edge in self.bonds:
            for endpoint in edge:
                if endpoint not in available:
                    raise ValueError(f"unknown special bond particle ID {endpoint}")


def _drude_pairs(rows):
    pairs,seen = [],set()
    for row in rows:
        if len(row) != 2 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in row):
            raise ValueError('Drude pairs require integer core,Drude particle IDs')
        core,drude = map(int,row)
        if core == drude or core in seen or drude in seen:
            raise ValueError('each core and Drude particle must occur in exactly one pair')
        seen.update((core,drude))
        pairs.append((core,drude))
    if not pairs:
        raise ValueError('Drude pairs require at least one core and Drude particle')
    return tuple(sorted(pairs))


@dataclass(frozen=True)
class DrudeSpecialBonds(SpecialBonds):
    """Drude particles inherit their core's shortest molecular bond distances.

    bonds contains the core/nonpolar graph; optional own oscillator bonds
    are removed before finding molecular distances. pairs rows are core,D.
    """

    pairs: tuple = ()

    def __post_init__(self):
        pairs = _drude_pairs(self.pairs)
        partners = {d:c for c,d in pairs}
        edges = []
        checked = SpecialBonds(self.bonds,self.lj,self.coul)
        for a,b in checked.bonds:
            if a in partners or b in partners:
                if partners.get(a) != b and partners.get(b) != a:
                    raise ValueError('Drude particles may bond only to their own core')
                continue
            edges.append((a,b))
        base = SpecialBonds(edges,self.lj,self.coul)
        members = {c:(c,d) for c,d in pairs}
        for name,own in (('_weights',base.lj[0]),('_coul_weights',base.coul[0])):
            inherited = {}
            for (a,b),weight in getattr(base,name).items():
                for first in members.get(a,(a,)):
                    for second in members.get(b,(b,)):
                        inherited[first,second] = weight
            if own != 1.:
                for c,d in pairs:
                    inherited[c,d] = inherited[d,c] = own
            object.__setattr__(self,name,MappingProxyType(inherited))
        for name in ('bonds','lj','coul'):
            object.__setattr__(self,name,getattr(base,name))
        object.__setattr__(self,'pairs',pairs)

    def _validate_ids(self,ids):
        super()._validate_ids(ids)
        available = set(ids)
        if any(v not in available for row in self.pairs for v in row):
            raise ValueError('Drude pair contains an unknown particle ID')


@dataclass(frozen=True)
class ImageSpecialBonds:
    """Shortest bond paths through explicit copies of a periodic graph.

    A row (a,b,nx,ny,nz) joins a in the primary cell to b translated by
    the indicated lattice vector, relative to the unwrapped input positions.
    """

    bonds: tuple
    lj: tuple = (0.,0.,0.)
    coul: tuple = (1.,1.,1.)
    _weights: MappingProxyType = field(init=False,repr=False,compare=False)
    _coul_weights: MappingProxyType = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        # Reuse the ordinary weight validation without interpreting image edges.
        plain = SpecialBonds((),self.lj,self.coul)
        graph,edges = {},set()
        for row in self.bonds:
            if len(row) != 5 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in row):
                raise ValueError('image bonds require two integer IDs and three integer lattice shifts')
            a,b,*shift = map(int,row)
            shift = tuple(shift)
            if a == b and not any(shift):
                raise ValueError('image bonds cannot join a particle to itself in the same cell')
            forward = (a,b,*shift)
            reverse = (b,a,*(-v for v in shift))
            key = min(forward,reverse)
            if key in edges:
                raise ValueError('duplicate periodic image bond')
            edges.add(key)
            graph.setdefault(a,[]).append((b,shift))
            graph.setdefault(b,[]).append((a,tuple(-v for v in shift)))
        factors,coul_factors = {},{}
        for start in sorted(graph):
            seen = {(start,(0,0,0))}
            frontier = set(seen)
            for weight,coul_weight in zip(plain.lj,plain.coul):
                frontier = {(end,tuple(a+b for a,b in zip(image,step)))
                            for node,image in frontier for end,step in graph[node]}-seen
                seen.update(frontier)
                for end,image in frontier:
                    key = (start,end,*image)
                    if weight != 1.:
                        factors[key] = weight
                    if coul_weight != 1.:
                        coul_factors[key] = coul_weight
        object.__setattr__(self,'bonds',tuple(sorted(edges)))
        object.__setattr__(self,'lj',plain.lj)
        object.__setattr__(self,'coul',plain.coul)
        object.__setattr__(self,'_weights',MappingProxyType(factors))
        object.__setattr__(self,'_coul_weights',MappingProxyType(coul_factors))

    def _validate_ids(self,ids):
        available = set(ids)
        if any(a not in available or b not in available for a,b,*_ in self.bonds):
            raise ValueError('unknown periodic image bond particle ID')

    def _validate_state(self,state):
        self._validate_ids(state.ids)
        periodic = state.cell.periodic if state.cell is not None else (False,False,False)
        if any(v and not p for _,_,*shift in self.bonds for v,p in zip(shift,periodic)):
            raise ValueError('image bonds may translate only periodic lattice directions')

    def translated(self,translations):
        """Update labels when unwrapped coordinates change by integer cell vectors."""
        shifts = dict(translations)
        if any(len(v) != 3 or any(isinstance(n,bool) or not isinstance(n,Integral) for n in v)
               for v in shifts.values()):
            raise ValueError('particle translations require three integer lattice shifts')
        bonds = [(a,b,*(n+da-db for n,da,db in zip(image,shifts.get(a,(0,0,0)),shifts.get(b,(0,0,0)))))
                 for a,b,*image in self.bonds]
        return ImageSpecialBonds(bonds,self.lj,self.coul)


def _pair_weight(state,special,i,j,delta,*,coul=False):
    image = getattr(state,'_image_special',None)
    if image is not None:
        difference = tuple(float(a)-float(b)-float(d) for a,b,d in zip(state.positions[i],state.positions[j],delta))
        shift = state.cell.fractional(difference) if state.cell is not None else difference
        key = (state.ids[i],state.ids[j],*(round(v) for v in shift))
        weights = image._coul_weights if coul else image._weights
        return weights.get(key,1.)
    if special is None:
        return 1.
    weights = special._coul_weights if coul else special._weights
    return weights.get((state.ids[i],state.ids[j]),1.)


def _coulomb_exclusions(state,special):
    """One entry per excluded physical pair, including nonzero self images."""
    image = getattr(state,'_image_special',None)
    index = {pid:i for i,pid in enumerate(state.ids)}
    if image is not None:
        rows = []
        for (a,b,*shift),weight in image._coul_weights.items():
            i,j = index[a],index[b]
            if i > j or (i == j and next((v for v in shift if v),0) <= 0):
                continue
            move = state.cell.cartesian(shift) if state.cell is not None else (0.,0.,0.)
            delta = tuple(float(x)-float(y)-float(n) for x,y,n in zip(state.positions[i],state.positions[j],move))
            rows.append((i,j,tuple(shift),delta,weight))
        for i,j,_,delta,weight in sorted(rows):
            yield i,j,delta,weight
    elif special is not None:
        special._validate_ids(state.ids)
        weighted = sorted((index[a],index[b],w) for (a,b),w in special._coul_weights.items() if index[a] < index[b])
        for i,j,weight in weighted:
            yield i,j,state.displacement(i,j),weight
