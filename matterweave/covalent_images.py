"""Complete periodic neighbor-image stars for native SW and Tersoff models."""

from dataclasses import dataclass,replace
from math import sqrt

from .covalent import (StillingerWeber,StillingerWeberMixture,Tersoff,TersoffMixture,
    TersoffZBL,TersoffZBLMixture)
from .interactions import _number
from .neighbors import image_pairs
from .potentials import _VirialPotential
from .shifted_tersoff import ShiftedTersoff
from .tersoff_modified import TersoffModified,TersoffModifiedMixture


COVALENT_MODELS=(StillingerWeber,StillingerWeberMixture,Tersoff,TersoffMixture,TersoffZBL,
    TersoffZBLMixture,TersoffModified,TersoffModifiedMixture,ShiftedTersoff)


class _ActiveSites:
    def __init__(self,state,rows):
        self.original,self.rows=state,rows
        self.ids=tuple(state.ids[i] for i in rows)
        self.positions=tuple(state.positions[i] for i in rows)
        self.cell=state.cell

    def displacement(self,i,j):return self.original.displacement(self.rows[i],self.rows[j])


class _ImageStars:
    """One distinct vertex per directed image edge, with shared owner forces.

    Covalent energies need complete first-neighbor stars. A translated
    neighbor's identity is local to that center, and must remain distinct
    from every other image of the same physical atom in angular sums.
    """
    def __init__(self,state,model,max_images,max_sites):
        self.original=state
        count=len(state.ids)
        if count>max_sites:raise ValueError('covalent image graph exceeds max_sites')
        inner=model.pair if type(model) is ShiftedTersoff else model
        labels=getattr(inner,'_labels',None)
        if labels is not None and any(t not in labels for t in state.types):
            raise ValueError('particle type has no covalent element mapping')
        excluded=getattr(inner,'_excluded_types',())
        active=tuple(i for i,t in enumerate(state.types) if t not in excluded)
        subset=_ActiveSites(state,active)
        owners=list(range(count));types=list(state.types);stars=[[] for _ in state.ids]
        def append(i,j,u,r):
            if len(owners)>=max_sites:raise ValueError('covalent image graph exceeds max_sites; increase it explicitly')
            vertex=len(owners);owners.append(j);types.append(state.types[j])
            stars[i].append((vertex,u,r))
        for first,second,delta,squared in image_pairs(subset,model.cutoff,limit=max_images):
            i,j=active[first],active[second]
            if not squared:raise ValueError('covalent particles overlap')
            r=sqrt(squared)
            append(i,j,tuple(-v for v in delta),r)
            append(j,i,tuple(delta),r)
        self.ids=tuple(range(len(owners)));self.types=tuple(types)
        self._covalent_centers=tuple(range(count));self._covalent_owners=tuple(owners)
        self._covalent_neighbors=tuple(tuple(row) for row in stars)+((),)*(len(owners)-count)

    def __getattr__(self,name):return getattr(self.original,name)


@dataclass(frozen=True)
class CovalentImages(_VirialPotential):
    """Sum complete SW/Tersoff image environments per primitive-cell atom.

    Nuclear images have distinct angular identities and shared forces.
    SW pair energy uses half of each directed bond; three-body stars and
    Tersoff directed environments are counted once per primary center.
    """
    model: object
    max_images: int = 100000
    max_sites: int = 100000

    def __post_init__(self):
        if type(self.model) not in COVALENT_MODELS:
            raise ValueError('covalent images require an SW or supported Tersoff energy')
        for name in ('max_images','max_sites'):
            if type(getattr(self,name)) is not int or getattr(self,name)<=0:
                raise ValueError(name+' must be a positive integer')
        _number(self.cutoff,'covalent image cutoff',positive=True)

    @property
    def cutoff(self):return self.model.cutoff

    def _evaluate(self,state,tally):
        graph=_ImageStars(state,self.model,self.max_images,self.max_sites)
        result=self.model._evaluate(graph,tally)
        return replace(result,forces=result.forces[:len(state.ids)])
