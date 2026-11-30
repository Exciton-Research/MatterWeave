"""Complete AIREBO image graphs with screened long pairs and torsions."""

from dataclasses import dataclass,field,replace

from .airebo import AIREBO,AIREBOMorse,AIREBOBC,_AdaptiveEnvironment
from .potentials import _VirialPotential
from .rebo import _Environment
from .rebo_images import _Halo,_ImageEnvironment,_ImageREBO


class _AdaptiveImageEnvironment(_ImageEnvironment,_AdaptiveEnvironment):
    def _long_candidates(self,state,cutoff):
        for i in range(state._rebo_centers):
            for j in range(i+1,len(state.ids)):
                delta=state.displacement(i,j);squared=sum(x*x for x in delta)
                if squared<cutoff*cutoff:yield i,j,delta,squared

    def _pair_weight(self,i,j):
        count=self.state._rebo_centers
        return 1. if i<count and j<count else .5 if (i<count)!=(j<count) else 0.

    def energy(self):
        count=self.state._rebo_centers
        def selected(pairs,crossing):
            return ((i,j) for i,j in pairs if (i<count)!=(j<count)) if crossing else (
                (i,j) for i,j in pairs if i<count and j<count)
        total=0.
        for crossing,weight in ((False,1.),(True,.5)):
            total+=weight*_Environment.energy(self,selected(self.pairs,crossing))
            if self.p.lj:total+=weight*self.long_energy(selected(self.long_pairs,crossing))
            if self.p.torsion:total+=weight*self.torsion_energy(selected(self.pairs,crossing))
        return total+self.direct_energy

    def _add_pair_force(self,i,j,force):
        owners=self.state._rebo_owners;a,b=owners[i],owners[j]
        if a!=b:super()._add_pair_force(a,b,force)

    def add_direct(self,forces,tally):
        _ImageEnvironment.add_direct(self,forces,tally)
        _AdaptiveEnvironment.add_direct(self,forces,tally)


class _ImageAIREBO(_ImageREBO):
    _environment=_AdaptiveImageEnvironment


@dataclass(frozen=True)
class AIREBOImages(_VirialPotential):
    """Periodic AIREBO/AIREBO-M/AIREBO-BC with complete chemical contexts."""
    model: object
    max_images: int = 100000
    max_sites: int = 100000
    _engine: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if type(self.model) not in (AIREBO,AIREBOMorse,AIREBOBC):raise ValueError('AIREBO images require a native adaptive hydrocarbon model')
        for name in ('max_images','max_sites'):
            if type(getattr(self,name)) is not int or getattr(self,name)<=0:raise ValueError(name+' must be a positive integer')
        object.__setattr__(self,'_engine',_ImageAIREBO(self.model))

    @property
    def cutoff(self):return self.model.cutoff

    def _evaluate(self,state,tally):
        cell=state.cell;model=self.model
        if cell is None or not any(cell.periodic):return model._evaluate(state,tally)
        chemical=max(model._parameters.p('rcmax',a,b) for a,b in ((0,0),(0,1),(1,1)))
        reach=self.cutoff+3*chemical if model.lj else 3*chemical
        if min(h for h,p in zip(cell.face_heights,cell.periodic) if p)>=2*reach:return model._evaluate(state,tally)
        graph=_Halo(state,model,self.max_images,self.max_sites,chemical_cutoff=chemical,
            long_cutoff=self.cutoff if model.lj else None)
        result=self._engine._evaluate(graph,tally)
        return replace(result,forces=result.forces[:len(state.ids)])
