"""Complete periodic screening/density graphs for MEAM, MS and spline fits."""

from dataclasses import dataclass,replace
from math import isfinite,sqrt

from .core import Cell,State
from .meam import MEAM
from .meam_multistate import MSMEAM
from .meam_spline import SplineMEAM
from .neighbors import image_pairs
from .potentials import _VirialPotential
from .rebo_images import _Positions


class _ScreeningGraph:
    def __init__(self,state,model,radius,max_images,max_sites):
        count=len(state.ids)
        if count>max_sites:raise ValueError('MEAM image graph exceeds max_sites')
        try:labels=tuple(model._labels[t] for t in state.types)
        except KeyError as exc:raise ValueError('particle type has no MEAM element mapping') from exc
        active=tuple(i for i,t in enumerate(labels) if t is not None)
        positions=[tuple(map(float,row)) for row in state.positions]
        cell=Cell(tuple(map(float,state.cell.lengths)),tuple(map(float,state.cell.tilts)),state.cell.periodic)
        for i in active:
            f=cell.fractional(positions[i])
            if not all(map(isfinite,f)):raise ValueError('MEAM image coordinates exceed the finite range')
            positions[i]=cell.cartesian(tuple(v-round(v) if periodic else v for v,periodic in zip(f,cell.periodic)))
        subset=_Positions(state,positions,active,cell)
        vertices=[(i,(0,0,0)) for i in range(count)];seen=set(vertices)
        for first,second,delta,squared,shift in image_pairs(subset,radius,limit=max_images,with_shifts=True):
            i,j=active[first],active[second]
            if not squared:raise ValueError('MEAM images do not allow overlapping included atoms')
            for vertex in ((j,shift),(i,tuple(-n for n in shift))):
                if vertex in seen:continue
                if len(vertices)>=max_sites:raise ValueError('MEAM image graph exceeds max_sites; increase it explicitly')
                seen.add(vertex);vertices.append(vertex)
        world=list(positions)
        for owner,shift in vertices[count:]:
            delta=cell.cartesian(shift);world.append(tuple(x+d for x,d in zip(positions[owner],delta)))
        self._state=State(range(len(world)),(1.,)*len(world),world,((0.,)*3,)*len(world),
            types=tuple(state.types[owner] for owner,shift in vertices))
        self._meam_centers=count;self._meam_owners=tuple(owner for owner,shift in vertices)
        pairs=[]
        for i in active:
            for j in range(i+1,len(world)):
                if labels[self._meam_owners[j]] is None:continue
                delta=self._state.displacement(i,j);squared=sum(x*x for x in delta)
                if squared<radius*radius:pairs.append((i,j,delta,squared))
        self._meam_pairs=tuple(pairs)

    def __getattr__(self,name):return getattr(self._state,name)


@dataclass(frozen=True)
class MEAMImages(_VirialPotential):
    """Periodic MEAM families with unique image screeners and primary densities."""
    model: object
    max_images: int = 100000
    max_sites: int = 100000

    def __post_init__(self):
        if type(self.model) not in (MEAM,MSMEAM,SplineMEAM):raise ValueError('MEAM images require a conventional, multi-state or spline MEAM model')
        for name in ('max_images','max_sites'):
            if type(getattr(self,name)) is not int or getattr(self,name)<=0:raise ValueError(name+' must be a positive integer')

    @property
    def cutoff(self):return self.model.cutoff

    def _evaluate(self,state,tally):
        cell=state.cell
        if cell is None or not any(cell.periodic):return self.model._evaluate(state,tally)
        radius=self.cutoff
        if type(self.model) in (MEAM,MSMEAM):radius*=sqrt(max(max(row) for row in self.model._parameters.bounds))
        if min(h for h,p in zip(cell.face_heights,cell.periodic) if p)>=2*radius:return self.model._evaluate(state,tally)
        graph=_ScreeningGraph(state,self.model,radius,self.max_images,self.max_sites)
        result=self.model._evaluate(graph,tally)
        return replace(result,forces=result.forces[:len(state.ids)])
