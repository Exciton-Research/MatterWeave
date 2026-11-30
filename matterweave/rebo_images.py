"""Complete three-hop periodic REBO environments with projected owner forces."""

from dataclasses import dataclass,field,replace
from math import isfinite

from .core import State,Cell
from .neighbors import image_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .rebo import REBO,_Environment


class _Positions:
    def __init__(self,state,positions,rows,cell):
        self.ids=tuple(state.ids[i] for i in rows)
        self.positions=tuple(positions[i] for i in rows);self.cell=cell


class _Halo:
    def __init__(self,state,model,max_images,max_sites,*,chemical_cutoff=None,long_cutoff=None):
        count=len(state.ids)
        if count>max_sites:raise ValueError('REBO image graph exceeds max_sites')
        try:labels=tuple(model._labels[t] for t in state.types)
        except KeyError as exc:raise ValueError('particle type has no hydrocarbon element mapping') from exc
        active=tuple(i for i,label in enumerate(labels) if label is not None)
        # NPT can supply NumPy scalar tilts. Use identical scalar arithmetic
        # before and after JSON checkpoint reconstruction.
        positions=[tuple(map(float,row)) for row in state.positions]
        cell=Cell(tuple(map(float,state.cell.lengths)),tuple(map(float,state.cell.tilts)),state.cell.periodic)
        for i in active:
            fractional=cell.fractional(positions[i])
            if not all(map(isfinite,fractional)):raise ValueError('REBO image coordinates exceed the finite range')
            positions[i]=cell.cartesian(tuple(v-round(v) if periodic else v for v,periodic in zip(fractional,cell.periodic)))
        subset=_Positions(state,positions,active,cell);stars=[[] for i in state.ids]
        chemical_cutoff=model.cutoff if chemical_cutoff is None else chemical_cutoff
        for first,second,delta,squared,shift in image_pairs(subset,chemical_cutoff,limit=max_images,with_shifts=True):
            i,j=active[first],active[second]
            if squared>=model._parameters.p('rcmax',labels[i],labels[j])**2:continue
            if not squared:raise ValueError('hydrocarbon models do not allow overlapping included atoms')
            stars[i].append((j,shift));stars[j].append((i,tuple(-n for n in shift)))
        vertices=[(i,(0,0,0)) for i in range(count)];seen=set(vertices)
        frontier=[vertices[i] for i in active]
        if long_cutoff is not None:
            for first,second,delta,squared,shift in image_pairs(subset,long_cutoff,limit=max_images,with_shifts=True):
                i,j=active[first],active[second]
                a,b=labels[i],labels[j]
                if squared>=(model.cutoff_scale*model._parameters.p('sigma',a,b))**2:continue
                for vertex in ((j,shift),(i,tuple(-n for n in shift))):
                    if vertex in seen:continue
                    if len(vertices)>=max_sites:raise ValueError('REBO image graph exceeds max_sites; increase it explicitly')
                    seen.add(vertex);vertices.append(vertex);frontier.append(vertex)
        # The conjugation at the far endpoint needs its neighbor's complete
        # coordination: I-J-L-N, three chemical bonds from a primary center.
        for layer in range(3):
            following=[]
            for owner,translation in frontier:
                for neighbor,relative in stars[owner]:
                    vertex=neighbor,tuple(a+b for a,b in zip(translation,relative))
                    if vertex in seen:continue
                    if len(vertices)>=max_sites:raise ValueError('REBO image graph exceeds max_sites; increase it explicitly')
                    seen.add(vertex);vertices.append(vertex);following.append(vertex)
            frontier=following
        world=list(positions)
        for owner,translation in vertices[count:]:
            displacement=cell.cartesian(translation)
            world.append(tuple(x+d for x,d in zip(positions[owner],displacement)))
        self._state=State(range(len(vertices)),(1.,)*len(vertices),world,((0.,)*3,)*len(vertices),
            types=tuple(state.types[owner] for owner,translation in vertices))
        self._rebo_centers=count;self._rebo_owners=tuple(owner for owner,translation in vertices)

    def __getattr__(self,name):return getattr(self._state,name)


class _ImageEnvironment(_Environment):
    def __init__(self,state,labels,parameters,cutoff):
        super().__init__(state,labels,parameters,cutoff)
        projected,self._self_leaves=[],[];owners=state._rebo_owners
        for i,j,delta,vector in self.leaves:
            a,b=owners[i],owners[j]
            if a==b:self._self_leaves.append((delta,vector))
            else:projected.append((a,b,delta,vector))
        self.leaves=projected

    def energy(self):
        count=self.state._rebo_centers
        inside=((i,j) for i,j in self.pairs if i<count and j<count)
        crossing=((i,j) for i,j in self.pairs if (i<count)!=(j<count))
        return super().energy(inside)+.5*super().energy(crossing)

    def add_direct(self,forces,tally):
        if tally is not None:
            for delta,vector in self._self_leaves:_add_outer(tally,delta,tuple(-x.gradient for x in vector))


class _ImageREBO:
    """Read-only model view reusing the existing analytic force evaluator."""
    _environment=_ImageEnvironment
    _evaluate=REBO._evaluate

    def __init__(self,model):self.model=model
    def __getattr__(self,name):return getattr(self.model,name)


@dataclass(frozen=True)
class REBOImages(_VirialPotential):
    """Complete periodic REBO environments, with distinct image vertices.

    Intracell bonds count once; bonds to translated neighbors count half
    from each primary endpoint. Halo energy is not added independently.
    """
    model: object
    max_images: int = 100000
    max_sites: int = 100000
    _engine: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if type(self.model) is not REBO:raise ValueError('REBO images require a native second-generation REBO model')
        for name in ('max_images','max_sites'):
            if type(getattr(self,name)) is not int or getattr(self,name)<=0:raise ValueError(name+' must be a positive integer')
        object.__setattr__(self,'_engine',_ImageREBO(self.model))

    @property
    def cutoff(self):return self.model.cutoff

    def _evaluate(self,state,tally):
        cell=state.cell
        if cell is None or not any(cell.periodic):return self.model._evaluate(state,tally)
        # No image can be repeated within a complete three-hop environment.
        if min(h for h,p in zip(cell.face_heights,cell.periodic) if p)>=6*self.cutoff:
            return self.model._evaluate(state,tally)
        graph=_Halo(state,self.model,self.max_images,self.max_sites)
        result=self._engine._evaluate(graph,tally)
        return replace(result,forces=result.forces[:len(state.ids)])
