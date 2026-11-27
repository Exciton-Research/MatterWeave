"""Discrete specular reflection after drift, before the new force evaluation."""

from dataclasses import dataclass,field,replace
from math import isfinite

from .core import Cell,Evaluation
from .interactions import _number
from .potentials import _VirialPotential
from .walls import FACES


def _fold(value,velocity,lo,hi):
    width = hi-lo
    period = 2.*width
    coordinate = ((value%period)-(lo%period))%period
    if coordinate == 0.:
        return lo,abs(velocity)
    if coordinate == width:
        return hi,-abs(velocity)
    if coordinate < width:
        return lo+coordinate,velocity
    return hi-(coordinate-width),-velocity


@dataclass(frozen=True)
class ReflectingWalls(_VirialPotential):
    """Fixed Cartesian center reflections, with zero continuous force/virial.

    Single mode follows the source face order once. Fold mode handles
    arbitrary overshoot between paired planes; unpaired planes reflect once.
    """

    walls: tuple = (('zlo',0.),)
    particles: tuple = None
    mode: str = 'single'
    _pairs: tuple = field(init=False,repr=False,compare=False)
    reflects_particles = True

    def __post_init__(self):
        rows = []
        for row in self.walls:
            if len(row) != 2 or row[0] not in FACES:
                raise ValueError('reflecting walls require Cartesian face/position pairs')
            _number(row[1],'reflecting wall position')
            rows.append((row[0],float(row[1])))
        if not rows or len({row[0] for row in rows}) != len(rows):
            raise ValueError('reflecting wall faces must be nonempty and distinct')
        if self.mode not in ('single','fold'):
            raise ValueError('reflection mode must be single or fold')
        object.__setattr__(self,'walls',tuple(rows))
        mapping = dict(rows)
        pairs = []
        for i,axis in enumerate('xyz'):
            lo,hi = mapping.get(axis+'lo'),mapping.get(axis+'hi')
            if lo is not None and hi is not None:
                if lo >= hi:
                    raise ValueError('lower reflecting plane must lie below the upper plane')
                if self.mode == 'fold' and not 0. < 2.*(hi-lo) < float('inf'):
                    raise ValueError('fold reflection needs a finite positive doubled interval width')
                pairs.append((i,lo,hi))
        object.__setattr__(self,'_pairs',tuple(pairs))
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or len(set(ids)) != len(ids) or any(type(i) is not int for i in ids):
                raise ValueError('reflecting particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)

    @classmethod
    def at_edges(cls,cell,faces,**options):
        faces = tuple(faces)
        if not isinstance(cell,Cell) or any(face not in FACES for face in faces):
            raise ValueError('edge reflections need a cell and Cartesian faces')
        return cls(tuple((face,0. if face.endswith('lo') else float(cell.lengths['xyz'.index(face[0])])) for face in faces),**options)

    def validate_cell(self,cell):
        if cell is not None:
            for face,position in self.walls:
                axis = 'xyz'.index(face[0])
                if any(periodic and vector[axis] != 0. for periodic,vector in zip(cell.periodic,cell.vectors)):
                    raise ValueError('reflecting plane normals must be nonperiodic and periodic lattice vectors must be tangent')

    def _selection(self,ids):
        selected = set(ids if self.particles is None else self.particles)
        if not selected.issubset(ids):
            raise ValueError('reflecting selection contains unknown particle IDs')
        return selected

    def _evaluate(self,state,tally):
        self.validate_cell(state.cell)
        self._selection(state.ids)
        return Evaluation(0.,((0.,0.,0.),)*len(state.ids))

    def reflect(self,state):
        self.validate_cell(state.cell)
        selected = self._selection(state.ids)
        x,v = None,None
        paired = {i for i,lo,hi in self._pairs} if self.mode == 'fold' else set()
        for i,lo,hi in self._pairs if self.mode == 'fold' else ():
            for row,pid in enumerate(state.ids):
                value = state.positions[row][i] if x is None else x[row][i]
                if pid in selected and not lo <= value <= hi:
                    if x is None:
                        x,v = list(map(list,state.positions)),list(map(list,state.velocities))
                    x[row][i],v[row][i] = _fold(value,v[row][i],lo,hi)
        for face,position in self.walls:
            i = 'xyz'.index(face[0])
            if i in paired:
                continue
            for row,pid in enumerate(state.ids):
                value = state.positions[row][i] if x is None else x[row][i]
                crosses = value < position if face.endswith('lo') else value > position
                if pid in selected and crosses:
                    if x is None:
                        x,v = list(map(list,state.positions)),list(map(list,state.velocities))
                    x[row][i] = position+(position-value) if face.endswith('lo') else position-(value-position)
                    v[row][i] = -v[row][i]
        if x is None:
            return state
        if not all(isfinite(a) for row in x for a in row):
            raise ValueError('reflected coordinates exceed the finite range')
        return replace(state,positions=x,velocities=v)

    def reflect_arrays(self,positions,velocities,cell,*,masses=None,step=0):
        import numpy as np
        self.validate_cell(cell)
        selected = self._selection(range(len(positions)))
        chosen = np.array([i in selected for i in range(len(positions))])
        x,v,changed = positions,velocities,False
        paired = {i for i,lo,hi in self._pairs} if self.mode == 'fold' else set()
        for i,lo,hi in self._pairs if self.mode == 'fold' else ():
            mask = chosen & ((x[:,i] < lo) | (x[:,i] > hi))
            if np.any(mask):
                if not changed:
                    x,v,changed = x.copy(),v.copy(),True
                width,period = hi-lo,2.*(hi-lo)
                coordinate = np.remainder(np.remainder(x[mask,i],period)-(lo%period),period)
                reflected = np.where(coordinate <= width,lo+coordinate,hi-(coordinate-width))
                speed = np.where(coordinate < width,v[mask,i],-v[mask,i])
                speed = np.where(coordinate == 0.,abs(v[mask,i]),speed)
                speed = np.where(coordinate == width,-abs(v[mask,i]),speed)
                x[mask,i],v[mask,i] = reflected,speed
        for face,position in self.walls:
            i = 'xyz'.index(face[0])
            if i in paired:
                continue
            mask = chosen & ((x[:,i] < position) if face.endswith('lo') else (x[:,i] > position))
            if np.any(mask):
                if not changed:
                    x,v,changed = x.copy(),v.copy(),True
                x[mask,i] = (position+(position-x[mask,i]) if face.endswith('lo') else
                             position-(x[mask,i]-position))
                v[mask,i] *= -1.
        if changed and not np.isfinite(x).all():
            raise ValueError('reflected coordinates exceed the finite range')
        return x,v


def reflect_state(state,potentials):
    for potential in potentials:
        if isinstance(potential,ReflectingWalls):
            state = potential.reflect(state)
    return state
