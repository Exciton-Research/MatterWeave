"""Native fixed region confinement composed with analytic or user wall laws."""

from dataclasses import dataclass
from math import floor,fsum,isfinite

from .core import Cell,Evaluation
from .potentials import _VirialPotential
from .pressure import _add_outer
from .regions import REGIONS,region_from_spec
from .walls import PlanarWall
from .wall_table import TabulatedWall
from .wall_expression import ExpressionWall


@dataclass(frozen=True)
class RegionWall(_VirialPotential):
    region: object
    wall: object = PlanarWall()
    particles: tuple = None
    virial_mode: str = 'wall'

    def __post_init__(self):
        if isinstance(self.region,dict):
            object.__setattr__(self,'region',region_from_spec(self.region))
        if type(self.region) not in tuple(REGIONS.values()):
            raise ValueError('region wall needs a supported fixed region')
        if isinstance(self.wall,dict):
            if self.wall.get('style') not in ('planar_wall','tabulated_wall','expression_wall'):
                raise ValueError('region radial law must be a planar, tabulated or expression wall')
            from .native import potential_from_spec
            object.__setattr__(self,'wall',potential_from_spec(self.wall))
        if type(self.wall) not in (PlanarWall,TabulatedWall,ExpressionWall):
            raise ValueError('region radial law must be a planar, tabulated or expression wall')
        if (self.wall.particles is not None or self.wall.position != 0. or self.wall.face != 'zlo'
                or self.wall.virial_mode != 'wall' or self.wall.allow_periodic):
            raise ValueError('nested wall laws supply radial parameters only; set geometry, selection and virial_mode on RegionWall')
        if self.virial_mode not in ('wall','position','none'):
            raise ValueError('region virial_mode must be wall, position or none')
        if self.particles is not None:
            ids = tuple(self.particles)
            if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('region particles must be distinct integer IDs')
            object.__setattr__(self,'particles',ids)

    def _evaluate(self,state,tally):
        selected = set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):
            raise ValueError('region selection contains unknown particle IDs')
        colloid = type(self.wall) is PlanarWall and self.wall.method == 'colloid'
        if colloid and (state.radii is None or any(state.radii[i] <= 0. for i,pid in enumerate(state.ids) if pid in selected)):
            raise ValueError('colloid region walls require positive selected particle radii')
        cell = (Cell(tuple(map(float,state.cell.lengths)),tuple(map(float,state.cell.tilts)),state.cell.periodic)
                if state.cell is not None else None)
        energies,forces = [],[]
        lower = [0.]*3 if tally is not None and self.virial_mode == 'position' else None
        for i,(pid,x) in enumerate(zip(state.ids,state.positions)):
            contributions = []
            if pid in selected:
                point = tuple(map(float,x))
                if cell is not None and any(cell.periodic):
                    fractional = cell.fractional(point)
                    images = tuple(floor(a) if p else 0 for a,p in zip(fractional,cell.periodic))
                    if any(images):
                        point = cell.cartesian(tuple(a-n for a,n in zip(fractional,images)))
                for distance,normal in self.region.contacts(point,step=state.step):
                    if not isfinite(distance):
                        raise ValueError('region distance exceeds the finite range')
                    radius = float(state.radii[i]) if colloid else None
                    if colloid and distance <= radius:
                        raise ValueError('colloid surface touches or penetrates region wall')
                    if distance >= self.wall.cutoff:
                        continue
                    energy,radial = self.wall.energy_force(distance,radius=radius)
                    if normal is None:
                        if radial != 0.:
                            raise ValueError('active region surface normal is undefined at a symmetry or medial point')
                        normal = (0.,0.,0.)
                    force = tuple(radial*a for a in normal)
                    contributions.append(force)
                    energies.append(energy)
                    if tally is not None and self.virial_mode != 'none':
                        branch = point if self.virial_mode == 'position' else tuple(distance*a for a in normal)
                        _add_outer(tally,branch,force)
                        if lower is not None:
                            for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                                lower[k] += branch[a]*force[b]
            forces.append(tuple(fsum(f[a] for f in contributions) for a in range(3)))
        try:
            energy = fsum(energies)
        except ArithmeticError as exc:
            raise ValueError('region energy exceeds the finite range') from exc
        if not isfinite(energy) or not all(isfinite(v) for f in forces for v in f):
            raise ValueError('region energy or force exceeds the finite range')
        return Evaluation(energy,tuple(forces),virial_lower=tuple(lower) if lower is not None else None)

    def reaction_force(self,state):
        return tuple(-fsum(f[a] for f in self.evaluate(state).forces) for a in range(3))

    def driving_derivative(self,state):
        """Explicit dU/dstep, equal to force dotted with wall velocity/step."""
        from .region_boolean import contact_events,has_motion
        if not has_motion(self.region):
            return 0.
        self.evaluate(state)
        terms = []
        cell = (Cell(tuple(map(float,state.cell.lengths)),tuple(map(float,state.cell.tilts)),state.cell.periodic)
                if state.cell is not None else None)
        selected=set(state.ids if self.particles is None else self.particles)
        for i,(pid,point) in enumerate(zip(state.ids,state.positions)):
            if pid not in selected:
                continue
            point = tuple(map(float,point))
            if cell is not None and any(cell.periodic):
                fractional = cell.fractional(point)
                images = tuple(floor(x) if p else 0 for x,p in zip(fractional,cell.periodic))
                if any(images):
                    point = cell.cartesian(tuple(x-i for x,i in zip(fractional,images)))
            for distance,normal,velocity in contact_events(self.region,point,step=state.step):
                if distance>=self.wall.cutoff:continue
                radius=state.radii[i] if type(self.wall) is PlanarWall and self.wall.method=='colloid' else None
                radial=self.wall.energy_force(distance,radius=radius)[1]
                if normal is not None:terms.extend(radial*n*v for n,v in zip(normal,velocity))
        try:
            value = fsum(terms)
        except ArithmeticError as exc:
            raise ValueError('region driving work exceeds the finite range') from exc
        if not isfinite(value):
            raise ValueError('region driving work exceeds the finite range')
        return value
