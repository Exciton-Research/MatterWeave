"""Diffuse, Maxwell and Cercignani-Lampis wall scattering in reduced units."""

from dataclasses import dataclass,replace
from math import cos,hypot,isfinite,log,pi,sin,sqrt
from numbers import Real,Integral
from random import Random

from .interactions import _number
from .reflection import ReflectingWalls
from .region_geometry import _vector


def _uniform(random):
    # Exactly representable half-integer sampling gives 0<u<1 without
    # replacing a zero logarithm draw by an artificial large velocity.
    return (random.getrandbits(52)+.5)/2**52


@dataclass(frozen=True)
class ThermalWalls(ReflectingWalls):
    """One-pass stochastic center scattering with deterministic per-ID draws.

    A model has one temperature, conveyor velocity and accommodation;
    separate models provide different properties on different planes.
    """

    temperature: float = 1.
    seed: int = 1
    method: str = 'diffusive'
    velocity: tuple = (0.,0.,0.)
    accommodation: object = 1.

    def __post_init__(self):
        super().__post_init__()
        if self.mode != 'single':
            raise ValueError('thermal scattering uses single-pass collision backtracking, not fold mode')
        _number(self.temperature,'wall temperature',nonnegative=True)
        object.__setattr__(self,'temperature',float(self.temperature))
        if type(self.seed) is not int or self.seed <= 0:
            raise ValueError('thermal walls need a positive integer seed')
        if self.method == 'ccl':
            object.__setattr__(self,'method','cll')
        if self.method not in ('diffusive','maxwell','cll'):
            raise ValueError('thermal method must be diffusive, maxwell or cll')
        object.__setattr__(self,'velocity',_vector(self.velocity,'wall velocity'))
        if any(self.velocity['xyz'.index(face[0])] != 0. for face,position in self.walls):
            raise ValueError('thermal wall velocity must be tangential to every selected face')
        if self.method == 'cll':
            values = ((self.accommodation,)*3 if isinstance(self.accommodation,Real) else tuple(self.accommodation))
            if len(values) != 3:
                raise ValueError('CLL requires three Cartesian accommodation coefficients')
            for value in values:
                _number(value,'CLL accommodation',nonnegative=True)
            normal_axes = {'xyz'.index(face[0]) for face,position in self.walls}
            if any(value > (1. if i in normal_axes else 2.) for i,value in enumerate(values)):
                raise ValueError('CLL normal accommodation must lie in [0,1] and tangential accommodation in [0,2]')
            object.__setattr__(self,'accommodation',tuple(map(float,values)))
        else:
            _number(self.accommodation,'accommodation',nonnegative=True)
            if self.accommodation > 1. or (self.method == 'diffusive' and self.accommodation != 1.):
                raise ValueError('diffusive reflection has full accommodation; Maxwell accommodation lies between zero and one')
            object.__setattr__(self,'accommodation',float(self.accommodation))

    @staticmethod
    def _clock(step):
        if type(step) is not int or step < 0:
            raise ValueError('thermal scattering needs a nonnegative integer step')

    def _sample(self,incident,mass,face,particle_id,step):
        axis = 'xyz'.index(face[0])
        sign = 1. if face.endswith('lo') else -1.
        random = Random(f'matterweave-thermal-walls/v1/{self.seed}/{step}/{face}/{int(particle_id)}')
        diffuse = self.method == 'diffusive' or (self.method == 'maxwell' and _uniform(random) < self.accommodation)
        if self.method == 'maxwell' and not diffuse:
            return tuple(-v if i == axis else v for i,v in enumerate(incident))
        if self.method == 'cll' and self.accommodation == (0.,0.,0.):
            return tuple(sign*abs(v) if i == axis else v for i,v in enumerate(incident))
        theta = self.temperature/float(mass)
        if not isfinite(theta):
            raise ValueError('wall temperature divided by particle mass exceeds the finite range')
        radius = sqrt(-2.*log(_uniform(random)))
        angle = 2.*pi*_uniform(random)
        z0,z1 = radius*cos(angle),radius*sin(angle)
        normal_radius = sqrt(-2.*log(_uniform(random)))
        normal_angle = 2.*pi*_uniform(random)
        z2,z3 = normal_radius*cos(normal_angle),normal_radius*sin(normal_angle)
        tangents = [i for i in range(3) if i != axis]
        outgoing = list(incident)
        if diffuse or (self.method == 'cll' and self.accommodation == (1.,1.,1.)):
            scale = sqrt(theta)
            for i,z in zip(tangents,(z0,z1)):
                outgoing[i] = self.velocity[i]+scale*z
            outgoing[axis] = sign*scale*normal_radius
        else:
            for i,z in zip(tangents,(z0,z1)):
                alpha = self.accommodation[i]
                outgoing[i] = ((1.-alpha)*incident[i]+alpha*self.velocity[i]+sqrt(alpha*(2.-alpha)*theta)*z
                               if alpha else incident[i])
            alpha = self.accommodation[axis]
            retained = sqrt(1.-alpha)*abs(incident[axis])
            scale = sqrt(alpha*theta)
            outgoing[axis] = sign*hypot(retained+scale*z2,scale*z3)
        if not all(map(isfinite,outgoing)):
            raise ValueError('thermal outgoing velocity exceeds the finite range')
        return tuple(outgoing)

    def sample_velocity(self,incident,mass,face,particle_id,step):
        """Sample a conditional outgoing velocity without moving a particle."""
        incident = _vector(incident,'incident velocity')
        _number(mass,'particle mass',positive=True)
        self._clock(step)
        if face not in dict(self.walls) or isinstance(particle_id,bool) or not isinstance(particle_id,Integral):
            raise ValueError('sampling needs a configured face and an integer particle ID')
        axis = 'xyz'.index(face[0])
        if incident[axis]*(1. if face.endswith('lo') else -1.) >= 0.:
            raise ValueError('incident velocity must point through the wall')
        return self._sample(incident,mass,face,particle_id,step)

    def _collision(self,point,incident,mass,face,position,particle_id,step):
        axis = 'xyz'.index(face[0])
        speed = incident[axis]
        elapsed = (point[axis]-position)/speed if speed else -1.
        if elapsed < 0. or not isfinite(elapsed):
            raise ValueError('thermal backtracking requires a finite incident velocity directed through the crossed plane')
        outgoing = self._sample(incident,mass,face,particle_id,step)
        x = tuple(position+outgoing[i]*elapsed if i == axis else
                  (point[i]-incident[i]*elapsed)+outgoing[i]*elapsed for i in range(3))
        if not all(map(isfinite,x)):
            raise ValueError('thermal reflected coordinates exceed the finite range')
        return x,outgoing

    def reflect(self,state):
        self._clock(state.step)
        self.validate_cell(state.cell)
        selected = self._selection(state.ids)
        x,v = None,None
        for face,position in self.walls:
            axis = 'xyz'.index(face[0])
            for row,pid in enumerate(state.ids):
                point = state.positions[row] if x is None else x[row]
                crosses = point[axis] < position if face.endswith('lo') else point[axis] > position
                if pid in selected and crosses:
                    if x is None:
                        x,v = list(state.positions),list(state.velocities)
                    x[row],v[row] = self._collision(point,v[row],state.masses[row],face,position,pid,state.step)
        return state if x is None else replace(state,positions=x,velocities=v)

    def reflect_arrays(self,positions,velocities,cell,*,masses=None,step=0):
        import numpy as np
        self._clock(step)
        self.validate_cell(cell)
        selected = self._selection(range(len(positions)))
        if masses is None:
            raise ValueError('thermal reflection requires particle masses')
        mass = np.broadcast_to(np.asarray(masses,dtype=float).reshape(-1),(len(positions),))
        if not np.isfinite(mass).all() or np.any(mass <= 0.):
            raise ValueError('thermal reflection requires finite positive masses')
        chosen = np.array([i in selected for i in range(len(positions))])
        x,v,changed = positions,velocities,False
        for face,position in self.walls:
            axis = 'xyz'.index(face[0])
            rows = np.flatnonzero(chosen & ((x[:,axis] < position) if face.endswith('lo') else (x[:,axis] > position)))
            if len(rows) and not changed:
                x,v,changed = x.copy(),v.copy(),True
            for row in rows:
                x[row],v[row] = self._collision(tuple(map(float,x[row])),tuple(map(float,v[row])),
                    float(mass[row]),face,position,int(row),step)
        return x,v
