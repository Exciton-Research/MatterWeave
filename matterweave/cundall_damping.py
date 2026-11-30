"""Ordered Cundall damping of supplied sphere forces and torques."""

from dataclasses import dataclass,field
from fractions import Fraction
from itertools import islice
from math import isfinite

from .core import Evaluation,vector
from .interactions import _number
from .sphere_rotational_drag import SphereRotationalDrag


def _rounded(terms,quantity,*,prefix='Cundall'):
    total=Fraction(0)
    for values in terms:
        term=Fraction(1)
        for value in values:term*=Fraction(float(value))
        total+=term
    try:result=float(total)
    except OverflowError as exc:raise ValueError(prefix+' '+quantity+' is not representable') from exc
    if not isfinite(result):raise ValueError(prefix+' '+quantity+' is not representable')
    return result


def _rows(values,count,quantity):
    try:
        rows=tuple(islice(iter(values),count+1))
        if len(rows)!=count:raise ValueError('Cundall '+quantity+' requires one vector per particle')
        normalized=tuple(tuple(islice(iter(row),4)) for row in rows)
        for row in normalized:
            for value in row:_number(value,'Cundall '+quantity)
        return tuple(map(vector,normalized))
    except TypeError as exc:raise ValueError('Cundall '+quantity+' requires vectors') from exc


def _sign(force,velocity):
    # The source treats an exact zero product as positive. Test signs
    # without multiplication so a negative product cannot underflow to -0.
    return -1. if force and velocity and (force<0.)!=(velocity<0.) else 1.


@dataclass(frozen=True)
class CundallResponse:
    """Updated arrays, ideal removed power and power of the rounded update."""
    forces: tuple
    torques: tuple
    damping_power: float
    removed_power: float
    ids: tuple


@dataclass(frozen=True)
class CundallDamping:
    """Modify supplied forces/torques in their current coordinate basis.

    F[k] becomes F[k]*(1-gamma_linear*scale*sign(F[k]*v[k]));
    torque uses gamma_angular and angular velocity. Signed coefficients
    are allowed. Use apply for supplied arrays, or place this modifier in an ordered
    native potential sequence to damp only its preceding terms.
    Arrays contain every particle in State order; particles selects IDs.
    """
    gamma_linear: float = .8
    gamma_angular: float = .8
    particles: tuple = None
    type_scales: tuple = ()
    scale: object = None
    parameters: tuple = ()
    max_atoms: int = 1000000
    max_operations: int = 10000000
    _scaling: object = field(init=False,repr=False,compare=False)

    dynamics_only=True
    velocity_dependent=True
    requires_spheres=True
    force_modifier=True

    def __post_init__(self):
        _number(self.gamma_linear,'Cundall linear coefficient');_number(self.gamma_angular,'Cundall angular coefficient')
        scaling=SphereRotationalDrag(1. if self.gamma_linear or self.gamma_angular else 0.,particles=self.particles,type_scales=self.type_scales,scale=self.scale,parameters=self.parameters,max_atoms=self.max_atoms,max_operations=self.max_operations)
        for name in ('particles','type_scales','scale','parameters','max_atoms','max_operations'):object.__setattr__(self,name,getattr(scaling,name))
        object.__setattr__(self,'gamma_linear',float(self.gamma_linear));object.__setattr__(self,'gamma_angular',float(self.gamma_angular));object.__setattr__(self,'_scaling',scaling)

    def apply(self,state,forces,torques=None):
        """Return damped arrays with ideal and measured power diagnostics.

        Force and coefficient products remain exact through subtraction,
        before rounding each final component once. All returned components
        and both power diagnostics must be representable finite numbers.
        Zero coefficients skip evaluation of particle scale expressions.
        """
        forces,torques,ideal,measured,selected=self._arrays(state,forces,torques,True)
        return CundallResponse(forces,torques,_rounded(ideal,'damping power'),_rounded(measured,'removed power'),selected)

    def _modify_forces(self,state,forces,torques):
        return self._arrays(state,forces,torques,False)[:2]

    def evaluate(self,state):
        """Evaluate alone against zero initial force and torque arrays."""
        zero=((0.,)*3,)*len(state.ids);forces,torques=self._modify_forces(state,zero,zero)
        return Evaluation(0.,forces,torques=torques)

    def evaluate_with_virial(self,state):
        result=self.evaluate(state)
        return Evaluation(result.energy,result.forces,(0.,)*6,torques=result.torques)

    def _arrays(self,state,forces,torques,diagnostics):
        if len(state.ids)>self.max_atoms:raise ValueError('Cundall particle count exceeds max_atoms')
        indices=self._scaling._owners(state);work=6+(len(self._scaling._formula.instructions) if self._scaling._formula is not None else 0)
        if len(indices)*work>self.max_operations:raise ValueError('Cundall work exceeds max_operations')
        forces=_rows(forces,len(state.ids),'forces');torques=((0.,)*3,)*len(state.ids) if torques is None else _rows(torques,len(state.ids),'torques');updated=[list(forces),list(torques)];table=dict(self.type_scales);scales=tuple(self._scaling._scale_at(state,i,table) for i in indices) if self.gamma_linear or self.gamma_angular else (1.,)*len(indices);ideal=[];measured=[]
        for gamma,old,velocities,new in zip((self.gamma_linear,self.gamma_angular),(forces,torques),(state.velocities,state.angular_velocities),updated):
            if not gamma:continue
            for i,scale in zip(indices,scales):
                row=[]
                for force,velocity in zip(old[i],velocities[i]):
                    sign=_sign(force,velocity);value=_rounded(((force,),(-gamma,scale,sign,force)),'force/torque');row.append(value)
                    if diagnostics:ideal.append((gamma,scale,abs(force),abs(velocity)));measured.extend(((force,velocity),(-value,velocity)))
                new[i]=tuple(row)
        selected={state.ids[i] for i in indices}
        return tuple(updated[0]),tuple(updated[1]),ideal,measured,tuple(pid for pid in state.ids if pid in selected)


def cundall_damping(state,forces,torques=None,*,gamma_linear=.8,gamma_angular=.8,**options):
    """Apply one explicit Cundall force/torque correction."""
    return CundallDamping(gamma_linear,gamma_angular,**options).apply(state,forces,torques)
