"""Collective torque drive distributed through center forces and orbital inertia."""

from dataclasses import dataclass,field,replace
from fractions import Fraction
from itertools import islice
from numbers import Integral
from types import SimpleNamespace
from typing import NamedTuple

from .core import Evaluation
from .expressions import RadialExpression
from .group_rotation import _principal_axes
from .interactions import _number
from .mass_rotation import inertia_tensor,angular_momentum
from .potentials import _VirialPotential
from .structure import _positive_integer


def _float(value):
    try:return float(value)
    except OverflowError as exc:raise ValueError('group torque response exceeds the finite range') from exc


def _cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def _solve(vector,scale,eigenvalues,axes,tolerance):
    result=[Fraction(0)]*3;rank=0;largest=max(eigenvalues)
    for value,axis in zip(eigenvalues,axes):
        if not value or value<tolerance*largest:continue
        rank+=1;coefficient=sum((Fraction(a)*v for a,v in zip(axis,vector)),Fraction(0))/(Fraction(scale)*Fraction(value))
        for k,a in enumerate(axis):result[k]+=Fraction(a)*coefficient
    return tuple(result),rank


class GroupTorqueResponse(NamedTuple):
    center: tuple
    requested_torque: tuple
    applied_torque: tuple
    residual_torque: tuple
    angular_velocity: tuple
    angular_acceleration: tuple
    forces: tuple
    rank: int
    power: float


@dataclass(frozen=True)
class GroupTorqueDrive(_VirialPotential):
    """Apply a collective torque plus the source rigid-rotation acceleration.

    The inertia and angular momentum use unwrapped centers, excluding
    intrinsic particle spin. Singular inertia directions are projected.
    """
    torque: tuple
    particles: tuple = None
    eigen_tolerance: float = 1e-12
    virial_mode: str = 'none'
    parameters: tuple = ()
    max_atoms: int = 1000000
    _formulas: tuple = field(init=False,repr=False,compare=False)
    velocity_dependent=True
    dynamics_only=True

    def __post_init__(self):
        try:values=tuple(islice(iter(self.torque),4))
        except TypeError as exc:raise ValueError('group torque needs three components') from exc
        if len(values)!=3:raise ValueError('group torque needs three components')
        parameters=RadialExpression('0',self.parameters,coordinate='s').parameters;formulas=[];normalized=[]
        for value in values:
            if isinstance(value,str):
                formula=RadialExpression(value,parameters,coordinate='s')
                if any(op=='rc' for op,args in formula.instructions):raise ValueError('group torque expressions do not define rc')
                formulas.append(formula);normalized.append(value)
            else:_number(value,'group torque component');formulas.append(None);normalized.append(float(value))
        _number(self.eigen_tolerance,'group torque eigenvalue tolerance',nonnegative=True)
        if self.eigen_tolerance>=1:raise ValueError('group torque eigenvalue tolerance must be below one')
        if self.virial_mode not in ('none','position'):raise ValueError('group torque virial_mode must be none or position')
        limit=_positive_integer(self.max_atoms,'max_atoms');ids=self.particles
        if ids is not None:
            try:ids=tuple(islice(iter(ids),limit+1))
            except TypeError as exc:raise ValueError('group torque particles need integer IDs') from exc
            if len(ids)>limit or any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=len(ids):raise ValueError('group torque particles need distinct integer IDs within max_atoms')
            ids=tuple(sorted(map(int,ids)))
        object.__setattr__(self,'torque',tuple(normalized));object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'_formulas',tuple(formulas));object.__setattr__(self,'eigen_tolerance',float(self.eigen_tolerance));object.__setattr__(self,'particles',ids);object.__setattr__(self,'max_atoms',limit)

    def _response(self,state):
        lookup={pid:i for i,pid in enumerate(state.ids)};ids=tuple(sorted(state.ids)) if self.particles is None else self.particles
        if len(ids)>self.max_atoms:raise ValueError('group torque group exceeds max_atoms')
        if any(pid not in lookup for pid in ids):raise ValueError('group torque group contains missing particle IDs')
        indices=tuple(lookup[pid] for pid in ids);values=self.torque
        if any(self._formulas):
            try:step=float(state.step)
            except OverflowError as exc:raise ValueError('group torque step exceeds the finite range') from exc
            values=tuple(formula.at(step,0.,differentiate=False)[0] if formula is not None else value for value,formula in zip(values,self._formulas))
        requested=tuple(map(Fraction,values));forces=[(0.,)*3]*len(state.ids)
        if not indices:return GroupTorqueResponse((0.,)*3,values,(0.,)*3,values,(0.,)*3,(0.,)*3,tuple(forces),0,0.)
        mass=sum(Fraction(float(state.masses[i])) for i in indices);center=tuple(sum((Fraction(float(state.masses[i]))*Fraction(float(state.positions[i][k])) for i in indices),Fraction(0))/mass for k in range(3));arms=tuple(tuple(Fraction(float(x))-c for x,c in zip(state.positions[i],center)) for i in indices)
        view=SimpleNamespace(ids=ids,masses=tuple(state.masses[i] for i in indices),positions=tuple(state.positions[i] for i in indices),velocities=tuple(state.velocities[i] for i in indices));tensor=inertia_tensor(view,intrinsic=False,max_atoms=self.max_atoms);momentum=tuple(Fraction(v) for v in angular_momentum(view,intrinsic=False,max_atoms=self.max_atoms));scale,eigenvalues,axes=_principal_axes(tensor);omega,rank=_solve(momentum,scale,eigenvalues,axes,self.eigen_tolerance);centripetal=tuple(tuple(Fraction(float(state.masses[i]))*x for x in _cross(omega,_cross(omega,arm))) for i,arm in zip(indices,arms));inertial=tuple(sum((_cross(arm,f)[k] for arm,f in zip(arms,centripetal)),Fraction(0)) for k in range(3));acceleration,_=_solve(tuple(t-u for t,u in zip(requested,inertial)),scale,eigenvalues,axes,self.eigen_tolerance)
        for i,arm,radial in zip(indices,arms,centripetal):forces[i]=tuple(_float(Fraction(float(state.masses[i]))*a+c) for a,c in zip(_cross(acceleration,arm),radial))
        applied=tuple(sum((_cross(arm,tuple(Fraction(f) for f in forces[i]))[k] for i,arm in zip(indices,arms)),Fraction(0)) for k in range(3));power=sum((Fraction(f)*Fraction(float(v)) for i in indices for f,v in zip(forces[i],state.velocities[i])),Fraction(0))
        return GroupTorqueResponse(tuple(map(_float,center)),values,tuple(map(_float,applied)),tuple(_float(t-u) for t,u in zip(requested,applied)),tuple(map(_float,omega)),tuple(map(_float,acceleration)),tuple(forces),rank,_float(power))

    def response(self,state):
        from .induced_dipoles import _state
        snapshot=_state(state)
        if snapshot is not state:snapshot=replace(snapshot,step=state.step)
        return self._response(snapshot)

    def _evaluate(self,state,tally):
        result=self._response(state);lower=None
        if tally is not None and self.virial_mode=='position':
            components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=tuple(_float(sum((Fraction(float(point[a]))*Fraction(force[b]) for point,force in zip(state.positions,result.forces)),Fraction(0))) for a,b in components)
            for k,value in enumerate(moments[:6]):tally[k]+=value
            lower=moments[6:]
        return Evaluation(0.,result.forces,virial_lower=lower)
