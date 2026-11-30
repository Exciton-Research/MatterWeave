"""Schiller-Naumann sphere drag in a uniform moving fluid."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from math import frexp,fsum,hypot,isfinite,ldexp,pi
from sys import float_info

from .core import Evaluation
from .gyration_spring import _particles
from .heat_flux import _contract
from .interactions import _number
from .potentials import _VirialPotential
from .structure import _positive_integer


_POWER=.687
_POWER_EXACT=Fraction(_POWER)


def _scaled_product(values,power):
    mantissa=1.;exponent=power
    for value in values:
        part,shift=frexp(value);mantissa*=part;exponent+=shift
    try:result=ldexp(mantissa,exponent)
    except OverflowError as exc:raise ValueError('nonlinear drag quantity is not representable') from exc
    if not isfinite(result):raise ValueError('nonlinear drag quantity is not representable')
    return result


def _sum_scaled(terms):
    terms=tuple((tuple(values),power) for values,power in terms);values=tuple(_scaled_product(row,power) for row,power in terms)
    if not any(all(row) and abs(value)<float_info.min for (row,power),value in zip(terms,values)):
        try:result=fsum(values)
        except OverflowError as exc:raise ValueError('nonlinear drag sum is not representable') from exc
        if isfinite(result):return result
        raise ValueError('nonlinear drag sum is not representable')
    exact=Fraction(0)
    for row,power in terms:
        term=Fraction(1)
        for value in row:term*=Fraction(float(value))
        term*=Fraction(2)**power;exact+=term
    try:result=float(exact)
    except OverflowError as exc:raise ValueError('nonlinear drag sum is not representable') from exc
    if not isfinite(result):raise ValueError('nonlinear drag sum is not representable')
    return result


def _relative(velocity,fluid):
    delta=tuple(v-f for v,f in zip(velocity,fluid));speed=hypot(*delta)
    if not speed:return None
    if isfinite(speed):return tuple((v,) for v in delta),(speed,)
    scale=max(*map(abs,velocity),*map(abs,fluid));normalized=tuple(v/scale if isfinite(v) else a/scale-b/scale for v,a,b in zip(delta,velocity,fluid));speed=hypot(*normalized)
    return tuple((v,) if isfinite(v) else (scale,u) for v,u in zip(delta,normalized)),(scale,speed)


@dataclass(frozen=True)
class NonlinearSphereDrag(_VirialPotential):
    """F=-6*pi*mu*r*u*(1+.15*Re**.687), Re=2*rho*r*|u|/mu.

    u is velocity relative to the uniform fluid. No potential energy or
    intrinsic torque is supplied. Factored Reynolds powers and final
    products avoid requiring bare speed squares or Re itself to fit.
    """
    fluid_density: float
    viscosity: float
    fluid_velocity: tuple = (0.,0.,0.)
    particles: tuple = None
    virial_mode: str = 'none'
    max_atoms: int = 1000000

    dynamics_only = True
    velocity_dependent = True
    requires_spheres = True

    def __post_init__(self):
        _number(self.fluid_density,'fluid density',positive=True);_number(self.viscosity,'fluid viscosity',positive=True);limit=_positive_integer(self.max_atoms,'max_atoms')
        try:velocity=tuple(islice(iter(self.fluid_velocity),4))
        except TypeError as exc:raise ValueError('fluid velocity requires three components') from exc
        if len(velocity)!=3:raise ValueError('fluid velocity requires three components')
        for value in velocity:_number(value,'fluid velocity component')
        if self.virial_mode not in ('none','position'):raise ValueError('nonlinear drag virial_mode must be none or position')
        object.__setattr__(self,'fluid_density',float(self.fluid_density));object.__setattr__(self,'viscosity',float(self.viscosity));object.__setattr__(self,'fluid_velocity',tuple(map(float,velocity)));object.__setattr__(self,'max_atoms',limit);object.__setattr__(self,'particles',_particles(self.particles,limit))

    def _owners(self,state):
        if state.radii is None:raise ValueError('nonlinear fluid drag requires finite-size spheres')
        selected=set(state.ids if self.particles is None else self.particles)
        if len(selected)>self.max_atoms:raise ValueError('nonlinear drag selected group exceeds max_atoms')
        if not selected.issubset(state.ids):raise ValueError('nonlinear drag selection contains missing particle IDs')
        return tuple(sorted((i for i,pid in enumerate(state.ids) if pid in selected),key=lambda i:state.ids[i]))

    def _reynolds(self,radius,speed):
        mantissa=1.;exponent=0
        for value in (2.,self.fluid_density,radius,*speed):part,power=frexp(value);mantissa*=part;exponent+=power
        part,power=frexp(self.viscosity);mantissa/=part;exponent-=power;mantissa,power=frexp(mantissa)
        return mantissa,exponent+power

    def _power(self,reynolds):
        mantissa,exponent=reynolds;shift=exponent*_POWER_EXACT;power=shift.numerator//shift.denominator;fraction=float(shift-power)
        return mantissa**_POWER*2.**fraction,power

    def _terms(self,state,index,dissipation=False):
        relative=_relative(state.velocities[index],self.fluid_velocity)
        if relative is None:return
        components,speed=relative;radius=state.radii[index];correction,power=self._power(self._reynolds(radius,speed))
        for component in components:
            values=(6. if dissipation else -6.,pi,self.viscosity,radius,*component)
            if dissipation:values+=component
            yield values,0
            yield (*values,.15,correction),power

    def _evaluate(self,state,tally):
        indices=self._owners(state);forces=[(0.,)*3]*len(state.ids)
        for i in indices:
            terms=tuple(self._terms(state,i))
            if terms:forces[i]=tuple(_sum_scaled(terms[2*k:2*k+2]) for k in range(3))
        lower=None
        if tally is not None and self.virial_mode=='position':
            slots=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));moments=tuple(_contract(lambda:((state.positions[i][a],forces[i][b]) for i in indices),()) for a,b in slots)
            for k,value in enumerate(moments[:6]):tally[k]+=value
            lower=moments[6:]
        return Evaluation(0.,tuple(forces),virial_lower=lower)

    def total_force(self,state):
        result=self.evaluate(state)
        return tuple(_contract(lambda:((row[k],) for row in result.forces),()) for k in range(3))

    def dissipation_rate(self,state):
        """Nonnegative power dissipated relative to the uniform fluid."""
        return _sum_scaled(term for i in self._owners(state) for term in self._terms(state,i,True))

    def reynolds_numbers(self,state):
        """Full-State-order Reynolds values, zero outside the selected group.

        This optional diagnostic requires each Reynolds value to fit,
        even when the force law can retain finite factored results.
        """
        values=[0.]*len(state.ids)
        for i in self._owners(state):
            relative=_relative(state.velocities[i],self.fluid_velocity)
            if relative is not None:
                mantissa,power=self._reynolds(state.radii[i],relative[1]);values[i]=_scaled_product((mantissa,),power)
        return tuple(values)
