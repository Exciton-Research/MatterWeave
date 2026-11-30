"""Constrained fictitious-mass charge dynamics with independent heat baths."""

from dataclasses import dataclass,replace
from fractions import Fraction
from math import exp,expm1,fsum,isfinite,ldexp,sqrt
from random import Random

from .comb import COMB
from .comb3 import COMB3
from .core import particle_type
from .induced_dipoles import _state
from .interactions import _number
from .longrange_qeq import LongRangeQEq
from .overlap_qeq import QTPIE,RelativeQEq
from .polarizable_qeq import PolarizableQEq
from .qeq import ChargeEquilibration
from .reactive_polarization import ReactivePolarization
from .reaxff import ReaxFF
from .streitz import StreitzMintmire,SlaterQEq
from .ctip import CTIP


CHARGE_ENERGIES=(ChargeEquilibration,LongRangeQEq,QTPIE,RelativeQEq,StreitzMintmire,
    SlaterQEq,CTIP,COMB,COMB3,ReaxFF,PolarizableQEq,ReactivePolarization)


def charge_propagator(potentials,state=None):
    models=[p for p in potentials if getattr(p,'propagates_charges',False)]
    if len(models)>1:raise ValueError('only one charge dynamics model may be used')
    model=models[0] if models else None
    if model is not None:model.validate_companions(potentials)
    elif state is not None and state.charge_velocities is not None:
        raise ValueError('charge velocities require their charge dynamics model')
    return model


@dataclass(frozen=True)
class ChargeDynamics:
    """Charge propagation at a constrained selected charge sum.

    Nuclear forces use the instantaneous charges, and polarizable models
    retain adiabatic dipole response. Charge kinetic energy is separate
    from the physical nuclear temperature and pressure.
    """
    model: object
    mass: float = 1.
    mass_by_type: tuple = ()
    total_charge: float = None
    particles: tuple = None
    damping_time: float = None
    bath_temperature: float = 0.
    bath_seed: int = None
    propagates_charges=True
    uses_charges=True
    dynamics_only=True

    def __post_init__(self):
        if type(self.model) not in CHARGE_ENERGIES:
            raise ValueError('charge dynamics requires a supported complete native charge energy')
        if type(self.model) is ReaxFF and self.model.charge_method=='acks2':
            raise ValueError('charge dynamics does not yet propagate ACKS2 kinetic-component constraints')
        _number(self.bath_temperature,'charge bath temperature',nonnegative=True)
        object.__setattr__(self,'bath_temperature',float(self.bath_temperature))
        if self.bath_seed is not None and (type(self.bath_seed) is not int or self.bath_seed<=0):raise ValueError('charge bath seed must be a positive integer')
        if self.bath_temperature and (self.bath_seed is None or self.damping_time is None):raise ValueError('finite charge temperature requires damping_time and bath_seed')
        if self.damping_time is not None:
            _number(self.damping_time,'charge damping time',positive=True)
            value=float(self.damping_time);_number(value,'charge damping time',positive=True)
            object.__setattr__(self,'damping_time',value)
        _number(self.mass,'fictitious charge mass',positive=True)
        if not isfinite(1/self.mass):raise ValueError('inverse charge mass exceeds the finite range')
        rows=[];seen=set()
        for label,mass in self.mass_by_type:
            label=particle_type(label);_number(mass,'fictitious charge mass',positive=True)
            if label in seen or not isfinite(1/mass):raise ValueError('charge masses require distinct types and finite inverses')
            seen.add(label);rows.append((label,float(mass)))
        charge=self.model.total_charge if self.total_charge is None else self.total_charge
        _number(charge,'selected total charge')
        selected=self.particles if self.particles is not None else getattr(self.model,'particles',None)
        if selected is not None:
            selected=tuple(selected)
            if not selected or len(set(selected))!=len(selected) or any(type(i) is not int for i in selected):
                raise ValueError('charge dynamics particles must be distinct integer IDs')
        object.__setattr__(self,'mass_by_type',tuple(sorted(rows)))
        object.__setattr__(self,'mass',float(self.mass))
        object.__setattr__(self,'total_charge',float(charge))
        object.__setattr__(self,'particles',selected)

    @property
    def cutoff(self):return self.model.cutoff

    @property
    def dissipates_energy(self):return self.damping_time is not None

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('charge dynamics includes its complete electric energy; remove other charge-dependent models')

    def _rows(self,state):
        labels=getattr(self.model,'_labels',None)
        if labels is None and type(self.model) is ReactivePolarization:labels=self.model.reactive._labels
        try:included={i for i,t in enumerate(state.types) if labels is None or labels[t] is not None}
        except KeyError as exc:raise ValueError('particle type has no dynamic-charge element mapping') from exc
        if self.particles is None:indices=tuple(sorted(included))
        else:
            selected=set(self.particles)
            if not selected<=set(state.ids):raise ValueError('charge dynamics particles contain unknown IDs')
            indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
            if not set(indices)<=included:raise ValueError('dynamic charges require included element sites')
        lookup=dict(self.mass_by_type)
        try:masses=tuple(lookup[state.types[i]] if lookup else self.mass for i in indices)
        except KeyError as exc:raise ValueError('charge mass table is missing an active particle type') from exc
        if not indices and self.total_charge:raise ValueError('a nonzero charge sum requires selected charge sites')
        return indices,masses

    @staticmethod
    def _project(values,indices,masses,total):
        result=list(values)
        if indices:
            error=total-fsum(result[i] for i in indices)
            scale=min(masses);weights=tuple(scale/m for m in masses);weight=fsum(weights)
            for i,w in zip(indices,weights):result[i]+=error*(w/weight)
            result[indices[-1]]+=total-fsum(result[i] for i in indices)
        return tuple(result)

    def initialize(self,state):
        if self.bath_temperature and (type(state.step) is not int or state.step<0):raise ValueError('charge bath requires a nonnegative integer step')
        indices,masses=self._rows(state);selected=set(indices)
        velocity=state.charge_velocities or (0.,)*len(state.ids)
        if any(v and i not in selected for i,v in enumerate(velocity)):
            raise ValueError('fixed charge sites must have zero charge velocity')
        # Preserve already constrained checkpoint values exactly, including
        # their roundoff-sized sum defects, instead of reprojecting them.
        bound=8e-15*max(1.,abs(self.total_charge),fsum(abs(state.charges[i]) for i in indices))
        charges=state.charges
        if abs(fsum(charges[i] for i in indices)-self.total_charge)>bound:
            charges=self._project(charges,indices,masses,self.total_charge)
        bound=8e-15*max(1.,fsum(abs(velocity[i]) for i in indices))
        if len(indices)==1 or abs(fsum(velocity[i] for i in indices))>bound:
            velocity=self._project(velocity,indices,masses,0.)
        result=replace(state,charges=charges,charge_velocities=velocity)
        self.kinetic_energy(result)
        return result

    def kick(self,state,dt,*,phase=0):
        if self.bath_temperature:
            _number(dt,'thermal charge kick duration',nonnegative=True)
            if type(phase) is not int or phase not in (0,1):raise ValueError('charge bath kick phase must be zero or one')
            if type(state.step) is not int or state.step<0:raise ValueError('charge bath requires a nonnegative integer step')
        indices,masses=self._rows(state)
        if state.charge_velocities is None:raise ValueError('initialize charge velocities before propagation')
        gradient=self.model.charge_gradient(state)
        velocity=list(state.charge_velocities)
        if indices:
            if self.damping_time is None:
                scale=min(masses);weights=tuple(scale/m for m in masses);weight=fsum(weights)
                multiplier=fsum(gradient[i]*(w/weight) for i,w in zip(indices,weights))
                for i,m in zip(indices,masses):velocity[i]+=dt*((multiplier-gradient[i])/m)
            else:
                _number(dt,'charge kick duration')
                ratio=dt/self.damping_time
                try:decay=exp(-ratio);response=Fraction(float(dt)) if not ratio else -Fraction(self.damping_time)*Fraction(expm1(-ratio))
                except OverflowError as exc:raise ValueError('charge damping amplification exceeds finite range') from exc
                inverse=tuple(1/Fraction(m) for m in masses);weight=sum(inverse);multiplier=sum(Fraction(float(gradient[i]))*w for i,w in zip(indices,inverse))/weight
                try:
                    for i,w in zip(indices,inverse):velocity[i]=float(Fraction(decay)*Fraction(velocity[i])+response*w*(multiplier-Fraction(float(gradient[i]))))
                except OverflowError as exc:raise ValueError('damped charge velocity exceeds finite range') from exc
            if self.bath_temperature and len(indices)>1:
                ratio=dt/self.damping_time;alpha=Fraction(-expm1(-2*ratio)) if ratio else 2*Fraction(float(dt))/Fraction(self.damping_time)
                noise=[]
                for i,m in zip(indices,masses):
                    variance=Fraction(self.bath_temperature)*alpha/Fraction(m)
                    if variance:
                        exponent=(variance.numerator.bit_length()-variance.denominator.bit_length())//2
                        scaled=variance/Fraction(2)**(2*exponent)
                        amplitude=ldexp(sqrt(float(scaled)),exponent)
                        draw=Random(f'matterweave-charge-bath/{self.bath_seed}/{state.step}/{phase}/{state.ids[i]}').gauss(0.,1.)
                        noise.append(Fraction(amplitude)*Fraction(draw))
                    else:noise.append(Fraction(0))
                inverse=tuple(1/Fraction(m) for m in masses);weight=sum(inverse);total=sum(noise)
                try:
                    for i,w,value in zip(indices,inverse,noise):velocity[i]=float(Fraction(velocity[i])+value-total*w/weight)
                except OverflowError as exc:raise ValueError('thermal charge velocity exceeds finite range') from exc
            velocity=self._project(velocity,indices,masses,0.)
        return replace(state,charge_velocities=velocity)

    def drift(self,state,dt):
        indices,masses=self._rows(state)
        charges=list(state.charges)
        for i in indices:charges[i]+=dt*state.charge_velocities[i]
        return replace(state,charges=self._project(charges,indices,masses,self.total_charge))

    def kinetic_energy(self,state):
        velocities=getattr(state,'charge_velocities',None)
        if velocities is None:return 0.
        snapshot=_state(state)
        indices,masses=self._rows(snapshot)
        energy=fsum((.5*m*velocities[i])*velocities[i] for i,m in zip(indices,masses))
        if not isfinite(energy):raise ValueError('charge kinetic energy exceeds the finite range')
        return energy

    def temperature(self,state,boltzmann=1.):
        """Selected fictitious-charge temperature, separate from nuclei."""
        _number(boltzmann,'charge Boltzmann factor',positive=True)
        boltzmann=float(boltzmann);_number(boltzmann,'charge Boltzmann factor',positive=True)
        indices,masses=self._rows(_state(state));dof=max(0,len(indices)-1);rates=state.charge_velocities
        energy=sum((Fraction(m)*Fraction(float(rates[i]))**2 for i,m in zip(indices,masses)),Fraction(0)) if rates is not None else Fraction(0)
        if not dof:
            if energy:raise ValueError('charge kinetic energy requires a free charge degree of freedom')
            return 0.
        try:return float(energy/(dof*Fraction(float(boltzmann))))
        except OverflowError as exc:raise ValueError('charge temperature exceeds finite range') from exc

    def damping_power(self,state):
        """Instantaneous removed power; integrated heat is not accumulated."""
        if self.damping_time is None or state.charge_velocities is None:return 0.
        indices,masses=self._rows(_state(state));rates=state.charge_velocities
        try:return float(sum(Fraction(m)*Fraction(float(rates[i]))**2 for i,m in zip(indices,masses))/Fraction(self.damping_time))
        except OverflowError as exc:raise ValueError('charge damping power exceeds finite range') from exc

    def expected_bath_power(self,state):
        """Mean instantaneous removed power, including thermal injection."""
        if self.damping_time is None:return 0.
        indices,masses=self._rows(_state(state));rates=state.charge_velocities
        twice_kinetic=sum((Fraction(m)*Fraction(float(rates[i]))**2 for i,m in zip(indices,masses)),Fraction(0)) if rates is not None else Fraction(0)
        try:return float((twice_kinetic-max(0,len(indices)-1)*Fraction(self.bath_temperature))/Fraction(self.damping_time))
        except OverflowError as exc:raise ValueError('expected charge bath power exceeds finite range') from exc

    def evaluate(self,state):return self.model.evaluate_equilibrated(state)

    def evaluate_with_virial(self,state):return self.model.evaluate_equilibrated(state,virial=True)
