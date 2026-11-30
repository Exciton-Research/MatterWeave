"""Joint reactive charge and mutual induced-dipole energy minimization."""

from dataclasses import dataclass,field,replace
from math import fsum

from .comb import COMB
from .comb_energy import Environment as COMBEnvironment
from .core import Evaluation
from .induced_dipoles import InducedDipoles,_state
from .interactions import _number
from .nonlinear_charges import minimize_charges
from .periodic_images import PeriodicImages
from .polarizable_qeq import _charge_potential
from .qeq import ChargeSolution
from .reaxff import ReaxFF


@dataclass(frozen=True)
class ReactivePolarization:
    """Minimize a supplied reactive charge energy plus mutual polarization.

    The reactive model supplies its full charge-charge energy. Polarization
    must therefore exclude the separate point charge-charge term. The
    combined fit and its units are explicit choices of the caller.
    """
    reactive: object
    polarization: InducedDipoles
    total_charge: float = None
    particles: tuple = None
    tolerance: float = 1e-9
    max_iterations: int = 500
    equilibrate_charges: bool = True
    _cache: object = field(default=None,init=False,repr=False,compare=False)
    equilibrates_charges=True
    equilibrates_dipoles=True
    uses_charges=True

    def __post_init__(self):
        if type(self.reactive) not in (COMB,ReaxFF):
            raise ValueError('reactive polarization requires a COMB or ReaxFF energy')
        if type(self.reactive) is ReaxFF and self.reactive.charge_method=='acks2':
            raise ValueError('reactive polarization currently requires qeq, qtpie or qeq_relative charge energy')
        if type(self.polarization) is not InducedDipoles:
            raise ValueError('reactive polarization requires an InducedDipoles functional')
        kernel=self.polarization.electrostatics
        if type(kernel) is PeriodicImages:kernel=kernel.pair
        if kernel.include_charge_charge:
            raise ValueError('reactive polarization requires include_charge_charge=false to retain the reactive charge kernel')
        charge=self.reactive.total_charge if self.total_charge is None else self.total_charge
        _number(charge,'reactive total charge')
        _number(self.tolerance,'reactive polarization charge tolerance',positive=True)
        if type(self.max_iterations) is not int or self.max_iterations<1 or type(self.equilibrate_charges) is not bool:
            raise ValueError('reactive polarization requires positive iterations and a true/false charge switch')
        if self.particles is not None:
            selected=tuple(self.particles)
            if not selected or len(set(selected))!=len(selected) or any(type(i) is not int for i in selected):
                raise ValueError('reactive polarization particles must be distinct integer IDs')
            object.__setattr__(self,'particles',selected)
        object.__setattr__(self,'total_charge',float(charge))

    @property
    def cutoff(self):return max(self.reactive.cutoff,self.polarization.cutoff)

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('reactive polarization includes its complete electric energy; remove other charge-dependent models')

    def _indices(self,state):
        try:included={i for i,t in enumerate(state.types) if self.reactive._labels[t] is not None}
        except KeyError as exc:raise ValueError('particle type has no reactive element mapping') from exc
        if self.particles is None:return tuple(sorted(included))
        selected=set(self.particles)
        if not selected<=set(state.ids):raise ValueError('reactive polarization particles contain unknown IDs')
        indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected)
        if not set(indices)<=included:raise ValueError('reactive variable charges require included element sites')
        return indices

    def _reactive_measure(self,state):
        model=self.reactive
        if type(model) is COMB:
            env=COMBEnvironment(model,state)
            def measure(charges):
                energy,gradient=model._charge_measure(env,charges)
                return model.energy_scale*energy,tuple(model.energy_scale*x for x in gradient)
            return measure
        return lambda charges:model._charge_functional(state,charges)

    def charge_gradient(self,state,charges=None):
        state=_state(state)
        if charges is not None:state=replace(state,charges=charges)
        reactive=self._reactive_measure(state)(state.charges)[1]
        polar=_charge_potential(state,self.polarization)
        return tuple(a+b for a,b in zip(reactive,polar))

    def solve(self,state):
        state=_state(state);indices=self._indices(state)
        if not self.equilibrate_charges:return ChargeSolution(tuple(state.charges),0,0.,0.)
        selected=set(indices)
        key=(state.ids,state.types,state.positions,state.cell,state.semiaxes,state.quaternions,
            tuple(q for i,q in enumerate(state.charges) if i not in selected))
        if self._cache is not None and self._cache[0]==key:return self._cache[1]
        reactive=self._reactive_measure(state)
        zero=replace(state,charges=(0.,)*len(state.ids))
        initial_potential=tuple(_charge_potential(zero,self.polarization))
        def measure(charges):
            snapshot=replace(state,charges=charges)
            potential=_charge_potential(snapshot,self.polarization)
            energy,gradient=reactive(charges)
            # Eliminated linear dipoles give an exactly quadratic charge
            # functional. Subtract its charge-independent zero reference,
            # as for the reactive charge functional, during minimization.
            polar=.5*fsum(q*(a+b) for q,a,b in zip(charges,potential,initial_potential))
            return energy+polar,tuple(a+b for a,b in zip(gradient,potential))
        solution=minimize_charges(measure,state.charges,indices,self.total_charge,self.tolerance,self.max_iterations)
        object.__setattr__(self,'_cache',(key,solution))
        return solution

    def equilibrate(self,state):return self.solve(state).charges

    def dipole_solution(self,state):
        state=_state(state)
        return self.polarization.solve(replace(state,charges=self.equilibrate(state)))

    def space_dipoles(self,state):return self.dipole_solution(state).total_space

    def induced_dipoles(self,state):return self.dipole_solution(state).induced_space

    def evaluate_equilibrated(self,state,*,virial=False):
        reactive=self.reactive.evaluate_equilibrated(state,virial=virial)
        polar=self.polarization.evaluate_with_virial(state) if virial else self.polarization.evaluate(state)
        forces=tuple(tuple(a+b for a,b in zip(x,y)) for x,y in zip(reactive.forces,polar.forces))
        work=lower=None
        if virial:
            work=tuple(a+b for a,b in zip(reactive.virial,polar.virial))
            lower=tuple(a+b for a,b in zip(reactive.virial_lower or reactive.virial[3:],
                polar.virial_lower or polar.virial[3:]))
        return Evaluation(reactive.energy+polar.energy,forces,work,charges=state.charges,
            torques=polar.torques,virial_lower=lower)

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)
