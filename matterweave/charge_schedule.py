"""Explicit periodic charge equilibration with fixed charges between updates."""

from dataclasses import dataclass,replace

from .charge_dynamics import CHARGE_ENERGIES
from .reaxff import ReaxFF


@dataclass(frozen=True)
class ScheduledCharges:
    """Relax charges at steps divisible by every, retaining them otherwise.

    Each force evaluation uses the complete parent's energy at the current
    charges. Polarizable parents retain adiabatic induced dipoles between
    charge updates. This discrete schedule is intended for dynamics.
    """
    model: object
    every: int = 1
    step_offset: int = 0
    equilibrates_charges=True
    uses_charges=True
    dynamics_only=True

    def __post_init__(self):
        if type(self.model) not in CHARGE_ENERGIES:
            raise ValueError('scheduled charges require a supported complete native charge energy')
        if type(self.model) is ReaxFF and self.model.charge_method=='acks2':
            raise ValueError('scheduled charges cannot retain ACKS2 charges across changes in kinetic components')
        if type(self.every) is not int or self.every<1:
            raise ValueError('charge update interval must be a positive integer')
        if type(self.step_offset) is not int or self.step_offset<0:
            raise ValueError('charge schedule step_offset must be a nonnegative integer')

    @property
    def cutoff(self):return self.model.cutoff

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('scheduled charges include their complete electric energy; remove other charge-dependent models')

    def equilibrate(self,state):
        return self.model.equilibrate(state) if (state.step+self.step_offset)%self.every==0 else tuple(state.charges)

    def evaluate_equilibrated(self,state,*,virial=False):
        return self.model.evaluate_equilibrated(state,virial=virial)

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)
