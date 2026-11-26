"""Rigid-ellipsoid NPT: 6N thermostat, center pressure and complete shear work."""

from dataclasses import replace
from math import exp,isfinite

import numpy as np

from .core import Cell,evaluate
from .npt import (AnisotropicNPT,IsotropicNPT,StressNPT,TriclinicNPT,
                  _AnisotropicIntegrator,_IsotropicIntegrator,_StressIntegrator,_TriclinicIntegrator)
from .rotation import drift


class _EllipsoidNPT:
    def __init__(self,settings,state,dt,rates=None,chain_state=None):
        cell = state.cell
        if not isinstance(settings,IsotropicNPT) or cell is None or not all(cell.periodic):
            raise ValueError('ellipsoid NPT requires NPT settings and a fully periodic cell')
        if not 0 < cell.volume < float('inf'):
            raise ValueError('ellipsoid NPT requires a finite positive volume')
        self.flexible = isinstance(settings,TriclinicNPT)
        self.independent = isinstance(settings,AnisotropicNPT)
        if not self.flexible and any(cell.tilts):
            raise ValueError('tilted ellipsoid NPT requires tri or stress mode')
        constructor = (_StressIntegrator if isinstance(settings,StressNPT) else
                       _TriclinicIntegrator if self.flexible else
                       _AnisotropicIntegrator if self.independent else _IsotropicIntegrator)
        extra = dict(cell=cell) if self.flexible else {}
        self.mechanics = constructor(settings,len(state.ids),dt,rates,state.step,chain_state,
                                     dof=6*len(state.ids),**extra)
        self.dt = dt

    @property
    def rates(self):
        return self.mechanics.rates

    @property
    def chain_state(self):
        return self.mechanics.chain_state

    def energy(self,physical,box):
        return self.mechanics.energy(physical,box)

    def _split_rates(self):
        values = self.rates
        piston = tuple(values[1:-1]) if self.independent else values.piston
        return values[0],piston,values[-1]

    def _save_rates(self,bath,piston,piston_bath):
        values = (bath,*piston,piston_bath) if self.independent else (bath,piston,piston_bath)
        if not all(map(isfinite,values)):
            raise ValueError('ellipsoid NPT rates exceed the finite range')
        self.mechanics.rates = type(self.rates)(*values)

    def _kick(self,piston,v,mass,result,box):
        from .array_md import _outer_sum
        moments = _outer_sum(v,mass*v)
        # For h_dot=G*h, with G upper triangular, dU/dG_ab=-W_ba.
        # Gay-Berne center virial is generally nonsymmetric, so retain its
        # lower triangle instead of assuming W_ab=W_ba as for central pairs.
        virial = tuple(result.virial[:3])+tuple(result.virial_lower if result.virial_lower is not None else result.virial[3:])
        kinetic = moments if self.flexible else moments[:3] if self.independent else sum(moments[:3])
        return self.mechanics._piston_kick(piston,kinetic,virial,box)

    def _pressure_velocity(self,v,piston):
        if self.flexible:
            return self.mechanics._pressure_velocity(v,piston)
        return v*self.mechanics._velocity_scale(piston)

    def _thermalize(self,state,scale):
        return replace(state,velocities=tuple(tuple(v*scale for v in row) for row in state.velocities),
                       angular_momenta=tuple(tuple(l*scale for l in row) for row in state.angular_momenta))

    def advance(self,state,result,terms):
        mechanism = self.mechanics
        bath,piston,piston_bath = self._split_rates()
        piston_bath,piston = mechanism._piston_bath(piston_bath,piston)
        mechanism._set_targets(state.step+1)
        bath,scale = mechanism._particle_bath(bath,2*state.kinetic_energy)
        state = self._thermalize(state,scale)
        x,v = np.array(state.positions),np.array(state.velocities)
        mass = np.array(state.masses)[:,None]
        box = np.array(state.cell.lengths)
        piston = self._kick(piston,v,mass,result,box)
        v = self._pressure_velocity(v,piston)+self.dt/2*np.array(result.forces)/mass
        angular = np.array(state.angular_momenta)+self.dt/2*np.array(result.torques)
        quaternions = tuple(drift(q,l,i,self.dt) for q,l,i in
                            zip(state.quaternions,angular,state.principal_moments_of_inertia))
        if self.flexible:
            x = mechanism._remap(x,piston)+self.dt*v
            x = mechanism._remap(x,piston)
            cell = mechanism.cell
        else:
            dilation = np.exp(self.dt/2*np.array(piston)) if self.independent else exp(self.dt/2*piston)
            x = (x*dilation+self.dt*v)*dilation
            box = (box*dilation)*dilation
            cell = Cell(box)
        if not 0 < cell.volume < float('inf'):
            raise ValueError('ellipsoid NPT box exceeds the finite positive range')
        state = replace(state,positions=x,velocities=v,angular_momenta=angular,quaternions=quaternions,
                        cell=cell,step=state.step+1)
        result = evaluate(state,terms,virial=True)
        if result.charges is not None:
            state = replace(state,charges=result.charges)
        v = self._pressure_velocity(np.array(state.velocities)+self.dt/2*np.array(result.forces)/mass,piston)
        angular = np.array(state.angular_momenta)+self.dt/2*np.array(result.torques)
        state = replace(state,velocities=v,angular_momenta=angular)
        piston = self._kick(piston,v,mass,result,state.cell.lengths)
        bath,scale = mechanism._particle_bath(bath,2*state.kinetic_energy)
        state = self._thermalize(state,scale)
        piston_bath,piston = mechanism._piston_bath(piston_bath,piston)
        self._save_rates(bath,piston,piston_bath)
        return state,result


def pressure_steps(state,terms,dt,steps,saved,ensemble):
    from .core import velocity_verlet
    state,result = next(velocity_verlet(state,terms,dt,0,virial=True,_restart_evaluation=saved))
    yield state,result
    for _ in range(steps):
        state,result = ensemble.advance(state,result,terms)
        yield state,result
