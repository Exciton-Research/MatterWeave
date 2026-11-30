"""Rigid-particle NPT: 6N thermostat, center pressure and complete shear work."""

from dataclasses import replace
from math import exp,isfinite

import numpy as np

from .core import Cell,evaluate,_rotational_dof
from .npt import (AxisNPT,AnisotropicNPT,IsotropicNPT,StressNPT,TriclinicNPT,
                  _AxisIntegrator,_AnisotropicIntegrator,_IsotropicIntegrator,_StressIntegrator,_TriclinicIntegrator)
from .rotation import drift


class _FiniteParticleNPT:
    def __init__(self,settings,state,dt,rates=None,chain_state=None):
        cell = state.cell
        if (not isinstance(settings,IsotropicNPT) or cell is None or
                (not isinstance(settings,AxisNPT) and not all(cell.periodic))):
            raise ValueError('rigid-particle NPT requires NPT settings and a fully periodic cell')
        if isinstance(settings,AxisNPT):
            settings.validate_cell(cell)
        if not 0 < cell.volume < float('inf'):
            raise ValueError('rigid-particle NPT requires a finite positive volume')
        if state.radii is None and state.semiaxes is None:
            raise ValueError('rigid-particle NPT requires spheres or ellipsoids')
        if state.radii is not None and any(not isfinite(i) or i <= 0 for i in state.moments_of_inertia):
            raise ValueError('sphere moment of inertia exceeds the finite positive range')
        self.flexible = isinstance(settings,TriclinicNPT)
        self.independent = isinstance(settings,AnisotropicNPT)
        if not self.flexible and any(cell.tilts):
            raise ValueError('tilted rigid-particle NPT requires tri or stress mode')
        constructor = (_StressIntegrator if isinstance(settings,StressNPT) else
                       _TriclinicIntegrator if self.flexible else
                       _AxisIntegrator if isinstance(settings,AxisNPT) else
                       _AnisotropicIntegrator if self.independent else _IsotropicIntegrator)
        extra = dict(cell=cell) if self.flexible else {}
        self.mechanics = constructor(settings,len(state.ids),dt,rates,state.step,chain_state,
                                     dof=3*len(state.ids)+_rotational_dof(state),**extra)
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
            raise ValueError('rigid-particle NPT rates exceed the finite range')
        self.mechanics.rates = type(self.rates)(*values)

    def _kick(self,piston,v,mass,result,box):
        from .array_md import _outer_sum
        moments = _outer_sum(v,mass*v)
        # For h_dot=G*h, with G upper triangular, dU/dG_ab=-W_ba.
        # Noncentral Gay-Berne and frictional contact virials need not be
        # symmetric. Retain the lower triangle needed for coordinate work.
        virial = tuple(result.virial[:3])+tuple(result.virial_lower if result.virial_lower is not None else result.virial[3:])
        kinetic = moments if self.flexible else moments[:3] if self.independent else sum(moments[:3])
        return self.mechanics._piston_kick(piston,kinetic,virial,box)

    def _pressure_velocity(self,v,piston):
        if self.flexible:
            return self.mechanics._pressure_velocity(v,piston)
        return v*self.mechanics._velocity_scale(piston)

    def _thermalize(self,state,scale):
        name = 'angular_momenta' if state.semiaxes is not None else 'angular_velocities'
        return replace(state,velocities=tuple(tuple(v*scale for v in row) for row in state.velocities),
                       **{name:tuple(tuple(l*scale for l in row) for row in getattr(state,name))})

    def advance(self,state,result,terms):
        from .charge_dynamics import charge_propagator
        charge_motion=charge_propagator(terms,state)
        if charge_motion is not None:state=charge_motion.drift(charge_motion.kick(state,self.dt/2),self.dt)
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
        if state.semiaxes is not None:
            angular = np.array(state.angular_momenta)+self.dt/2*np.array(result.torques)
            quaternions = tuple(drift(q,l,i,self.dt) for q,l,i in
                                zip(state.quaternions,angular,state.principal_moments_of_inertia))
            rotation = dict(angular_momenta=angular,quaternions=quaternions)
        else:
            inertia = np.array(state.moments_of_inertia)[:,None]
            angular = np.array(state.angular_velocities)+self.dt/2*np.array(result.torques)/inertia
            rotation = dict(angular_velocities=angular)
        if self.flexible:
            x = mechanism._remap(x,piston)+self.dt*v
            x = mechanism._remap(x,piston)
            cell = mechanism.cell
        else:
            dilation = np.exp(self.dt/2*np.array(piston)) if self.independent else exp(self.dt/2*piston)
            x = mechanism._dilate(mechanism._dilate(x,dilation)+self.dt*v,dilation)
            box = (box*dilation)*dilation
            cell = Cell(tuple(map(float,box)),periodic=state.cell.periodic) if isinstance(mechanism.settings,AxisNPT) else Cell(box)
        if not 0 < cell.volume < float('inf'):
            raise ValueError('rigid-particle NPT box exceeds the finite positive range')
        state = replace(state,positions=x,velocities=v,cell=cell,step=state.step+1,**rotation)
        if any(getattr(p,'reflects_particles',False) or getattr(p,'moves_positions_before_force',False) for p in terms):
            from .coordinate_steps import post_drift_state
            state = post_drift_state(state,terms)
        result = evaluate(state,terms,virial=True,contact_dt=self.dt)
        if result.charges is not None:
            state = replace(state,charges=result.charges)
        if result.contact_history is not None:
            state = replace(state,contact_history=result.contact_history)
        if result.updated_radii is not None:
            state = replace(state,radii=result.updated_radii)
        v = self._pressure_velocity(np.array(state.velocities)+self.dt/2*np.array(result.forces)/mass,piston)
        if state.semiaxes is not None:
            angular = np.array(state.angular_momenta)+self.dt/2*np.array(result.torques)
            rotation = dict(angular_momenta=angular)
        else:
            inertia = np.array(state.moments_of_inertia)[:,None]
            angular = np.array(state.angular_velocities)+self.dt/2*np.array(result.torques)/inertia
            rotation = dict(angular_velocities=angular)
        state = replace(state,velocities=v,**rotation)
        if charge_motion is not None:state=charge_motion.kick(state,self.dt/2,phase=1)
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
        if any(getattr(p,'updates_velocities_at_end',False) for p in terms):
            from .one_way import end_step_state
            state=end_step_state(state,terms,dt=dt)
        yield state,result
