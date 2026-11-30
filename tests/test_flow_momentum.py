#!/usr/bin/env python3
"""Mass-weighted force balance, constant-flow mechanics and saved modifier order."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (FlowMomentumConstraint,UniformField,ElectricField,IntrinsicTorque,
    State,Cell,evaluate,velocity_verlet,minimize,NoseHoover,Langevin,AxisNPT)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def state():
    return State((4,9,2,7),(1.,2.,3.,4.),((1.,2.,3.),(2.,2.5,3.1),(2.7,3.,2.),(3.2,2.1,2.4)),((.3,.2,.1),(-.1,.03,.2),(.02,-.04,.1),(-.01,.03,-.02)),Cell((8.,9.,10.)),charges=(1.,2.,1.,2.))


class FlowMomentum(TestCase):
    def test_independent_mass_force_projection_and_disabled_components(self):
        s=state();forces=((.2,.3,-.7),(-.4,.1,.8),(.6,-.2,.5),(.9,.4,-.1));ids=(2,4,9);indices=(2,0,1)
        for flags in product((False,True),repeat=3):
            p=FlowMomentumConstraint(flags,particles=ids);r=p.apply(s,forces);mass=sum(Fraction(s.masses[i]) for i in indices);expected=list(forces)
            for i in indices:expected[i]=tuple(float(Fraction(forces[i][k])-Fraction(s.masses[i])*sum(Fraction(forces[j][k]) for j in indices)/mass) if flags[k] else forces[i][k] for k in range(3))
            self.assertEqual(r.forces,tuple(expected));self.assertEqual(r.ids,(2,4,9))
            for k,flag in enumerate(flags):
                if flag:self.assertAlmostEqual(r.resulting_force[k],0.,places=15)
            self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_order_energy_virial_charge_and_intrinsic_torque_preservation(self):
        s=replace(state(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);field=ElectricField((.1,-.2,.3),virial_mode='position');spin=IntrinsicTorque((.03,.02,.01));p=FlowMomentumConstraint((1,0,1));before=evaluate(s,[field,spin],virial=True);after=evaluate(s,[field,spin,p],virial=True);self.assertEqual(after.energy,before.energy);self.assertEqual(after.virial,before.virial);self.assertEqual(after.virial_lower,before.virial_lower);self.assertEqual(after.torques,before.torques);self.assertEqual(after.charges,before.charges);self.assertEqual(after.forces,p.apply(s,before.forces).forces);late=evaluate(s,[p,field,spin],virial=True);self.assertEqual(late,before);self.assertNotEqual(after.forces,before.forces)

    def test_extreme_mass_weights_overflowing_group_totals_and_power(self):
        s=State((0,1),(1e-300,1e300),((0.,)*3,)*2,((0.,)*3,)*2);p=FlowMomentumConstraint((1,0,0));r=p.apply(s,((0.,)*3,(1e300,0.,0.)));mass=Fraction(1e-300)+Fraction(1e300);tiny=float(Fraction(1e-300)*Fraction(1e300)/mass);self.assertEqual(r.forces,((-tiny,0.,0.),(tiny,0.,0.)))
        huge=replace(s,masses=(1e308,)*2);self.assertEqual(evaluate(huge,[UniformField(force=(1e308,0.,0.)),p]).forces,((0.,)*3,)*2)
        with self.assertRaisesRegex(ValueError,'original force'):p.apply(huge,((1e308,0.,0.),)*2)
        boosted=replace(s,masses=(1.,)*2,velocities=((1e308,0.,0.),(-1e308,0.,0.)));self.assertEqual(p.apply(boosted,((4.,0.,0.),)*2).mechanical_power_change,0.)

    def test_selection_validation_empty_group_and_permutation(self):
        s=state();p=FlowMomentumConstraint((1,0,1));forces=ElectricField((.1,-.2,.3)).evaluate(s).forces;before=p.apply(s,forces);order=(3,1,0,2);other=replace(s,ids=tuple(s.ids[i] for i in order),masses=tuple(s.masses[i] for i in order),positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order));self.assertEqual(p.apply(other,tuple(forces[i] for i in order)).forces,tuple(before.forces[i] for i in order));self.assertEqual(replace(p,particles=()).apply(s,forces).forces,forces)
        for options in (dict(directions=(1,0)),dict(directions=(1.,0,0)),dict(directions=(2,0,0)),dict(particles=(4,4)),dict(particles=(True,))):
            with self.assertRaises(ValueError):FlowMomentumConstraint(**options)
        for q in (replace(p,particles=(999,)),replace(p,max_atoms=2)):
            with self.assertRaises(ValueError):q.apply(s,forces)

    def test_nve_preserves_selected_momentum_and_integrated_center_motion(self):
        s=state();p=FlowMomentumConstraint((1,0,1));field=ElectricField((.1,-.2,.3));initial=tuple(fsum(m*v[k] for m,v in zip(s.masses,s.velocities)) for k in range(3));mass=fsum(s.masses);center=tuple(fsum(m*x[k] for m,x in zip(s.masses,s.positions))/mass for k in range(3));dt=.001;steps=80;last=list(velocity_verlet(s,[field,p],dt,steps))[-1][0];momentum=tuple(fsum(m*v[k] for m,v in zip(last.masses,last.velocities)) for k in range(3))
        for k in (0,2):
            self.assertAlmostEqual(momentum[k],initial[k],places=13);actual=fsum(m*x[k] for m,x in zip(last.masses,last.positions))/mass;self.assertAlmostEqual(actual,center[k]+steps*dt*initial[k]/mass,places=13)
        self.assertAlmostEqual(momentum[1],initial[1]+steps*dt*sum(s.charges)*field.field[1],places=13)

    def test_directions_zero_and_source_dynamics_only_contract(self):
        s=state();p=FlowMomentumConstraint((0,0,0));field=UniformField(force=(.1,.2,.3));self.assertEqual(evaluate(s,[field,p]),evaluate(s,[field]));self.assertEqual(s.velocities,state().velocities)
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(s,[field,FlowMomentumConstraint()])


@skipUnless(np is not None,'requires arrays extra')
class FlowMomentumFrames(TestCase):
    def test_point_sphere_body_ensembles_exact_modifier_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[ElectricField((.1,-.2,.3)),FlowMomentumConstraint((1,0,1))]
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in ({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,potentials=models,dt=.0002,steps=12,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[7]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(len(after),6);self.assertIsNone(frames[-1].extended_energy)
                    for a,b in zip(after,frames[7:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_protocol_keeps_modifier_order(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[ElectricField((.1,-.2,.3)),FlowMomentumConstraint((1,0,1))]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,charges=s.charges,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.0002,stages=[dict(name='flow',steps=8),dict(name='nvt',steps=8,nvt=dict(temperature=.2,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[4]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[4:]))
            for a,b in zip(after,frames[4:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
