#!/usr/bin/env python3
"""Scheduled momentum removal, current groups and exact post-correction restart."""

from dataclasses import replace
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MomentumControl,OneWayGate,BlockRegion,MovingRegion,PlaneRegion,
    State,Cell,UniformField,GroupTorqueDrive,velocity_verlet,evaluate,minimize,Rattle,
    angular_momentum,NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,
    TriclinicNPT,StressNPT)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def state():
    return State((4,9,2,7),(1.,2.,3.,4.),((1.,2.,3.),(2.,2.5,3.1),(2.7,3.,2.),(3.2,2.1,2.4)),((.3,.2,.1),(-.1,.03,.2),(.02,-.04,.1),(-.01,.03,-.02)),Cell((8.,9.,10.)))


def energy(s):return .5*fsum(m*v*v for m,row in zip(s.masses,s.velocities) for v in row)


class ScheduledMomentum(TestCase):
    def test_mass_center_angular_invariants_and_rescaled_translational_energy(self):
        s=state();before=energy(s)
        for rescale in (False,True):
            p=MomentumControl(linear=(1,1,1),angular=True,rescale=rescale);t=p.apply(s)
            for k in range(3):self.assertAlmostEqual(fsum(m*v[k] for m,v in zip(t.masses,t.velocities)),0.,places=14)
            for value in angular_momentum(t,intrinsic=False):self.assertAlmostEqual(value,0.,places=14)
            if rescale:self.assertAlmostEqual(energy(t),before,places=14)
            else:self.assertLess(energy(t),before)
            self.assertEqual(t.positions,s.positions);self.assertEqual(t.removed_dof,s.removed_dof);self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_completed_step_clock_and_no_initial_velocity_change(self):
        s=State((0,),(1.,),((.5,0.,0.),),((.3,0.,0.),));p=MomentumControl(every=3,linear=(1,0,0));models=[UniformField(acceleration=(.4,0.,0.)),p];frames=list(velocity_verlet(s,models,.1,4));self.assertEqual(frames[0][0].velocities,s.velocities);self.assertAlmostEqual(frames[2][0].velocities[0][0],.38,places=15);self.assertAlmostEqual(frames[3][0].positions[0][0],.608,places=15);self.assertEqual(frames[3][0].velocities[0][0],0.);self.assertAlmostEqual(frames[4][0].velocities[0][0],.04,places=15);self.assertEqual(list(velocity_verlet(replace(s,step=5),models,.1,1))[-1][0].velocities[0][0],0.)

    def test_current_region_subset_lazy_pose_and_preserved_finite_spin(self):
        s=replace(state(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4,charges=(1.,-1.,1.,-1.));region=BlockRegion((0.,2.5,0.,8.,0.,8.));p=MomentumControl(region=region);t=p.apply(s)
        for k in range(3):self.assertAlmostEqual(t.masses[0]*t.velocities[0][k]+t.masses[1]*t.velocities[1][k],0.,places=14)
        self.assertEqual(t.velocities[2:],s.velocities[2:]);self.assertEqual(t.angular_velocities,s.angular_velocities);self.assertEqual(t.radii,s.radii);self.assertEqual(t.charges,s.charges)
        lazy=replace(p,every=3,region=MovingRegion(PlaneRegion((-2.,0.,0.),(1.,0.,0.)),displacement=('1/(s-1)',0.,0.)));unused=replace(s,step=1);self.assertIs(lazy.apply(unused),unused);self.assertEqual(evaluate(unused,[lazy]).forces,((0.,)*3,)*4)

    def test_end_operation_order_and_zero_remaining_energy(self):
        s=State((0,1),(1.,2.),((1.,0.,0.),(2.,0.,0.)),((.3,0.,0.),(-.1,0.,0.)));p=MomentumControl(linear=(1,0,0));gate=OneWayGate(BlockRegion((-10.,10.)*3));a=list(velocity_verlet(s,[gate,p],.01,1))[-1][0];b=list(velocity_verlet(s,[p,gate],.01,1))[-1][0];self.assertAlmostEqual(fsum(m*v[0] for m,v in zip(a.masses,a.velocities)),0.,places=15);self.assertGreater(fsum(m*v[0] for m,v in zip(b.masses,b.velocities)),0.)
        single=State((0,),(1.,),((0.,)*3,),((.3,.2,.1),));self.assertEqual(MomentumControl(rescale=True).apply(single).velocities,((0.,)*3,));self.assertIs(MomentumControl(particles=()).apply(s),s)

    def test_validation_and_unconstrained_dynamics_contract(self):
        for options in (dict(every=0),dict(linear=(1,0)),dict(linear=(1.,0,0)),dict(angular=1),dict(rescale=1),dict(particles=(4,4)),dict(eigen_tolerance=1.)):
            with self.assertRaises(ValueError):MomentumControl(**options)
        for p in (MomentumControl(particles=(999,)),MomentumControl(max_atoms=2)):
            with self.assertRaises(ValueError):p.apply(state())
        p=MomentumControl()
        with self.assertRaisesRegex(ValueError,'RATTLE'):list(velocity_verlet(state(),[p],.01,1,constraints=Rattle(((4,9,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(state(),[p])


@skipUnless(np is not None,'requires arrays extra')
class ScheduledMomentumFrames(TestCase):
    def test_mass_broadcasting_and_post_correction_kinetic_tensor(self):
        from matterweave.array_md import periodic_md
        s=state();p=MomentumControl(linear=(1,1,1));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.001,steps=1,pressure=True));f=frames[-1]
        for k in range(3):self.assertAlmostEqual(fsum(m*v[k] for m,v in zip(s.masses,f.velocities)),0.,places=14)
        expected=fsum(m*v[0]*v[1] for m,v in zip(s.masses,f.velocities))/s.cell.volume;self.assertEqual(f.pressure_tensor.xy,expected);self.assertIsNone(f.extended_energy)

    def test_all_shapes_pressure_modes_and_after_removal_force_cache(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[GroupTorqueDrive((.01,-.02,.03)),MomentumControl(every=3,angular=True,rescale=True)];baths=({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))),dict(npt=IsotropicNPT(.2,.001,.3,1.)),dict(npt=AnisotropicNPT(.2,.001,.3,1.)),dict(npt=TriclinicNPT(.2,.001,.3,1.)),dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in baths:
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0002,steps=12,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[6]);after=list(restart(path,steps=6,pressure=True));self.assertEqual(len(after),7)
                    for a,b in zip(after,frames[6:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_protocol_and_dynamic_region_serialization(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[UniformField(acceleration=(.01,0.,0.)),MomentumControl(every=3,region=MovingRegion(BlockRegion((0.,2.5,0.,8.,0.,8.)),displacement=('.001*s',0.,0.)))]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='remove',steps=6),dict(name='bath',steps=6,nvt=dict(temperature=.2,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
