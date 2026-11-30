#!/usr/bin/env python3
"""End-of-step gate timing, region membership and exact cached-force restart."""

from dataclasses import replace
import json
from math import copysign
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (OneWayGate,BlockRegion,PlaneRegion,SphereRegion,MovingRegion,
    BreathingRegion,UnionRegion,IntersectionRegion,State,Cell,UniformField,
    GroupTorqueDrive,evaluate,velocity_verlet,minimize,Rattle,NoseHoover,Langevin,
    AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def region():return BlockRegion((-100.,100.)*3)


def state():
    return State((4,9),(1.,2.),((.5,.5,.5),(2.,.5,.5)),((-.3,.2,-.1),(.1,-.2,.3)),Cell((8.,)*3))


class OneWay(TestCase):
    def test_six_directions_selection_energy_and_signed_zero(self):
        s=state()
        for direction in ('x','-x','y','-y','z','-z'):
            p=OneWayGate(region(),direction,particles=(4,));t=p.apply(s);axis='xyz'.index(direction[-1]);sign=-1 if direction.startswith('-') else 1;expected=list(s.velocities[0]);expected[axis]=sign*abs(expected[axis]);self.assertEqual(t.velocities[0],tuple(expected));self.assertEqual(t.velocities[1],s.velocities[1]);self.assertEqual(t.positions,s.positions);self.assertEqual(t.kinetic_energy,s.kinetic_energy);self.assertEqual(potential_from_spec(potential_spec(p)),p)
        zero=replace(s,velocities=((-0.,.2,-.1),s.velocities[1]));self.assertIs(OneWayGate(region()).apply(zero),zero);self.assertEqual(copysign(1.,zero.velocities[0][0]),-1.)

    def test_after_complete_kick_and_absolute_schedule_without_initial_action(self):
        s=State((0,),(1.,),((.5,0.,0.),),((-.3,0.,0.),));field=UniformField(acceleration=(.4,0.,0.));p=OneWayGate(region());frames=list(velocity_verlet(s,[field,p],.1,2));self.assertEqual(frames[0][0].velocities,s.velocities);self.assertAlmostEqual(frames[1][0].positions[0][0],.472,places=15);self.assertAlmostEqual(frames[1][0].velocities[0][0],.26,places=15);self.assertAlmostEqual(frames[2][0].positions[0][0],.5,places=15);self.assertAlmostEqual(frames[2][0].velocities[0][0],.3,places=15)
        p=replace(p,every=3);frames=list(velocity_verlet(s,[field,p],.1,3));self.assertLess(frames[1][0].velocities[0][0],0.);self.assertLess(frames[2][0].velocities[0][0],0.);self.assertAlmostEqual(frames[3][0].velocities[0][0],.18,places=15);shifted=list(velocity_verlet(replace(s,step=5),[field,p],.1,1));self.assertAlmostEqual(shifted[-1][0].velocities[0][0],.26,places=15)

    def test_current_region_closed_boundary_periodic_winding_and_lazy_pose(self):
        s=state();p=OneWayGate(BlockRegion((0.,1.,0.,1.,0.,1.)));t=p.apply(s);self.assertEqual(t.velocities[0][0],.3);self.assertEqual(t.velocities[1],s.velocities[1]);boundary=replace(s,positions=((1.,.5,.5),s.positions[1]));self.assertEqual(p.apply(boundary).velocities[0][0],.3);wrapped=replace(s,cell=Cell((8.,)*3,(.5,0.,0.)),positions=((8.5,.5,.5),s.positions[1]));self.assertEqual(p.apply(wrapped).velocities[0][0],.3)
        lazy=OneWayGate(MovingRegion(PlaneRegion((-2.,0.,0.),(1.,0.,0.)),displacement=('1/s',0.,0.)));self.assertEqual(evaluate(s,[lazy]).forces,((0.,)*3,)*2);self.assertEqual(list(velocity_verlet(s,[lazy],.01,1))[-1][0].velocities[0][0],.3)
        intermittent=replace(lazy,region=MovingRegion(lazy.region.region,displacement=('1/(s-2)',0.,0.)),every=3);self.assertEqual(len(list(velocity_verlet(s,[intermittent],.01,4))),5)

    def test_nested_moving_breathing_volumes_and_order(self):
        r=IntersectionRegion((UnionRegion((BreathingRegion(SphereRegion((0.,)*3,2.),'2+.001*s'),SphereRegion((4.,0.,0.),1.))),PlaneRegion((-1.,0.,0.),(1.,0.,0.))));s=state();p=OneWayGate(r);self.assertEqual(p.apply(s).velocities[0][0],.3);self.assertEqual(potential_from_spec(potential_spec(p)),p);a=OneWayGate(region(),'x');b=OneWayGate(region(),'-x');negative=list(velocity_verlet(s,[a,b],.01,1))[-1][0];positive=list(velocity_verlet(s,[b,a],.01,1))[-1][0];self.assertLess(negative.velocities[0][0],0.);self.assertGreater(positive.velocities[0][0],0.)

    def test_body_charge_and_rotation_metadata_are_unchanged(self):
        s=replace(state(),charges=(1.,-1.),charge_velocities=(.1,-.1),semiaxes=((.2,.3,.4),)*2,quaternions=((.8,0.,.6,0.),)*2,angular_momenta=((.01,.02,.03),)*2);t=OneWayGate(region()).apply(s)
        for name in ('charges','charge_velocities','semiaxes','quaternions','angular_momenta','removed_dof','contact_history'):self.assertEqual(getattr(t,name),getattr(s,name))
        self.assertEqual(t.kinetic_energy,s.kinetic_energy)

    def test_invalid_inputs_and_rattle_minimization_guards(self):
        for options in (dict(direction='xy'),dict(every=0),dict(particles=(4,4)),dict(particles=(True,)),dict(max_atoms=0)):
            with self.assertRaises(ValueError):OneWayGate(region(),**options)
        for p in (OneWayGate(region(),particles=(999,)),OneWayGate(region(),max_atoms=1)):
            with self.assertRaises(ValueError):p.apply(state())
        p=OneWayGate(region())
        with self.assertRaisesRegex(ValueError,'RATTLE'):list(velocity_verlet(state(),[p],.01,1,constraints=Rattle(((4,9,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(state(),[p])


@skipUnless(np is not None,'requires arrays extra')
class OneWayFrames(TestCase):
    def test_optimized_point_pressure_uses_after_gate_velocities(self):
        from matterweave.array_md import periodic_md
        s=state();p=OneWayGate(region(),'x');frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.01,steps=1,pressure=True));self.assertLess(frames[0].pressure_tensor.xy,0.);self.assertGreater(frames[1].pressure_tensor.xy,0.)

    def test_all_shapes_ensembles_and_after_gate_force_cache_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=State(range(4),(1.,)*4,((3.,2.,4.),(3.,6.,4.),(5.,2.,4.),(5.,6.,4.)),((-.3,.2,-.1),)*4,Cell((12.,)*3));models=[GroupTorqueDrive((.01,-.02,.03)),OneWayGate(region(),'x',every=3)];baths=({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))),dict(npt=IsotropicNPT(.2,.001,.3,1.)),dict(npt=AnisotropicNPT(.2,.001,.3,1.)),dict(npt=TriclinicNPT(.2,.001,.3,1.)),dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in baths:
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0002,steps=12,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[6]);after=list(restart(path,steps=6,pressure=True));self.assertEqual(len(after),7);self.assertTrue(all(v>=0 for v in frames[6].velocities[:,0]))
                    for a,b in zip(after,frames[6:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_protocol_after_scheduled_impulse(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[UniformField(acceleration=(.01,0.,0.)),OneWayGate(region(),'x',every=3)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='gate',steps=6),dict(name='bath',steps=6,nvt=dict(temperature=.2,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
