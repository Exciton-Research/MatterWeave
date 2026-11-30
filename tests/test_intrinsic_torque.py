"""Per-owner torque fields, spin motion, region schedules and exact restart."""

from dataclasses import replace
from itertools import product
import json
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,IntrinsicTorque,BlockRegion,MovingRegion,
    evaluate,velocity_verlet)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_heat_exchange import fixture

try:
    import numpy as np
except ImportError:
    np=None


def shaped(s,shape):
    if shape=='sphere':return replace(s,radii=(.2,.3,.4,.5),angular_velocities=((.1,.2,.3),)*4)
    axes=((.2,.3,.4),)*4
    if shape=='mixed':axes=((0.,)*3,*axes[1:])
    return replace(s,semiaxes=axes,angular_momenta=tuple((.01,.02,.03) if any(row) else (0.,)*3 for row in axes))


class IntrinsicTorquePhysics(TestCase):
    def test_direct_torque_forces_energy_virial_mass_independence_and_composition(self):
        torque=(.1,.2,-.3)
        for shape,ids in product(('sphere','body'),(None,(0,2),())):
            s=shaped(fixture(),shape);p=IntrinsicTorque(torque,particles=ids);r=evaluate(s,(p,),virial=True);selected=set(s.ids if ids is None else ids);expected=tuple(torque if pid in selected else (0.,)*3 for pid in s.ids);self.assertEqual(r.torques,expected);self.assertEqual(r.forces,((0.,)*3,)*4);self.assertEqual(r.energy,0.);self.assertEqual(r.virial,(0.,)*6);self.assertEqual(p.total_torque(s),tuple(sum(row[k] for row in expected) for k in range(3)));self.assertEqual(evaluate(replace(s,masses=(4.,3.,2.,1.)),(p,)).torques,expected);self.assertEqual(evaluate(s,(p,p)).torques,tuple(tuple(2*v for v in row) for row in expected))

    def test_schedule_start_step_region_wrapping_and_moving_region(self):
        s=shaped(fixture(),'sphere');region=BlockRegion((-1.,3.3,-1.,4.,-1.,4.));p=IntrinsicTorque((.1,0.,0.),every=3,region=region);selected=tuple(pid for pid,row in zip(s.ids,s.positions) if row[0]<=3.3)
        for step in range(7):
            current=replace(s,step=step);r=evaluate(current,(p,));self.assertEqual(r.torques,tuple((.1,0.,0.) if pid in selected and step%3==0 else (0.,)*3 for pid in s.ids))
        wound=replace(s,positions=tuple((x+8,y,z) for x,y,z in s.positions));self.assertEqual(evaluate(wound,(p,)).torques,evaluate(s,(p,)).torques);moving=MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.));p=IntrinsicTorque((.1,0.,0.),region=moving);self.assertNotEqual(evaluate(replace(s,step=1),(p,)).torques,evaluate(replace(s,step=3),(p,)).torques)

    def test_closed_sphere_spin_acceleration_energy_and_no_translation(self):
        s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),radii=(.5,),angular_velocities=((0.,0.,.2),));p=IntrinsicTorque((0.,0.,.1));final=list(velocity_verlet(s,(p,),.01,100))[-1][0];self.assertEqual(final.positions,s.positions);self.assertEqual(final.velocities,s.velocities);self.assertAlmostEqual(final.angular_velocities[0][2],.7,delta=6e-15);self.assertAlmostEqual(final.rotational_kinetic_energy-s.rotational_kinetic_energy,.045,delta=1e-15)

    def test_closed_body_angular_momentum_and_orientation(self):
        s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),semiaxes=((.5,)*3,),angular_momenta=((0.,0.,.04),));p=IntrinsicTorque((0.,0.,.1));final=list(velocity_verlet(s,(p,),.01,100))[-1][0];self.assertAlmostEqual(final.angular_momenta[0][2],.14,delta=3e-15)
        for a,b in zip(final.quaternions[0],(cos(.225),0.,0.,sin(.225))):self.assertAlmostEqual(a,b,delta=4e-15)

    def test_mixed_point_slots_inactive_zero_and_minimization_guard(self):
        from matterweave.minimization import minimize,MinimizationSettings
        s=shaped(fixture(),'mixed');p=IntrinsicTorque((.1,.2,.3),particles=(1,2,3));self.assertEqual(evaluate(s,(p,)).torques[0],(0.,)*3)
        with self.assertRaises(ValueError):evaluate(s,(IntrinsicTorque((.1,.2,.3)),))
        point=fixture();self.assertIsNone(evaluate(point,(IntrinsicTorque((0.,)*3),)).torques);self.assertIsNone(evaluate(replace(point,step=1),(IntrinsicTorque((.1,0.,0.),every=3),)).torques)
        with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())

    def test_spec_json_both_forms_region_roundtrip_and_missing_ids(self):
        from matterweave.runfile import read_run
        s=shaped(fixture(),'sphere');p=IntrinsicTorque((.1,.2,.3),particles=(0,2),every=3,region=BlockRegion((-1.,4.,-1.,4.,-1.,4.)));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=potential_spec(p);params.pop('style');entries=dict(intrinsic_torque=params) if dictionary else [dict(params,style='intrinsic_torque')];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=entries,dt=.001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p)
        with self.assertRaises(ValueError):evaluate(s,(IntrinsicTorque((.1,0.,0.),particles=(99,)),))

    def test_invalid_parameters_bounded_iterators_and_large_finite_torque(self):
        for params in (dict(torque=(1.,2.)),dict(torque=(True,0.,0.)),dict(torque=(float('inf'),0.,0.)),dict(every=0),dict(every=True),dict(particles=(0,0)),dict(max_atoms=0),dict(region='bad')):
            args=dict(torque=(.1,.2,.3));args.update(params)
            with self.assertRaises(ValueError):IntrinsicTorque(**args)
        s=shaped(fixture(),'sphere')
        with self.assertRaises(ValueError):evaluate(s,(IntrinsicTorque((.1,.2,.3),max_atoms=3),))
        self.assertEqual(evaluate(s,(IntrinsicTorque((1e308,0.,0.)),)).torques,((1e308,0.,0.),)*4)
        with self.assertRaises(ValueError):IntrinsicTorque((1e308,0.,0.)).total_torque(s)
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):IntrinsicTorque((.1,.2,.3),particles=values(),max_atoms=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class IntrinsicTorqueContinuation(TestCase):
    def test_all_ensembles_and_finite_shapes_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();region=MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.));model=IntrinsicTorque((.01,.02,.03),every=3,region=region,particles=(1,2,3))
        with TemporaryDirectory() as tmp:
            for shape,controls in product(('sphere','body','mixed'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,86)))):
                current=shaped(s,shape);geometry=dict(radii=current.radii,angular_velocities=current.angular_velocities,semiaxes=current.semiaxes,quaternions=current.quaternions,angular_momenta=current.angular_momenta);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_staged_json_deleted_source_and_checkpoint_continue_exactly(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=shaped(fixture(),'sphere');p=IntrinsicTorque((.01,.02,.03),every=3,region=BlockRegion((-1.,4.,-1.,4.,-1.,4.)))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=[potential_spec(p)],dt=.0001,stages=[dict(name='drive',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities);np.testing.assert_array_equal(a.torques,b.torques);self.assertEqual(a.settings.potentials[0],p)
