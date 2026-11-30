"""Ordered Cundall force processing, contact memory and exact continuation."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CundallDamping,UniformField,IntrinsicTorque,LennardJones,HarmonicBonds,State,evaluate,velocity_verlet
from matterweave.native import potential_spec,potential_from_spec,split_potentials
from tests.test_cundall_damping import DampedForces
from tests.test_sphere_rotational_drag import system

try:
    import numpy as np
except ImportError:
    np=None


def models(options=None):
    return (LennardJones(epsilon=.03),UniformField(force=(.01,-.02,.03)),IntrinsicTorque((.001,-.002,.003)),CundallDamping(.4,.3,**(options or {})))


class CundallDynamicsPhysics(TestCase):
    def test_ordered_force_torque_correction_retains_base_energy_and_virial(self):
        s=system();terms=models();base=evaluate(s,terms[:-1],virial=True);expected=terms[-1].apply(s,base.forces,base.torques);r=evaluate(s,terms,virial=True);self.assertEqual(r.forces,expected.forces);self.assertEqual(r.torques,expected.torques);self.assertEqual(r.energy,base.energy);self.assertEqual(r.virial,base.virial);self.assertEqual(r.virial_lower,base.virial_lower)
        drive=UniformField(force=(.1,0.,0.));after=evaluate(s,(*terms,drive));before=evaluate(s,(*terms[:-1],drive,terms[-1]));self.assertNotEqual(after.forces,before.forces);self.assertEqual(evaluate(s,(terms[-1],*terms[:-1])),evaluate(s,terms[:-1]));self.assertEqual(evaluate(s,(terms[-1],)).forces,((0.,)*3,)*4);self.assertEqual(terms[-1].evaluate_with_virial(s).virial,(0.,)*6)
        second=CundallDamping(.2,.1);expected=second.apply(s,r.forces,r.torques);twice=evaluate(s,(*terms,second));self.assertEqual(twice.forces,expected.forces);self.assertEqual(twice.torques,expected.torques)

    def test_serial_trajectory_matches_explicit_snapshot_callback(self):
        s=system();terms=models(dict(scale='1+.01*s+.1*radius'));direct=list(velocity_verlet(s,terms,.0001,16,virial=True));callback=list(velocity_verlet(s,(DampedForces(terms[-1],terms[:-1]),),.0001,16,virial=True));self.assertEqual(direct,callback)

    def test_native_partition_preserves_all_term_order_around_modifiers(self):
        s=system();lj=LennardJones(epsilon=.03);bond=HarmonicBonds(((0,1),),stiffness=.2,length=1.);policy=CundallDamping(.4,.3)
        for terms in ((policy,lj,bond),(lj,policy,bond),(lj,bond,policy)):
            partition=split_potentials(terms);self.assertEqual(partition,dict(potentials=terms));self.assertEqual(evaluate(s,partition['potentials']),evaluate(s,terms))
        self.assertEqual(split_potentials((lj,bond)),dict(model=lj,bonds=bond))

    def test_contact_time_and_memory_and_mdr_radius_metadata_are_retained(self):
        from matterweave import GranularSDS
        from tests.test_granular_sds import pair
        from tests.test_mdr import pair as mdr_pair,model as mdr_model
        s=pair();contact=GranularSDS(normal_stiffness=100.,tangential_stiffness=20.,friction=10.,rolling=(10.,.2,10.),twisting=(2.,.1,10.));policy=CundallDamping(.4,.3,scale='radius');base=evaluate(s,(contact,),contact_dt=.01,virial=True);r=evaluate(s,(contact,policy),contact_dt=.01,virial=True);expected=policy.apply(s,base.forces,base.torques);self.assertEqual(r.forces,expected.forces);self.assertEqual(r.torques,expected.torques);self.assertEqual(r.contact_history,base.contact_history);self.assertEqual(r.energy,base.energy);self.assertEqual(r.virial,base.virial);self.assertNotEqual(r.contact_history,evaluate(s,(contact,policy),contact_dt=0.).contact_history)
        s=mdr_pair();s=replace(s,positions=(s.positions[0],(2.99,2.,2.)));contact=mdr_model();base=evaluate(s,(contact,),contact_dt=.001,virial=True);r=evaluate(s,(contact,policy),contact_dt=.001,virial=True);prepared=replace(s,radii=base.updated_radii);expected=policy.apply(prepared,base.forces,base.torques);self.assertEqual(r.forces,expected.forces);self.assertEqual(r.torques,expected.torques);self.assertEqual(r.updated_radii,base.updated_radii);self.assertEqual(r.contact_history,base.contact_history);self.assertIsNotNone(r.updated_radii)

    def test_json_spec_both_forms_and_energy_minimization_guard(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=system()
        for options,dictionary in product((dict(type_scales=((1,.5),(2,2.))),dict(scale='factor*radius^2',parameters=(('factor',2.),))),(False,True)):
            p=CundallDamping(.4,.3,**options);spec=potential_spec(p);self.assertEqual(potential_from_spec(json.loads(json.dumps(spec))),p)
            with TemporaryDirectory() as tmp:
                params=dict(spec);params.pop('style');entries=dict(cundall_damping=params) if dictionary else [spec];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=entries,dt=.0001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p);data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)
            with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())

    def test_force_evaluation_does_not_require_unrequested_power_to_fit(self):
        s=State((0,),(1.,),((0.,)*3,),((1e308,0.,0.),),radii=(.5,),angular_velocities=((0.,)*3,));drive=UniformField(force=(1e308,0.,0.));p=CundallDamping(.5,0.);self.assertEqual(evaluate(s,(drive,p)).forces,((5e307,0.,0.),))
        with self.assertRaises(ValueError):p.apply(s,((1e308,0.,0.),))


@skipUnless(np is not None,'requires arrays extra')
class CundallDynamicsContinuation(TestCase):
    def test_scaling_modes_all_ensembles_and_cached_force_torque_continue_exactly(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for options,controls in product(({},dict(type_scales=((1,.5),(2,2.))),dict(scale='factor*radius^2*(1+.01*s)',parameters=(('factor',2.),))),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,92)))):
                terms=models(options);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=terms,dt=.0001,steps=8,pressure=True,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials,terms)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)
                if not controls:
                    serial=list(velocity_verlet(s,terms,.0001,8,virial=True))
                    # Array sphere masses retain NumPy scalars; pair arithmetic can differ by rounding.
                    for frame,(state,result) in zip(frames,serial):np.testing.assert_allclose(frame.positions,state.positions,rtol=0.,atol=3e-15);np.testing.assert_allclose(frame.forces,result.forces,rtol=0.,atol=1e-15)

    def test_contact_history_continuation_keeps_contact_indices_through_modifiers(self):
        from matterweave import GranularSDS
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_granular_sds import pair
        s=pair();contact=GranularSDS(normal_stiffness=100.,tangential_stiffness=20.,friction=10.,rolling=(10.,.2,10.),twisting=(2.,.1,10.));terms=(contact,CundallDamping(.4,.3),UniformField(force=(.01,0.,0.)));frames=list(periodic_md(s.positions,s.velocities,(8.,)*3,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=terms,dt=.0001,steps=8,pressure=True))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.contact_history,b.contact_history)

    def test_staged_deleted_source_preserves_order_and_cached_integration_stage(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();terms=models(dict(scale='factor*radius^2',parameters=(('factor',2.),)))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.0001,stages=[dict(name='damped',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);np.testing.assert_array_equal(a.torques,b.torques);self.assertEqual(a.settings.potentials,terms)
