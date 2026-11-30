"""Ordered torque replacement, preserved axes, work and exact continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,TorqueOverride,IntrinsicTorque,UniformField,
    BlockRegion,MovingRegion,evaluate,velocity_verlet)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_intrinsic_torque import fixture,shaped
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


OLD=((.1,-.2,.3),(-.4,.5,-.6),(.7,-.8,.9),(-1.,1.1,-1.2))


class TorqueOverridePhysics(TestCase):
    def test_component_masks_groups_original_totals_and_100_digit_mechanical_power(self):
        s=shaped(fixture(),'sphere')
        for mask,ids in product(product((False,True),repeat=3),(None,(0,2),())):
            values=tuple(v if active else None for v,active in zip((.2,-.3,.4),mask));policy=TorqueOverride(values,particles=ids);r=policy.apply(s,OLD);chosen=set(s.ids if ids is None else ids);expected=tuple(tuple(v if active and pid in chosen else old for active,v,old in zip(mask,(.2,-.3,.4),row)) for pid,row in zip(s.ids,OLD));self.assertEqual(r.torques,expected);self.assertEqual(r.ids,tuple(pid for pid in s.ids if pid in chosen))
            with localcontext() as context:
                context.prec=100;D=Decimal;before=tuple(float(sum(D(OLD[i][k]) for i,pid in enumerate(s.ids) if pid in chosen)) for k in range(3));after=tuple(float(sum(D(expected[i][k]) for i,pid in enumerate(s.ids) if pid in chosen)) for k in range(3));power=float(sum((D(expected[i][k])-D(OLD[i][k]))*D(s.angular_velocities[i][k]) for i,pid in enumerate(s.ids) if pid in chosen for k in range(3)))
            self.assertEqual(r.original_torque,before);self.assertEqual(r.resulting_torque,after);self.assertEqual(r.mechanical_power_change,power)

    def test_ordered_evaluation_preserves_force_energy_virial_and_later_torque(self):
        s=shaped(fixture(),'sphere');base=(UniformField(force=(.1,.2,.3),virial_mode='position'),IntrinsicTorque((.1,.2,.3)));p=TorqueOverride((None,0.,-.1));before=evaluate(s,base,virial=True);r=evaluate(s,(*base,p),virial=True);self.assertEqual(r.torques,((.1,0.,-.1),)*4)
        for field in ('forces','energy','virial','virial_lower'):self.assertEqual(getattr(r,field),getattr(before,field))
        later=evaluate(s,(*base,p,IntrinsicTorque((.1,.2,.3))));self.assertEqual(later.torques,((.2,.2,.19999999999999998),)*4);self.assertEqual(evaluate(s,(p,*base)).torques,tuple(tuple(a+b for a,b in zip(t,(.1,.2,.3))) for t in p.evaluate(s).torques))

    def test_fields_regions_moving_membership_wrapping_and_excluded_singularity(self):
        s=shaped(fixture(),'sphere');region=BlockRegion((-1.,3.05,-1.,4.,-1.,4.));p=TorqueOverride((None,'drive*(1+.01*s)+.001*x/mass',0.),region=MovingRegion(region,displacement=('.02*s',0.,0.)),parameters=(('drive',.01),));r=p.apply(replace(s,step=3),OLD);self.assertIn(1,r.ids)
        for i,pid in enumerate(s.ids):
            expected=.01*1.03+.001*s.positions[i][0]/s.masses[i] if pid in r.ids else OLD[i][1];self.assertAlmostEqual(r.torques[i][1],expected,delta=4*ulp(max(1.,abs(expected))));self.assertEqual(r.torques[i][0],OLD[i][0])
        wound=replace(s,positions=tuple((x+8.,y,z) for x,y,z in s.positions));self.assertEqual(p.apply(wound,OLD).ids,p.apply(s,OLD).ids)
        s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));r=TorqueOverride(('1/x',None,None),region=BlockRegion((1.,8.,-1.,8.,-1.,8.))).apply(s,OLD);self.assertEqual(r.torques[0],OLD[0])

    def test_closed_sphere_and_body_spin_constant_overrides_and_free_spin(self):
        for shape in ('sphere','body'):
            geometry=dict(radii=(.5,),angular_velocities=((.1,.2,.3),)) if shape=='sphere' else dict(semiaxes=((.5,)*3,),angular_momenta=((.02,.04,.06),));s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),**geometry);terms=(IntrinsicTorque((.1,.2,.3)),TorqueOverride((None,0.,.1)));final=list(velocity_verlet(s,terms,.01,100))[-1][0];target=(.6,.2,.8) if shape=='sphere' else (.12,.04,.16);actual=final.angular_velocities[0] if shape=='sphere' else final.angular_momenta[0]
            for a,b in zip(actual,target):self.assertAlmostEqual(a,b,delta=1e-14)
            free=list(velocity_verlet(s,(*terms,TorqueOverride((0.,0.,0.))),.01,20))[-1][0];self.assertEqual(free.angular_velocities,s.angular_velocities);self.assertEqual(free.angular_momenta,s.angular_momenta)

    def test_mixed_points_allow_zero_and_preserved_empty_slots_and_reject_nonzero(self):
        s=shaped(fixture(),'mixed');p=TorqueOverride((.1,None,.2),particles=(1,2,3));r=evaluate(s,(p,));self.assertEqual(r.torques[0],(0.,)*3)
        with self.assertRaises(ValueError):evaluate(s,(TorqueOverride((.1,0.,0.)),))
        point=fixture();self.assertIsNone(evaluate(point,(TorqueOverride((0.,None,0.)),)).torques);self.assertIsNone(TorqueOverride((None,None,None)).evaluate(point).torques);self.assertEqual(TorqueOverride((0.,0.,0.)).apply(point).torques,((0.,)*3,)*4)
        with self.assertRaises(ValueError):TorqueOverride((0.,0.,0.)).apply(point,OLD)

    def test_permutation_full_order_and_unrepresentable_diagnostics_independent_of_forces(self):
        s=shaped(fixture(),'sphere');p=TorqueOverride((None,.1,None),particles=(0,2));r=p.apply(s,OLD);order=(2,0,3,1);other=p.apply(permuted(s,order),tuple(OLD[i] for i in order));self.assertEqual(other.torques,tuple(r.torques[i] for i in order));self.assertEqual(other.mechanical_power_change,r.mechanical_power_change)
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,radii=(.5,)*2,angular_velocities=((0.,)*3,)*2);p=TorqueOverride((1e308,0.,0.));self.assertEqual(evaluate(s,(p,)).torques,((1e308,0.,0.),)*2)
        with self.assertRaises(ValueError):p.apply(s)

    def test_spec_json_both_forms_regions_and_minimization_rejection(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=shaped(fixture(),'sphere');p=TorqueOverride((None,0.,'drive*x'),region=BlockRegion((-1.,4.,-1.,4.,-1.,4.)),parameters=(('drive',.01),));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                spec=potential_spec(p);params=dict(spec);params.pop('style');entries=dict(torque_override=params) if dictionary else [spec];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=entries,dt=.0001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p);data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)
        with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())

    def test_validation_bounds_and_bounded_vector_and_component_iterators(self):
        s=shaped(fixture(),'sphere')
        for options in (dict(torque=(None,None)),dict(torque=(True,None,0.)),dict(torque=(float('nan'),None,0.)),dict(torque=('unknown',None,None)),dict(max_atoms=0),dict(max_operations=0),dict(particles=(0,0)),dict(region='bad'),dict(parameters=(('drive',True),))):
            args=dict(torque=(0.,None,None));args.update(options)
            with self.assertRaises(ValueError):TorqueOverride(**args)
        for torques in (OLD[:3],OLD+OLD,((1.,2.),)*4,((True,0.,0.),)*4,((float('inf'),0.,0.),)*4):
            with self.assertRaises(ValueError):TorqueOverride((None,0.,None)).apply(s,torques)
        for policy in (TorqueOverride((0.,None,None),max_atoms=3),TorqueOverride((0.,None,None),particles=(99,)),TorqueOverride((0.,None,None),max_operations=11)):
            with self.assertRaises(ValueError):policy.apply(s,OLD)
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield None
        with self.assertRaises(ValueError):TorqueOverride(values())
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class TorqueOverrideContinuation(TestCase):
    def test_all_shapes_ensembles_and_cached_torque_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for shape,controls in product(('sphere','body','mixed'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,93)))):
                s=shaped(fixture(),shape);finite=(1,2,3) if shape=='mixed' else s.ids;terms=(NMPair(epsilon=.03),IntrinsicTorque((.003,-.002,.001),particles=finite),TorqueOverride((None,0.,'drive*(1+.01*s)'),particles=finite,parameters=(('drive',.01),)),IntrinsicTorque((0.,.001,0.),particles=finite));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials,terms)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_point_noop_modifier_and_deleted_source_staged_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.array_md import periodic_md
        with TemporaryDirectory() as tmp:
            s=fixture();terms=(TorqueOverride((None,0.,0.)),);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=terms,dt=.0001,steps=6,pressure=True));path=Path(tmp)/'point.npz';save_checkpoint(path,frames[2]);after=list(restart(path,steps=4,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
            s=shaped(s,'sphere');terms=(IntrinsicTorque((.01,.02,.03)),TorqueOverride((None,0.,'drive*x'),parameters=(('drive',.01),)));path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.0001,stages=[dict(name='override',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'staged.npz';save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.torques,b.torques);self.assertEqual(a.settings.potentials,terms)
