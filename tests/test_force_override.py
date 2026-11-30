"""Ordered translational force replacement, work, kernels and exact restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,ForceOverride,UniformField,IntrinsicTorque,ViscousDrag,
    LennardJones,HarmonicBonds,BlockRegion,MovingRegion,evaluate,velocity_verlet)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_intrinsic_torque import fixture,shaped
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


OLD=((.1,-.2,.3),(-.4,.5,-.6),(.7,-.8,.9),(-1.,1.1,-1.2))


class ForceOverridePhysics(TestCase):
    def test_component_masks_groups_original_totals_and_100_digit_work(self):
        s=fixture()
        for mask,ids in product(product((False,True),repeat=3),(None,(0,2),())):
            values=tuple(v if active else None for v,active in zip((.2,-.3,.4),mask));r=ForceOverride(values,particles=ids).apply(s,OLD);chosen=set(s.ids if ids is None else ids);expected=tuple(tuple(v if active and pid in chosen else old for active,v,old in zip(mask,(.2,-.3,.4),row)) for pid,row in zip(s.ids,OLD));self.assertEqual(r.forces,expected);self.assertEqual(r.ids,tuple(pid for pid in s.ids if pid in chosen))
            with localcontext() as context:
                context.prec=100;D=Decimal;before=tuple(float(sum(D(OLD[i][k]) for i,pid in enumerate(s.ids) if pid in chosen)) for k in range(3));after=tuple(float(sum(D(expected[i][k]) for i,pid in enumerate(s.ids) if pid in chosen)) for k in range(3));power=float(sum((D(expected[i][k])-D(OLD[i][k]))*D(s.velocities[i][k]) for i,pid in enumerate(s.ids) if pid in chosen for k in range(3)))
            self.assertEqual(r.original_force,before);self.assertEqual(r.resulting_force,after);self.assertEqual(r.mechanical_power_change,power)

    def test_order_preserves_energy_virial_torque_and_later_force(self):
        s=shaped(fixture(),'sphere');base=(UniformField(force=(.1,.2,.3),virial_mode='position'),IntrinsicTorque((.1,.2,.3)));p=ForceOverride((None,0.,-.1));before=evaluate(s,base,virial=True);r=evaluate(s,(*base,p),virial=True);self.assertEqual(r.forces,((.1,0.,-.1),)*4)
        for field in ('torques','energy','virial','virial_lower'):self.assertEqual(getattr(r,field),getattr(before,field))
        later=evaluate(s,(*base,p,UniformField(force=(.1,.2,.3))));self.assertEqual(later.forces,((.2,.2,.19999999999999998),)*4);self.assertEqual(p.evaluate_with_virial(s).virial,(0.,)*6)

    def test_fields_moving_regions_primary_wrapping_and_excluded_singularity(self):
        s=fixture();region=MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.));p=ForceOverride((None,'drive*(1+.01*s)+.001*x/mass',0.),region=region,parameters=(('drive',.01),));r=p.apply(replace(s,step=3),OLD);self.assertIn(1,r.ids)
        for i,pid in enumerate(s.ids):
            expected=.01*1.03+.001*s.positions[i][0]/s.masses[i] if pid in r.ids else OLD[i][1];self.assertAlmostEqual(r.forces[i][1],expected,delta=4*ulp(max(1.,abs(expected))));self.assertEqual(r.forces[i][0],OLD[i][0])
        wound=replace(s,positions=tuple((x+8.,y,z) for x,y,z in s.positions));self.assertEqual(p.apply(wound,OLD).ids,p.apply(s,OLD).ids);s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));r=ForceOverride(('1/x',None,None),region=BlockRegion((1.,8.,-1.,8.,-1.,8.))).apply(s,OLD);self.assertEqual(r.forces[0],OLD[0])

    def test_closed_constant_acceleration_preserved_zero_replaced_axes_all_shapes(self):
        for shape in ('point','sphere','body'):
            geometry={} if shape=='point' else (dict(radii=(.5,),angular_velocities=((.1,.2,.3),)) if shape=='sphere' else dict(semiaxes=((.5,)*3,),angular_momenta=((.02,.04,.06),)));s=State((0,),(2.,),((1.,1.,1.),),((1.,-1.,.2),),**geometry);terms=(UniformField(force=(2.,3.,4.)),ForceOverride((None,0.,1.)));final=list(velocity_verlet(s,terms,.01,100))[-1][0]
            for a,b in zip(final.positions[0],(2.5,0.,1.45)):self.assertAlmostEqual(a,b,delta=3e-14)
            for a,b in zip(final.velocities[0],(2.,-1.,.7)):self.assertAlmostEqual(a,b,delta=3e-14)
            free=list(velocity_verlet(s,(*terms,ForceOverride((0.,)*3)),.01,100))[-1][0];self.assertEqual(free.velocities,s.velocities);self.assertEqual(free.angular_momenta,s.angular_momenta);self.assertEqual(free.angular_velocities,s.angular_velocities)

    def test_velocity_expression_matches_viscous_force_and_cached_discrete_schedule(self):
        s=fixture();first=list(velocity_verlet(s,(ForceOverride(('-.2*vx','-.2*vy','-.2*vz')),),.001,16));second=list(velocity_verlet(s,(ViscousDrag(.2),),.001,16))
        for (a,ra),(b,rb) in zip(first,second):self.assertEqual(a,b);self.assertEqual(ra,rb)

    def test_permutation_cancellation_and_unrequested_diagnostics(self):
        s=fixture();p=ForceOverride((None,.1,None),particles=(0,2));r=p.apply(s,OLD);order=(2,0,3,1);other=p.apply(permuted(s,order),tuple(OLD[i] for i in order));self.assertEqual(other.forces,tuple(r.forces[i] for i in order));self.assertEqual(other.mechanical_power_change,r.mechanical_power_change)
        s=replace(s,velocities=((.1,0.,0.),)*4);old=tuple((1e308 if i<2 else -1e308,0.,0.) for i in range(4));r=ForceOverride((0.,)*3).apply(s,old);self.assertEqual(r.original_force,(0.,)*3);self.assertEqual(r.mechanical_power_change,0.);p=ForceOverride((1e308,0.,0.));self.assertEqual(evaluate(s,(p,)).forces,((1e308,0.,0.),)*4)
        with self.assertRaises(ValueError):p.apply(s)

    def test_json_both_forms_region_roundtrip_and_minimization_guard(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=fixture();p=ForceOverride((None,0.,'drive*x'),region=BlockRegion((-1.,4.,-1.,4.,-1.,4.)),parameters=(('drive',.01),));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                spec=potential_spec(p);params=dict(spec);params.pop('style');entries=dict(force_override=params) if dictionary else [spec];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p);data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)
        with self.assertRaises(ValueError):minimize(s,(ForceOverride((1.,0.,0.)),),MinimizationSettings())

    def test_validation_bounds_and_bounded_iterators(self):
        s=fixture()
        for options in (dict(force=(None,None)),dict(force=(True,None,0.)),dict(force=(float('nan'),None,0.)),dict(force=('unknown',None,None)),dict(max_atoms=0),dict(max_operations=0),dict(particles=(0,0)),dict(region='bad'),dict(parameters=(('drive',True),))):
            args=dict(force=(0.,None,None));args.update(options)
            with self.assertRaises(ValueError):ForceOverride(**args)
        for values in (OLD[:3],OLD+OLD,((1.,2.),)*4,((True,0.,0.),)*4,((float('inf'),0.,0.),)*4):
            with self.assertRaises(ValueError):ForceOverride((None,0.,None)).apply(s,values)
        for policy in (ForceOverride((0.,None,None),max_atoms=3),ForceOverride((0.,None,None),particles=(99,)),ForceOverride((0.,None,None),max_operations=11)):
            with self.assertRaises(ValueError):policy.apply(s,OLD)
        seen=[]
        def rows():
            for i in range(100):seen.append(i);yield (0.,)*3
        with self.assertRaises(ValueError):ForceOverride((0.,)*3).apply(s,rows())
        self.assertEqual(len(seen),5)


@skipUnless(np is not None,'requires arrays extra')
class ForceOverrideContinuation(TestCase):
    def test_direct_primary_pair_and_bond_kernels_obey_override_and_callbacks_follow_it(self):
        from matterweave.array_md import periodic_md
        s=fixture();lj=LennardJones(epsilon=.03);bond=HarmonicBonds(((0,1),),stiffness=.2,length=1.);p=ForceOverride((None,0.,'-.2*vz'));terms=(lj,bond,p);common=dict(masses=s.masses,types=s.types,dt=.0001,steps=8,pressure=True);direct=list(periodic_md(s.positions,s.velocities,s.cell,model=lj,bonds=bond,potentials=(p,),**common));native=list(periodic_md(s.positions,s.velocities,s.cell,potentials=terms,**common))
        for a,b in zip(direct,native):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
        zero=ForceOverride((0.,)*3);frame=next(periodic_md(s.positions,s.velocities,s.cell,model=lj,bonds=bond,potentials=(zero,),dt=.0001,steps=0));np.testing.assert_array_equal(frame.forces,np.zeros((4,3)))
        def later(x,box):return 0.,np.ones_like(x),(0.,)*6
        frame=next(periodic_md(s.positions,s.velocities,s.cell,model=lj,potentials=(zero,),extra_potentials=dict(later=later),dt=.0001,steps=0));np.testing.assert_array_equal(frame.forces,np.ones((4,3)))

    def test_all_shapes_ensembles_and_cached_velocity_field_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for shape,controls in product(('point','sphere','body','mixed'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,94)))):
                s=fixture() if shape=='point' else shaped(fixture(),shape);terms=(NMPair(epsilon=.03),UniformField(force=(.003,-.002,.001)),ForceOverride((None,0.,'drive*(1+.01*s)-.01*vz'),parameters=(('drive',.01),)),UniformField(force=(.001,.002,-.001)));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials,terms)
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                        if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_deleted_source_staged_continuation_and_pressure_enabled_after_save(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.array_md import periodic_md
        s=fixture();terms=(LennardJones(epsilon=.03),ForceOverride((None,0.,'-.2*vz')))
        with TemporaryDirectory() as tmp:
            common=dict(masses=s.masses,potentials=terms,dt=.0001,steps=6);no_pressure=list(periodic_md(s.positions,s.velocities,s.cell,**common));full=list(periodic_md(s.positions,s.velocities,s.cell,pressure=True,**common));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,no_pressure[2]);after=list(restart(saved,steps=4,pressure=True))
            for a,b in zip(after,full[2:]):np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.0001,stages=[dict(name='override',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.potentials,terms)
