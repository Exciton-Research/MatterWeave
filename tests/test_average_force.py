"""Arithmetic force averaging, equal offsets, cancellation and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,AverageForce,ForceOverride,UniformField,
    IntrinsicTorque,LennardJones,HarmonicBonds,BlockRegion,MovingRegion,evaluate,velocity_verlet)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_intrinsic_torque import fixture,shaped
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


OLD=((.1,-.2,.3),(-.4,.5,-.6),(.7,-.8,.9),(-1.,1.1,-1.2))


class AverageForcePhysics(TestCase):
    def test_100_digit_mean_offset_masks_groups_original_totals_and_work(self):
        s=fixture()
        for mask,ids in product(product((False,True),repeat=3),(None,(0,2),())):
            settings=tuple(v if active else None for v,active in zip((.2,-.3,.4),mask));r=AverageForce(settings,particles=ids).apply(s,OLD);chosen=set(s.ids if ids is None else ids);indices=tuple(i for i,pid in enumerate(s.ids) if pid in chosen)
            with localcontext() as context:
                context.prec=100;D=Decimal;means=tuple(sum(D(OLD[i][k]) for i in indices)/len(indices) if indices else D(0) for k in range(3));expected=tuple(tuple(float(means[k]+D(settings[k])) if pid in chosen and mask[k] else old for k,old in enumerate(row)) for pid,row in zip(s.ids,OLD));before=tuple(float(sum(D(OLD[i][k]) for i in indices)) for k in range(3));after=tuple(float(sum(D(expected[i][k]) for i in indices)) for k in range(3));power=float(sum((D(expected[i][k])-D(OLD[i][k]))*D(s.velocities[i][k]) for i in indices for k in range(3)))
            self.assertEqual(r.forces,expected);self.assertEqual(r.original_force,before);self.assertEqual(r.resulting_force,after);self.assertEqual(r.mean_force,tuple(map(float,means)));self.assertEqual(r.mechanical_power_change,power)

    def test_arithmetic_mean_is_not_mass_weighted_and_closed_mass_center_motion(self):
        s=State((0,1),(1.,3.),((0.,0.,0.),(2.,0.,0.)),((0.,)*3,)*2);p=AverageForce((0.,None,None));r=p.apply(s,((1.,0.,0.),(3.,0.,0.)));self.assertEqual(r.forces,((2.,0.,0.),)*2);self.assertEqual(r.mean_force,(2.,0.,0.));self.assertEqual(r.force_change,(0.,)*3);final=list(velocity_verlet(s,(UniformField(acceleration=(1.,0.,0.)),p),.01,100))[-1][0];self.assertAlmostEqual(final.positions[0][0],1.,delta=2e-14);self.assertAlmostEqual(final.positions[1][0],2.+1/3,delta=2e-14);self.assertAlmostEqual((final.positions[0][0]+3*final.positions[1][0])/4,2.,delta=2e-14);self.assertNotEqual(final.velocities[0],final.velocities[1])

    def test_equal_offsets_step_cell_geometry_parameters_and_no_particle_inputs(self):
        s=replace(fixture(),step=4);p=AverageForce(('drive*(1+.01*s)',None,'drive*volume/lx/ly/lz'),parameters=(('drive',.01),));r=p.apply(s,OLD);self.assertEqual(r.offsets,(.010400000000000001,None,.01));self.assertEqual(r.forces[0],r.forces[1][:1]+(r.forces[0][1],r.forces[1][2]))
        for expr in ('x','vx','mass','radius','rc'):
            with self.assertRaises(ValueError):AverageForce((expr,None,None))
        with self.assertRaises(ValueError):p.apply(replace(s,cell=None),OLD)
        p=AverageForce(('drive*lx',None,None),parameters=(('drive',.01),));larger=replace(s,cell=Cell((16.,9.,10.)));self.assertEqual(p.apply(larger,OLD).offsets[0],.16)

    def test_regions_moving_membership_and_empty_group_skips_singular_equal_offset(self):
        s=fixture();region=MovingRegion(BlockRegion((-1.,3.05,-1.,4.,-1.,4.)),displacement=('.02*s',0.,0.));p=AverageForce((0.,None,.1),region=region);before=p.apply(s,OLD);after=p.apply(replace(s,step=3),OLD);self.assertNotIn(1,before.ids);self.assertIn(1,after.ids);wound=replace(s,positions=tuple((x+8.,y,z) for x,y,z in s.positions));self.assertEqual(p.apply(wound,OLD).ids,before.ids);empty=AverageForce(('1/s',None,None),particles=()).apply(s,OLD);self.assertEqual(empty.forces,OLD);self.assertEqual(empty.offsets,(None,)*3);self.assertEqual(empty.original_force,(0.,)*3)

    def test_order_preserves_energy_virial_torque_and_later_force(self):
        s=shaped(fixture(),'sphere');base=(LennardJones(epsilon=.03),UniformField(force=(.1,.2,.3),virial_mode='position'),IntrinsicTorque((.1,.2,.3)));p=AverageForce((0.,None,-.1));old=evaluate(s,base,virial=True);r=evaluate(s,(*base,p),virial=True);self.assertEqual(r.forces,p.apply(s,old.forces).forces)
        for name in ('energy','virial','virial_lower','torques'):self.assertEqual(getattr(r,name),getattr(old,name))
        drive=UniformField(force=(.1,.2,.3));later=evaluate(s,(*base,p,drive));self.assertEqual(later.forces,tuple(tuple(a+b for a,b in zip(row,drive.force)) for row in r.forces));self.assertEqual(p.evaluate_with_virial(s).virial,(0.,)*6)

    def test_exact_mean_cancellation_overflow_and_permutation(self):
        s=State((0,1,2),(1.,)*3,((0.,)*3,)*3,((0.,)*3,)*3);p=AverageForce((0.,None,None));old=((1e308,0.,0.),(1e308,0.,0.),(-1e308,0.,0.));r=p.apply(s,old);self.assertEqual(r.mean_force[0],float(Decimal(1e308)/3));self.assertTrue(all(row[0]==r.mean_force[0] for row in r.forces))
        old=((1.,0.,0.),(0.,)*3,(0.,)*3);p=AverageForce((-1/3,None,None));r=p.apply(s,old)
        with localcontext() as context:context.prec=100;expected=float(Decimal(1)/3-Decimal(1/3))
        self.assertEqual(r.forces,((expected,0.,0.),)*3);self.assertGreater(expected,0.)
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2);p=AverageForce((-1e308,None,None));self.assertEqual(evaluate(s,(ForceOverride((1e308,0.,0.)),p)).forces,((0.,)*3,)*2)
        with self.assertRaises(ValueError):p.apply(s,((1e308,0.,0.),)*2)
        s=fixture();p=AverageForce((0.,None,.1),particles=(0,2));r=p.apply(s,OLD);order=(2,0,3,1);other=p.apply(permuted(s,order),tuple(OLD[i] for i in order));self.assertEqual(other.forces,tuple(r.forces[i] for i in order));self.assertEqual(other.mechanical_power_change,r.mechanical_power_change)

    def test_spec_json_both_forms_regions_and_minimization_guard(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=fixture();p=AverageForce((None,0.,'drive*lx'),region=BlockRegion((-1.,4.,-1.,4.,-1.,4.)),parameters=(('drive',.01),));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                spec=potential_spec(p);params=dict(spec);params.pop('style');entries=dict(average_force=params) if dictionary else [spec];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p);data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)
        with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())

    def test_validation_bounds_and_bounded_iterators(self):
        s=fixture()
        for options in (dict(force=(None,None)),dict(force=(True,None,0.)),dict(force=(float('nan'),None,0.)),dict(force=('unknown',None,None)),dict(max_atoms=0),dict(max_operations=0),dict(particles=(0,0)),dict(region='bad'),dict(parameters=(('drive',True),))):
            args=dict(force=(0.,None,None));args.update(options)
            with self.assertRaises(ValueError):AverageForce(**args)
        for values in (OLD[:3],OLD+OLD,((1.,2.),)*4,((True,0.,0.),)*4,((float('inf'),0.,0.),)*4):
            with self.assertRaises(ValueError):AverageForce((None,0.,None)).apply(s,values)
        for p in (AverageForce((0.,None,None),max_atoms=3),AverageForce((0.,None,None),particles=(99,)),AverageForce((0.,None,None),max_operations=11)):
            with self.assertRaises(ValueError):p.apply(s,OLD)
        seen=[]
        def parameters():
            for i in range(1000):seen.append(i);yield ('v'+str(i),1.)
        with self.assertRaises(ValueError):AverageForce((0.,)*3,parameters=parameters())
        self.assertEqual(len(seen),257)


@skipUnless(np is not None,'requires arrays extra')
class AverageForceContinuation(TestCase):
    def test_direct_primary_pair_and_bond_order_matches_native_sequence(self):
        from matterweave.array_md import periodic_md
        s=fixture();lj=LennardJones(epsilon=.03);bond=HarmonicBonds(((0,1),),stiffness=.2,length=1.);p=AverageForce((0.,None,'drive*(1+.01*s)'),parameters=(('drive',.01),));common=dict(masses=s.masses,dt=.0001,steps=8,pressure=True);direct=list(periodic_md(s.positions,s.velocities,s.cell,model=lj,bonds=bond,potentials=(p,),**common));native=list(periodic_md(s.positions,s.velocities,s.cell,potentials=(lj,bond,p),**common))
        for a,b in zip(direct,native):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_all_shapes_ensembles_and_cached_force_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for shape,controls in product(('point','sphere','body','mixed'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,95)))):
                s=fixture() if shape=='point' else shaped(fixture(),shape);terms=(NMPair(epsilon=.03),UniformField(force=(.001,-.002,0.)),AverageForce((0.,None,'drive*(1+.01*s)+.001*lx'),parameters=(('drive',.01),)),UniformField(force=(.002,.001,-.001)));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials,terms)
                for a,b in zip(after,frames[3:]):
                    for name in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_deleted_source_staged_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();terms=(LennardJones(epsilon=.03),AverageForce((0.,None,'drive*(1+.01*s)'),parameters=(('drive',.01),)))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.0001,stages=[dict(name='average',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.potentials,terms)
