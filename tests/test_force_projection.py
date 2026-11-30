"""Exact line/plane projection, force geometry, work and cached continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,ForceProjection,project_forces,UniformField,
    IntrinsicTorque,ForceOverride,LennardJones,HarmonicBonds,evaluate,velocity_verlet)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_intrinsic_torque import fixture,shaped
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


OLD=((.1,-.2,.3),(-.4,.5,-.6),(.7,-.8,.9),(-1.,1.1,-1.2))


def literal(s,forces,direction,mode,ids=None):
    with localcontext() as context:
        context.prec=100;D=Decimal;d=tuple(map(D,direction));squared=sum(v*v for v in d);chosen=set(s.ids if ids is None else ids);rows=[];power=D(0)
        for pid,row,v in zip(s.ids,forces,s.velocities):
            ratio=sum(D(f)*component for f,component in zip(row,d))/squared;new=tuple(float(component*ratio if mode=='line' else D(f)-component*ratio) for f,component in zip(row,d)) if pid in chosen else row;rows.append(new)
            if pid in chosen:power+=sum((D(a)-D(b))*D(w) for a,b,w in zip(new,row,v))
        return tuple(rows),float(power)


class ForceProjectionPhysics(TestCase):
    def test_100_digit_line_plane_groups_directions_and_power(self):
        s=fixture()
        for direction,mode,ids in product(((1.,0.,0.),(1.,2.,-3.),(-.2,.3,.4)),('line','plane'),(None,(0,2),())):
            r=ForceProjection(direction,mode,particles=ids).apply(s,OLD);expected,power=literal(s,OLD,direction,mode,ids);self.assertEqual(r.forces,expected);self.assertEqual(r.mechanical_power_change,power);self.assertEqual(project_forces(s,OLD,direction,mode=mode,particles=ids),r)

    def test_complement_orthogonality_idempotence_and_no_force_norm_growth(self):
        s=fixture();direction=(1.,2.,-3.);line=ForceProjection(direction,'line').apply(s,OLD);plane=ForceProjection(direction,'plane').apply(s,OLD)
        with localcontext() as context:
            context.prec=100;D=Decimal
            for old,l,p in zip(OLD,line.forces,plane.forces):
                for a,b,c in zip(old,l,p):self.assertAlmostEqual(a,b+c,delta=3*ulp(max(1.,abs(a))))
                self.assertAlmostEqual(float(sum(D(v)*D(d) for v,d in zip(p,direction))),0.,delta=8e-16);self.assertAlmostEqual(float(sum(D(a)*D(b) for a,b in zip(l,p))),0.,delta=8e-16)
                for new in (l,p):self.assertLessEqual(sum(D(v)**2 for v in new),sum(D(v)**2 for v in old)+D('2e-15'))
        first=ForceProjection((1.,1.,0.),'line').apply(s,OLD);second=ForceProjection((1.,1.,0.),'line').apply(s,first.forces);self.assertEqual(first.forces,second.forces)

    def test_direction_sign_and_power_of_two_scaling_and_rotation(self):
        s=fixture();d=(1.,2.,-3.)
        for mode in ('line','plane'):
            original=ForceProjection(d,mode).apply(s,OLD)
            for factor in (-1.,2.**900,2.**-900):self.assertEqual(ForceProjection(tuple(v*factor for v in d),mode).apply(s,OLD).forces,original.forces)
            rotate=lambda v:(-v[1],v[0],v[2]);r=ForceProjection(rotate(d),mode).apply(replace(s,velocities=tuple(map(rotate,s.velocities))),tuple(map(rotate,OLD)));self.assertEqual(r.forces,tuple(map(rotate,original.forces)));self.assertEqual(r.mechanical_power_change,original.mechanical_power_change)

    def test_wide_direction_range_dot_overflow_and_near_parallel_residual(self):
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,));r=ForceProjection((1e308,1e-308,0.)).apply(s,((0.,1e308,0.),));self.assertGreater(r.forces[0][0],0.);self.assertAlmostEqual(r.forces[0][0]/1e-308,1.,delta=1e-15)
        p=ForceProjection((1.,1.,1.),'plane');self.assertEqual(p.apply(s,((1.7e308,)*3,)).forces,((0.,)*3,));r=ForceProjection((1.,1.,0.),'plane').apply(s,((1.,1.+2**-52,0.),));self.assertEqual(r.forces,((-2**-53,2**-53,0.),))
        with self.assertRaises(ValueError):ForceProjection((1.,1.,.5)).apply(s,((1.7e308,)*3,))
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2);self.assertEqual(evaluate(s,(ForceOverride((1e308,0.,0.)),ForceProjection((1.,0.,0.)))).forces,((1e308,0.,0.),)*2)
        with self.assertRaises(ValueError):ForceProjection((1.,0.,0.)).apply(s,((1e308,0.,0.),)*2)

    def test_order_preserves_energy_virial_torque_and_later_force(self):
        s=shaped(fixture(),'sphere');base=(LennardJones(epsilon=.03),UniformField(force=(.1,.2,.3),virial_mode='position'),IntrinsicTorque((.1,.2,.3)));p=ForceProjection((1.,2.,-3.));old=evaluate(s,base,virial=True);r=evaluate(s,(*base,p),virial=True);self.assertEqual(r.forces,p.apply(s,old.forces).forces)
        for name in ('energy','virial','virial_lower','torques'):self.assertEqual(getattr(r,name),getattr(old,name))
        later=UniformField(force=(.1,.2,.3));self.assertEqual(evaluate(s,(*base,p,later)).forces,tuple(tuple(a+b for a,b in zip(row,later.force)) for row in r.forces));self.assertEqual(p.evaluate_with_virial(s).virial,(0.,)*6)

    def test_closed_acceleration_and_initial_forbidden_velocity_is_not_removed(self):
        s=State((0,),(2.,),((1.,1.,1.),),((0.,1.,.5),));base=UniformField(force=(2.,3.,4.))
        for mode,target_x,target_v in (('line',(1.5,2.,1.5),(1.,1.,.5)),('plane',(1.,2.75,2.5),(0.,2.5,2.5))):
            final=list(velocity_verlet(s,(base,ForceProjection((1.,0.,0.),mode)),.01,100))[-1][0]
            for a,b in zip(final.positions[0],target_x):self.assertAlmostEqual(a,b,delta=3e-14)
            for a,b in zip(final.velocities[0],target_v):self.assertAlmostEqual(a,b,delta=3e-14)
        p=ForceProjection((1.,2.,-3.),particles=(0,2));s=fixture();r=p.apply(s,OLD);order=(2,0,3,1);self.assertEqual(p.apply(permuted(s,order),tuple(OLD[i] for i in order)).forces,tuple(r.forces[i] for i in order))

    def test_json_both_forms_and_minimization_support(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=fixture();p=ForceProjection((1.,2.,-3.),'plane',particles=(0,2));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                spec=potential_spec(p);params=dict(spec);params.pop('style');entries=dict(force_projection=params) if dictionary else [spec];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p);data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                self.assertIsNotNone(read_run(path).minimize)
        self.assertTrue(minimize(s,(p,),MinimizationSettings()).converged)

    def test_validation_bounds_empty_groups_and_bounded_input(self):
        s=fixture()
        for options in (dict(direction=(0.,)*3),dict(direction=(1.,2.)),dict(direction=(True,0.,0.)),dict(direction=(float('nan'),0.,0.)),dict(mode='invalid'),dict(max_atoms=0),dict(max_operations=0),dict(particles=(0,0))):
            args=dict(direction=(1.,0.,0.));args.update(options)
            with self.assertRaises(ValueError):ForceProjection(**args)
        for p in (ForceProjection((1.,0.,0.),max_atoms=3),ForceProjection((1.,0.,0.),particles=(99,)),ForceProjection((1.,0.,0.),max_operations=71)):
            with self.assertRaises(ValueError):p.apply(s,OLD)
        self.assertEqual(ForceProjection((1.,0.,0.),particles=()).apply(s,OLD).forces,OLD);seen=[]
        def values():
            for i in range(100):seen.append(i);yield 1.
        with self.assertRaises(ValueError):ForceProjection(values())
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class ForceProjectionContinuation(TestCase):
    def test_direct_primary_pair_and_bond_order_matches_native_sequence(self):
        from matterweave.array_md import periodic_md
        s=fixture();lj=LennardJones(epsilon=.03);bond=HarmonicBonds(((0,1),),stiffness=.2,length=1.);p=ForceProjection((1.,2.,-3.),'plane');common=dict(masses=s.masses,dt=.0001,steps=8,pressure=True);direct=list(periodic_md(s.positions,s.velocities,s.cell,model=lj,bonds=bond,potentials=(p,),**common));native=list(periodic_md(s.positions,s.velocities,s.cell,potentials=(lj,bond,p),**common))
        for a,b in zip(direct,native):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_both_modes_all_shapes_ensembles_and_cached_forces_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for mode,shape,controls in product(('line','plane'),('point','sphere','body','mixed'),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,96)))):
                s=fixture() if shape=='point' else shaped(fixture(),shape);terms=(NMPair(epsilon=.03),UniformField(force=(.001,-.002,0.)),ForceProjection((1.,2.,-3.),mode,particles=(1,2,3)),UniformField(force=(.002,.001,-.001)));geometry=dict(radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=terms,dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials,terms)
                for a,b in zip(after,frames[3:]):
                    for name in ('positions','velocities','forces','angular_velocities','torques','quaternions','angular_momenta'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_deleted_source_staged_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();terms=(LennardJones(epsilon=.03),ForceProjection((1.,2.,-3.),'plane'))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.0001,stages=[dict(name='project',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.potentials,terms)
