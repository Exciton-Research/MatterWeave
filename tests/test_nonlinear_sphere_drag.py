"""Moving-fluid sphere drag, independent Reynolds law and finite-range products."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,pi,ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,NonlinearSphereDrag,evaluate,velocity_verlet
from matterweave.native import potential_spec,potential_from_spec
from tests.test_sphere_rotational_drag import system
from tests.test_cosine_flow import PI

try:
    import numpy as np
except ImportError:
    np=None


def literal(s,p):
    with localcontext() as context:
        context.prec=100;D=Decimal;selected=set(s.ids if p.particles is None else p.particles);forces=[];reynolds=[];power=D(0)
        for i,pid in enumerate(s.ids):
            u=tuple(D(v)-D(f) for v,f in zip(s.velocities[i],p.fluid_velocity));speed=sum(v*v for v in u).sqrt();re=2*D(p.fluid_density)*D(s.radii[i])*speed/D(p.viscosity)
            if pid not in selected or not speed:forces.append((0.,)*3);reynolds.append(0.);continue
            coefficient=6*D(PI)*D(p.viscosity)*D(s.radii[i])*(1+D(.15)*re**D(.687));forces.append(tuple(float(-coefficient*v) for v in u));power+=coefficient*sum(v*v for v in u)
            try:reynolds.append(float(re))
            except OverflowError:reynolds.append(float('inf'))
        try:power=float(power)
        except OverflowError:power=float('inf')
        return tuple(forces),tuple(reynolds),power


class NonlinearSphereDragPhysics(TestCase):
    def test_100_digit_force_reynolds_power_groups_and_fluid_velocity(self):
        s=system()
        for density,viscosity,fluid,ids in product((.1,10.),(.01,1.),((0.,)*3,(.2,-.1,.3)),(None,(0,2),())):
            p=NonlinearSphereDrag(density,viscosity,fluid_velocity=fluid,particles=ids);r=evaluate(s,(p,),virial=True);forces,reynolds,power=literal(s,p)
            for row,expected in zip(r.forces,forces):
                for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=12*ulp(max(1.,abs(b))))
            for a,b in zip(p.reynolds_numbers(s),reynolds):self.assertAlmostEqual(a,b,delta=8*ulp(max(1.,abs(b))))
            self.assertAlmostEqual(p.dissipation_rate(s),power,delta=16*ulp(max(1.,abs(power))));self.assertEqual(r.energy,0.);self.assertEqual(r.virial,(0.,)*6);self.assertEqual(r.torques,((0.,)*3,)*4)

    def test_closed_stokes_limit_no_slip_and_positive_relative_work(self):
        s=State((0,),(2.,),((1.,1.,1.),),((1.,0.,0.),),radii=(.5,),angular_velocities=((0.,)*3,));p=NonlinearSphereDrag(1e-30,1.);r=evaluate(s,(p,));self.assertAlmostEqual(r.forces[0][0],-3*pi,delta=4*ulp(3*pi));self.assertAlmostEqual(p.dissipation_rate(s),3*pi,delta=4*ulp(3*pi))
        p=NonlinearSphereDrag(1.,.1,fluid_velocity=(1.,0.,0.));self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,));self.assertEqual(p.dissipation_rate(s),0.);self.assertEqual(p.reynolds_numbers(s),(0.,));at_rest=replace(s,velocities=((0.,)*3,));self.assertGreater(evaluate(at_rest,(p,)).forces[0][0],0.);self.assertGreater(p.dissipation_rate(at_rest),0.)

    def test_common_velocity_boost_and_full_force_moment(self):
        s=system();boost=(2.,-3.,4.);p=NonlinearSphereDrag(1.,.1,fluid_velocity=(.2,.1,-.1),virial_mode='position');r=evaluate(s,(p,),virial=True);other=evaluate(replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,boost)) for row in s.velocities)),(replace(p,fluid_velocity=tuple(v+b for v,b in zip(p.fluid_velocity,boost))),),virial=True)
        for a,b in zip((v for row in other.forces for v in row),(v for row in r.forces for v in row)):self.assertAlmostEqual(a,b,delta=3e-15)
        slots=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))
        for value,(a,b) in zip((*r.virial,*r.virial_lower),slots):self.assertAlmostEqual(value,sum(row[a]*force[b] for row,force in zip(s.positions,r.forces)),delta=16*ulp(max(1.,abs(value))))

    def test_closed_nonlinear_velocity_solution_and_first_order_limit(self):
        s=State((0,),(2.,),((1.,1.,1.),),((.7,0.,0.),),radii=(.5,),angular_velocities=((.1,.2,.3),));p=NonlinearSphereDrag(1.,.1,fluid_velocity=(.2,0.,0.));b=.687;k=6*pi*.1*.5/2;a=.15*(2*1*.5/.1)**b;exact=.2+((.5**(-b)+a)*exp(b*k*.1)-a)**(-1/b);errors=[]
        for dt,steps in ((.001,100),(.0005,200),(.00025,400)):
            final=list(velocity_verlet(s,(p,),dt,steps))[-1][0];errors.append(abs(final.velocities[0][0]-exact));self.assertEqual(final.angular_velocities,s.angular_velocities)
        for first,second in zip(errors,errors[1:]):self.assertGreater(first/second,1.9);self.assertLess(first/second,2.1)

    def test_scaled_speed_reynolds_power_and_overflowing_relative_velocity(self):
        s=State((0,),(1.,),((1.,1.,1.),),((1e-200,0.,0.),),radii=(.5,),angular_velocities=((0.,)*3,));p=NonlinearSphereDrag(1e-100,1e100);forces,reynolds,power=literal(s,p);r=evaluate(s,(p,));self.assertAlmostEqual(r.forces[0][0]/forces[0][0],1.,delta=8e-16);self.assertAlmostEqual(p.dissipation_rate(s)/power,1.,delta=8e-16)
        s=replace(s,velocities=((1e90,0.,0.),));p=NonlinearSphereDrag(1e200,1e-300);forces,reynolds,power=literal(s,p);self.assertAlmostEqual(evaluate(s,(p,)).forces[0][0]/forces[0][0],1.,delta=2e-15);self.assertAlmostEqual(p.dissipation_rate(s)/power,1.,delta=2e-15)
        with self.assertRaises(ValueError):p.reynolds_numbers(s)
        s=replace(s,velocities=((1e308,0.,0.),));p=NonlinearSphereDrag(1e-300,1e-300,fluid_velocity=(-1e308,0.,0.));forces,reynolds,power=literal(s,p);self.assertAlmostEqual(evaluate(s,(p,)).forces[0][0]/forces[0][0],1.,delta=2e-15)
        with self.assertRaises(ValueError):p.dissipation_rate(s)

    def test_parameter_shape_selection_and_bounded_iterators(self):
        for params in (dict(fluid_density=0.),dict(viscosity=0.),dict(fluid_density=True),dict(fluid_velocity=(0.,0.)),dict(fluid_velocity=(True,0.,0.)),dict(virial_mode='bad'),dict(particles=(0,0)),dict(max_atoms=0)):
            args=dict(fluid_density=1.,viscosity=.1);args.update(params)
            with self.assertRaises(ValueError):NonlinearSphereDrag(**args)
        with self.assertRaises(ValueError):evaluate(replace(system(),radii=None,angular_velocities=None),(NonlinearSphereDrag(1.,.1),))
        for p in (NonlinearSphereDrag(1.,.1,particles=(99,)),NonlinearSphereDrag(1.,.1,max_atoms=3)):
            with self.assertRaises(ValueError):evaluate(system(),(p,))
        seen=[]
        def ids():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):NonlinearSphereDrag(1.,.1,particles=ids(),max_atoms=3)
        self.assertEqual(len(seen),4)

    def test_json_both_forms_and_minimum_rejection(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=system();p=NonlinearSphereDrag(1.,.1,fluid_velocity=(.2,.1,0.),particles=(0,2),virial_mode='position');self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=potential_spec(p);params.pop('style');entries=dict(nonlinear_sphere_drag=params) if dictionary else [dict(params,style='nonlinear_sphere_drag')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=entries,dt=.001,steps=2)));self.assertEqual(read_run(path).potentials[0],p)
        with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())


@skipUnless(np is not None,'requires arrays extra')
class NonlinearSphereDragContinuation(TestCase):
    def test_fluid_frames_and_ensembles_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for fluid,controls in product(((0.,)*3,(.2,-.1,.1),(-.1,.2,0.)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,90)))):
                model=NonlinearSphereDrag(1.,.01,fluid_velocity=fluid,particles=(0,1,2),virial_mode='position');frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):
                    for name in ('positions','velocities','forces','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_staged_deleted_source_retains_moving_fluid_and_force_cache(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();model=NonlinearSphereDrag(1.,.01,fluid_velocity=(.2,-.1,.1))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0001,stages=[dict(name='flow',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.potentials[0],model)
