"""Sphere spin drag, dimensional work and independent damped spin evolution."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,SphereRotationalDrag,evaluate,velocity_verlet
from matterweave.native import potential_spec,potential_from_spec
from tests.test_intrinsic_torque import fixture,shaped

try:
    import numpy as np
except ImportError:
    np=None


def system():return replace(shaped(fixture(),'sphere'),types=(1,2,1,2))


class SphereRotationalDragPhysics(TestCase):
    def test_100_digit_torques_power_signed_coefficients_types_and_groups(self):
        s=system()
        for gamma,ids in product((-.1,0.,.1),(None,(0,2),())):
            p=SphereRotationalDrag(gamma,particles=ids,type_scales=((1,.5),(2,-2.)));r=evaluate(s,(p,),virial=True);selected=set(s.ids if ids is None else ids);power=Decimal(0)
            with localcontext() as context:
                context.prec=100;D=Decimal
                for i,row in enumerate(r.torques):
                    scale=D('.5') if s.types[i]==1 else D(-2);expected=tuple(float(-D(gamma)*scale*D(w)) for w in s.angular_velocities[i]) if s.ids[i] in selected else (0.,)*3
                    for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=4*ulp(b))
                    if s.ids[i] in selected:power+=sum(D(gamma)*scale*D(w)**2 for w in s.angular_velocities[i])
            self.assertAlmostEqual(p.dissipation_rate(s),float(power),delta=4*ulp(float(power)));self.assertEqual(r.energy,0.);self.assertEqual(r.forces,((0.,)*3,)*4);self.assertEqual(r.virial,(0.,)*6)

    def test_particle_scale_radius_mass_position_step_parameters_and_unselected_spin(self):
        s=replace(system(),step=3);p=SphereRotationalDrag(.1,scale='factor*radius^2*(1+.01*s)+.001*x/mass',parameters=(('factor',2.),),particles=(0,2));r=evaluate(s,(p,))
        for i,row in enumerate(r.torques):
            scale=2*s.radii[i]**2*1.03+.001*s.positions[i][0]/s.masses[i];expected=tuple(-.1*scale*w for w in s.angular_velocities[i]) if i in (0,2) else (0.,)*3
            for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=4*ulp(b))
        with self.assertRaises(ValueError):SphereRotationalDrag(.1,scale='radius',type_scales=((1,2.),))

    def test_closed_discrete_velocity_verlet_spin_recurrence(self):
        s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),radii=(.5,),angular_velocities=((.1,.2,1.),));p=SphereRotationalDrag(.1);frames=list(velocity_verlet(s,(p,),.01,100))
        with localcontext() as context:
            context.prec=100;D=Decimal;c=D(.1)*D(.01)/(D('.4')*D(2)*D('.5')**2)
            for n,(current,result) in enumerate(frames):
                factor=(1-c/2)**2*(1-c)**(n-1) if n else D(1)
                for a,w in zip(current.angular_velocities[0],s.angular_velocities[0]):self.assertAlmostEqual(a,float(D(w)*factor),delta=30*ulp(1.))
                self.assertEqual(current.positions,s.positions);self.assertEqual(current.velocities,s.velocities)
        self.assertLess(frames[-1][0].rotational_kinetic_energy,s.rotational_kinetic_energy)

    def test_continuous_exponential_first_order_source_integration_limit(self):
        s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),radii=(.5,),angular_velocities=((0.,0.,1.),));p=SphereRotationalDrag(.1);errors=[]
        for dt,steps in ((.01,100),(.005,200),(.0025,400)):
            final=list(velocity_verlet(s,(p,),dt,steps))[-1][0];errors.append(abs(final.angular_velocities[0][2]-exp(-.5)))
        for first,second in zip(errors,errors[1:]):self.assertGreater(first/second,1.9);self.assertLess(first/second,2.1)

    def test_zero_gamma_empty_selection_shape_guards_and_inactive_scale_domain(self):
        s=system();s=replace(s,positions=((0.,1.,1.),*s.positions[1:]));p=SphereRotationalDrag(0.,scale='1/x');self.assertEqual(evaluate(s,(p,)).torques,((0.,)*3,)*4);self.assertEqual(p.dissipation_rate(s),0.);self.assertEqual(SphereRotationalDrag(.1,particles=()).total_torque(s),(0.,)*3)
        for current in (fixture(),shaped(fixture(),'body')):
            with self.assertRaises(ValueError):evaluate(current,(SphereRotationalDrag(.1),))
        with self.assertRaises(ValueError):evaluate(s,(SphereRotationalDrag(.1,particles=(99,)),))

    def test_dimensional_drag_overflow_underflow_and_validation_bounds(self):
        s=State((0,),(1.,),((1.,1.,1.),),((0.,)*3,),radii=(.5,),angular_velocities=((1e-300,0.,0.),));p=SphereRotationalDrag(1e308,type_scales=((1,2.),));r=evaluate(s,(p,));self.assertAlmostEqual(r.torques[0][0]/(-2e8),1.,delta=4e-16);self.assertAlmostEqual(p.dissipation_rate(s)/2e-292,1.,delta=4e-16)
        s=replace(s,masses=(1e-300,),angular_velocities=((1e150,0.,0.),));p=SphereRotationalDrag(1e-300,type_scales=((1,1e-100),));self.assertAlmostEqual(evaluate(s,(p,)).torques[0][0]/(-1e-250),1.,delta=4e-16);self.assertAlmostEqual(p.dissipation_rate(s)/1e-100,1.,delta=4e-16)
        for params in (dict(gamma=True),dict(gamma=float('inf')),dict(scale=True),dict(scale='unknown'),dict(type_scales=((1,1.),(1,2.))),dict(type_scales=((0,1.),)),dict(type_scales=((1,float('inf')),)),dict(max_operations=0),dict(max_atoms=0)):
            args=dict(gamma=.1);args.update(params)
            with self.assertRaises(ValueError):SphereRotationalDrag(**args)
        with self.assertRaises(ValueError):evaluate(system(),(SphereRotationalDrag(.1,scale='x+y+z',max_operations=1),))
        seen=[]
        def rows():
            for i in range(100):seen.append(i);yield (i+1,1.)
        with self.assertRaises(ValueError):SphereRotationalDrag(.1,type_scales=rows(),max_atoms=3)
        self.assertEqual(len(seen),4)

    def test_json_both_forms_spec_roundtrip_and_minimization_rejection(self):
        from matterweave.runfile import read_run
        from matterweave.minimization import minimize,MinimizationSettings
        s=system()
        for options,dictionary in product((dict(type_scales=((1,.5),(2,2.))),dict(scale='factor*radius^2',parameters=(('factor',2.),))),(False,True)):
            p=SphereRotationalDrag(.1,**options);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            with TemporaryDirectory() as tmp:
                params=potential_spec(p);params.pop('style');entries=dict(sphere_rotational_drag=params) if dictionary else [dict(params,style='sphere_rotational_drag')];data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=entries,dt=.001,steps=2);path=Path(tmp)/'run.json';path.write_text(json.dumps(data));self.assertEqual(read_run(path).potentials[0],p);data['minimize']=dict(ftol=1e-8);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)
            with self.assertRaises(ValueError):minimize(s,(p,),MinimizationSettings())


@skipUnless(np is not None,'requires arrays extra')
class SphereRotationalDragContinuation(TestCase):
    def test_all_scaling_modes_and_ensembles_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for options,controls in product(({},dict(type_scales=((1,.5),(2,2.))),dict(scale='factor*radius^2*(1+.01*s)',parameters=(('factor',2.),))),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,88)))):
                model=SphereRotationalDrag(.01,**options);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,potentials=(NMPair(epsilon=.03),model),dt=.0001,steps=8,pressure=True,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(after[0].settings.potentials[1],model)
                for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities);np.testing.assert_array_equal(a.torques,b.torques);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)
                if not controls:
                    serial=list(velocity_verlet(s,(NMPair(epsilon=.03),model),.0001,8))
                    for frame,(state,result) in zip(frames,serial):np.testing.assert_allclose(frame.angular_velocities,state.angular_velocities,rtol=0.,atol=3e-17)

    def test_staged_deleted_source_retains_drag_and_cached_torque(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();model=SphereRotationalDrag(.01,scale='factor*radius^2',parameters=(('factor',2.),))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0001,stages=[dict(name='decay',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'saved.npz';save_checkpoint(checkpoint,frames[2]);after=list(restart(checkpoint,steps=None,pressure=True))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities);np.testing.assert_array_equal(a.torques,b.torques);self.assertEqual(a.settings.potentials[0],model)
