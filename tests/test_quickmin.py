#!/usr/bin/env python3
"""QuickMin recurrence, mass preconditioning, geometry and retained MD phase."""

from dataclasses import replace
from decimal import Decimal,localcontext
import json
from math import dist,acos,isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Evaluation,ParticleSprings,LennardJones,ForceOverride,
    AverageForce,ForceProjection,DipoleField,UniformField,Rattle,MinimizationSettings,minimize)
from matterweave.native import potential_spec
from tests.test_projected_minimization import system,target
from tests.test_orientation_minimization import system as body_system

try:
    import numpy as np
except ImportError:
    np=None


class Well:
    def evaluate(self,state):
        x=state.positions[0][0]
        return Evaluation(.35*x*x,((-.7*x,0.,0.),))


def oracle(count,dt=.13,cap=.04):
    with localcontext() as context:
        context.prec=100;x=Decimal(1);v=Decimal(0);mass=Decimal(2);dt=Decimal(dt);cap=Decimal(cap)
        for _ in range(count):
            force=-Decimal(.7)*x
            if v*force<0:v=Decimal(0)
            move=min(dt,cap/abs(v)) if v else dt;x,v=x+move*v,v+move*force/mass
        return float(x)


class DampedRelaxation(TestCase):
    def test_literal_explicit_euler_quench_recurrence_and_initial_zero_move(self):
        s=State((0,),(2.,),((1.,2.,3.),),((.1,.2,.3),),step=8)
        for count in (1,2,3,7,16,32,64):
            r=minimize(s,[Well()],MinimizationSettings(method='quickmin',dt=.13,dmax=.04,ftol=0.,maxiter=count,maxeval=count+1));self.assertAlmostEqual(r.state.positions[0][0],oracle(count),places=14);self.assertEqual(r.iterations,count);self.assertEqual(r.evaluations,count+1);self.assertEqual(r.state.velocities,s.velocities);self.assertEqual(r.state.step,8)
        self.assertEqual(minimize(s,[Well()],MinimizationSettings(method='quickmin',maxiter=1)).state,s)

    def test_closed_nonlinear_lj_minimum_and_snapshot_preservation(self):
        s=State((0,1),(1.,3.),((2.,2.,2.),(2.92,2.,2.)),((.1,.2,.3),)*2,step=8);r=minimize(s,[LennardJones()],MinimizationSettings(method='quickmin',dt=.005,ftol=1e-9,maxiter=10000,maxeval=20000));self.assertTrue(r.converged);self.assertLessEqual(r.force_norm,1e-9);self.assertAlmostEqual(dist(*r.state.positions),2**(1/6),delta=1e-10);self.assertEqual(replace(r.state,positions=s.positions),s)

    def test_projected_targets_and_all_finite_shapes(self):
        for shape in ('point','sphere','body','mixed'):
            reference,start,spring=system(shape)
            for p in (ForceOverride((0.,None,0.),particles=(1,3)),AverageForce((0.,None,0.),particles=(0,2)),ForceProjection((1.,2.,-3.),'line'),ForceProjection((1.,2.,-3.),'plane')):
                r=minimize(start,[spring,p],MinimizationSettings(method='quickmin',dt=.05,ftol=1e-8,maxiter=10000,maxeval=20000));self.assertTrue(r.converged);self.assertLessEqual(r.force_norm,1e-8)
                for row,wanted in zip(r.state.positions,target(reference,start,p)):
                    for a,b in zip(row,wanted):self.assertAlmostEqual(a,b,delta=2e-8)
                self.assertEqual(r.state.velocities,start.velocities);self.assertEqual(r.state.angular_momenta,start.angular_momenta);self.assertEqual(r.state.angular_velocities,start.angular_velocities)

    def test_orientation_and_constrained_tangent_relaxation(self):
        s=body_system();field=DipoleField((0.,0.,1.),((1,.2,.3,.4),));r=minimize(s,[field],MinimizationSettings(method='quickmin',dt=.03,rotation_scale=.3,ftol=1e-8,maxiter=10000,maxeval=20000));self.assertTrue(r.converged);self.assertLessEqual(r.force_norm,1e-8);self.assertEqual(r.state.angular_momenta,s.angular_momenta)
        s=State((0,1),(1.,3.),((0.,-.5,0.),(0.,.5,0.)),((0.,)*3,)*2);terms=[UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,))];r=minimize(s,terms,MinimizationSettings(method='quickmin',dt=.1,ftol=1e-8,maxiter=10000,maxeval=20000),constraints=Rattle(((0,1,1.),)));self.assertTrue(r.converged);self.assertLessEqual(r.force_norm,1e-8);self.assertAlmostEqual(dist(*r.state.positions),1.,delta=2e-9);self.assertAlmostEqual(r.evaluation.energy,-.01,delta=2e-12)

    def test_budgets_and_invalid_trial_recovery(self):
        s=State((0,),(1.,),((1.,0.,0.),),((.1,.2,.3),))
        for kw,reason in ((dict(maxiter=0),'iteration limit'),(dict(maxeval=1),'evaluation limit')):
            r=minimize(s,[Well()],MinimizationSettings(method='quickmin',**kw));self.assertIs(r.state,s);self.assertEqual(r.reason,reason);self.assertEqual(r.evaluations,1)
        class Domain:
            def __init__(self):self.calls=0
            def evaluate(self,state):
                self.calls+=1;x=state.positions[0][0]
                if x<.99:raise ValueError('outside allowed domain')
                return Evaluation(x,((-1.,0.,0.),))
        for limit in (4,10):
            p=Domain();r=minimize(s,[p],MinimizationSettings(method='quickmin',dt=10.,maxeval=limit,ftol=0.));self.assertEqual(r.evaluations,p.calls);self.assertEqual(r.evaluations,limit);self.assertFalse(r.converged);self.assertGreaterEqual(r.state.positions[0][0],.99)

    def test_dimensional_mass_kick_and_unresolved_energy_offsets(self):
        s=State((0,),(1e300,),((1e-200,0.,0.),),((0.,)*3,));r=minimize(s,[UniformField(force=(1e300,0.,0.))],MinimizationSettings(method='quickmin',dt=1e-100,ftol=0.,maxiter=2));self.assertAlmostEqual(r.state.positions[0][0]/1e-200,2.,places=14)
        class Shifted:
            def evaluate(self,state):
                x=state.positions[0][0]
                return Evaluation(1e100+.5*x*x,((-x,0.,0.),))
        s=State((0,),(1.,),((1.,0.,0.),),((0.,)*3,));r=minimize(s,[Shifted()],MinimizationSettings(method='quickmin',dt=.05,ftol=1e-9,maxiter=10000));self.assertTrue(r.converged);self.assertLessEqual(r.force_norm,1e-9);self.assertEqual(r.evaluation.energy,1e100)

    def test_scaled_angular_cap_with_unrepresentable_raw_speed(self):
        state=State((0,),(1e-308,),((0.,)*3,),((0.,)*3,),semiaxes=((1e100,)*3,),quaternions=((1.,.7e-200,.7e-200,0.),),angular_momenta=((0.,)*3,));field=DipoleField((0.,0.,1e308),((1,0.,0.,1.),));r=minimize(state,[field],MinimizationSettings(method='quickmin',dt=1e-108,ftol=0.,maxiter=2));self.assertEqual(r.iterations,2);self.assertTrue(isfinite(r.evaluation.energy));angle=2*acos(min(1.,abs(sum(a*b for a,b in zip(state.quaternions[0],r.state.quaternions[0])))));self.assertAlmostEqual(angle,.1,places=12);self.assertEqual(r.state.angular_momenta,state.angular_momenta)

    def test_small_forces_build_momentum_before_coordinates_can_move(self):
        s=State((0,),(1.,),((1.,0.,0.),),((.1,.2,.3),));force=1e-13;dt=.01;steps=20;r=minimize(s,[UniformField(force=(force,0.,0.))],MinimizationSettings(method='quickmin',dt=dt,ftol=0.,maxiter=steps));x=1.;v=0.
        for _ in range(steps):x+=dt*v;v+=dt*force
        self.assertEqual(r.iterations,steps);self.assertEqual(r.reason,'iteration limit');self.assertGreater(r.state.positions[0][0],1.);self.assertEqual(r.state.positions[0][0],x);self.assertEqual(r.state.velocities,s.velocities)

    def test_settings_validation_and_molecular_input(self):
        for value in (0.,-1.,float('inf'),True):
            with self.assertRaises(ValueError):MinimizationSettings(method='quickmin',dt=value)
        from matterweave.runfile import read_run
        reference,start,spring=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],minimize=dict(method='quickmin',dt=.03,ftol=1e-8,maxiter=10000),steps=0)));run=read_run(path);self.assertEqual(run.minimize.method,'quickmin');self.assertEqual(run.minimize.dt,.03);self.assertTrue(minimize(run.state,run.potentials,run.minimize).converged)


@skipUnless(np is not None,'requires arrays extra')
class DampedProtocol(TestCase):
    def test_deleted_input_minimization_and_exact_followup(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        reference,start,spring=system();seen=[]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',minimize=dict(method='quickmin',dt=.03,ftol=1e-8,maxiter=10000)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True,on_minimize=lambda name,r:seen.append(r)));self.assertEqual(len(seen),1);self.assertTrue(seen[0].converged);saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
