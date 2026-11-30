#!/usr/bin/env python3
"""FIRE and ABC-FIRE recurrences, adaptive controls and retained physical phase."""

from dataclasses import replace
from decimal import Decimal,localcontext
import json
from math import dist,isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Evaluation,ParticleSprings,LennardJones,DipoleField,
    UniformField,Rattle,ForceOverride,AverageForce,ForceProjection,FIRESettings,
    MinimizationSettings,minimize)
from matterweave.native import potential_spec
from tests.test_projected_minimization import system,target
from tests.test_orientation_minimization import system as body_system

try:
    import numpy as np
except ImportError:
    np=None


def recurrence(count,scheme,abc,*,dt=.1,delay=3,halfback=True,initialdelay=True):
    with localcontext() as context:
        context.prec=100;D=Decimal;x=D(1);v=D(0);step=D(dt);minimum=step*D(.02);maximum=step*10;alpha=D(.25);last=0
        if scheme=='leapfrog':v=step/2
        for n in range(1,count+1):
            f=-x;positive=v*f>0
            if positive:
                denominator=1-(1-alpha)**(n-last) if abc else D(1);a=(1-alpha)/denominator;b=alpha*abs(v/f)/denominator
                if n-last>delay:step=min(step*D(1.1),maximum);alpha*=D(.99)
            else:
                last=n
                if not initialdelay or n>=delay:
                    alpha=D(.25)
                    if step*D(.5)>=minimum:step*=D(.5)
                if halfback:x-=step*v/2
                v=D(0)
                if not abc:f=-x
            if scheme=='eulerexplicit':
                if positive:v=a*v+b*f
                x+=step*v;v+=step*f
            else:
                v+=step*f/(2 if scheme=='verlet' else 1)
                if positive:v=a*v+b*f
                x+=step*v
                if scheme=='verlet':v-=step*x/2
        return float(x)


class AdaptiveRelaxation(TestCase):
    def test_independent_decimal_recurrences_all_integrators_and_bias_correction(self):
        ref=State((0,),(1.,),((0.,)*3,),((.1,.2,.3),),step=9);start=replace(ref,positions=((1.,0.,0.),));spring=ParticleSprings.from_state(ref,stiffness=1.)
        for scheme in ('eulerimplicit','verlet','leapfrog','eulerexplicit'):
            for abc in (False,True):
                for halfback,initialdelay in ((False,False),(True,True)):
                    for n in (1,2,7,20,50):
                        options=FIRESettings(integrator=scheme,abcfire=abc,delaystep=3,halfstepback=halfback,initialdelay=initialdelay);r=minimize(start,[spring],MinimizationSettings(method='fire',dt=.1,dmax=100.,ftol=0.,maxiter=n,fire=options));self.assertAlmostEqual(r.state.positions[0][0],recurrence(n,scheme,abc,halfback=halfback,initialdelay=initialdelay),delta=2e-13);self.assertEqual(r.iterations,n);self.assertEqual(r.state.velocities,start.velocities);self.assertEqual(r.state.step,9)

    def test_closed_lj_minimum_all_integrators_and_norms(self):
        start=State((0,1),(1.,3.),((2.,2.,2.),(2.92,2.,2.)),((.1,.2,.3),)*2)
        for scheme in ('eulerimplicit','verlet','leapfrog','eulerexplicit'):
            for abc in (False,True):
                for norm in ('two','max','inf'):
                    r=minimize(start,[LennardJones()],MinimizationSettings(method='fire',dt=.005,ftol=1e-8,maxiter=10000,maxeval=30000,norm=norm,fire=FIRESettings(integrator=scheme,abcfire=abc)));self.assertTrue(r.converged,(scheme,abc,norm,r.reason));self.assertAlmostEqual(dist(*r.state.positions),2**(1/6),delta=2e-9);self.assertEqual(r.state.velocities,start.velocities)

    def test_static_subspaces_and_all_shapes_preserve_md_fields(self):
        for shape in ('point','sphere','body','mixed'):
            reference,start,spring=system(shape)
            for p in (ForceOverride((0.,None,0.),particles=(1,3)),AverageForce((0.,None,0.),particles=(0,2)),ForceProjection((1.,2.,-3.),'line'),ForceProjection((1.,2.,-3.),'plane')):
                r=minimize(start,[spring,p],MinimizationSettings(method='fire',dt=.03,ftol=1e-8,maxiter=10000));self.assertTrue(r.converged)
                for row,wanted in zip(r.state.positions,target(reference,start,p)):
                    for a,b in zip(row,wanted):self.assertAlmostEqual(a,b,delta=2e-8)
                self.assertEqual(r.state.velocities,start.velocities);self.assertEqual(r.state.angular_velocities,start.angular_velocities);self.assertEqual(r.state.angular_momenta,start.angular_momenta)

    def test_closed_rotor_and_distance_constrained_minima(self):
        state=body_system();field=DipoleField((0.,0.,1.),((1,.2,.3,.4),));r=minimize(state,[field],MinimizationSettings(method='fire',dt=.03,rotation_scale=.3,ftol=1e-8,maxiter=10000));self.assertTrue(r.converged);self.assertEqual(r.state.angular_momenta,state.angular_momenta)
        state=State((0,1),(1.,3.),((0.,-.5,0.),(0.,.5,0.)),((0.,)*3,)*2);terms=[UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,))];r=minimize(state,terms,MinimizationSettings(method='fire',dt=.1,ftol=1e-8,maxiter=10000),constraints=Rattle(((0,1,1.),)));self.assertTrue(r.converged);self.assertAlmostEqual(dist(*r.state.positions),1.,delta=2e-9);self.assertAlmostEqual(r.evaluation.energy,-.01,delta=2e-12)

    def test_range_safe_mixing_and_combined_mass_kick(self):
        for force,x in ((1e-11,1e-11),(1e-200,1e-200)):
            state=State((0,),(1.,),((x,0.,0.),),((0.,)*3,));r=minimize(state,[UniformField(force=(force,0.,0.))],MinimizationSettings(method='fire',dt=.1,ftol=0.,maxiter=2));self.assertAlmostEqual(r.state.positions[0][0]/x,1.0275,places=14)
        state=State((0,),(1e300,),((1e-200,0.,0.),),((0.,)*3,));r=minimize(state,[UniformField(force=(1e300,0.,0.))],MinimizationSettings(method='fire',dt=1e-100,ftol=0.,maxiter=1));self.assertAlmostEqual(r.state.positions[0][0]/1e-200,2.,places=14)

    def test_actual_displacement_bound_and_evaluation_budget(self):
        class Record:
            def __init__(self):self.positions=[]
            def evaluate(self,s):self.positions.append(s.positions[0][0]);return Evaluation(-100.*s.positions[0][0],((100.,0.,0.),))
        state=State((0,),(1.,),((1.,0.,0.),),((.1,.2,.3),))
        for abc in (False,True):
            p=Record();r=minimize(state,[p],MinimizationSettings(method='fire',dt=1.,dmax=.01,ftol=0.,maxiter=20,maxeval=10000,fire=FIRESettings(abcfire=abc)));self.assertEqual(r.iterations,20);self.assertLessEqual(max(abs(b-a) for a,b in zip(p.positions,p.positions[1:])),.010000000000001)
        for limit in (1,2,3):
            r=minimize(state,[UniformField(force=(1.,0.,0.))],MinimizationSettings(method='fire',maxeval=limit,ftol=0.));self.assertEqual(r.reason,'evaluation limit');self.assertLessEqual(r.evaluations,limit)
        class Domain:
            def evaluate(self,s):
                if s.positions[0][0]<.99:raise ValueError('outside domain')
                return Evaluation(s.positions[0][0],((-1.,0.,0.),))
        r=minimize(state,[Domain()],MinimizationSettings(method='fire',dt=10.,ftol=0.,maxeval=20));self.assertFalse(r.converged);self.assertGreaterEqual(r.state.positions[0][0],.99);self.assertEqual(r.evaluations,20)

    def test_projected_mass_kicks_obey_the_actual_coordinate_bound(self):
        class Record:
            def __init__(self):self.positions=[]
            def evaluate(self,state):
                self.positions.append(state.positions);return Evaluation(-sum(x[0]*f for x,f in zip(state.positions,(3.,3.,3.))),((3.,0.,0.),(3.,0.,0.),(3.,0.,0.)))
        state=State((0,1,2),(10.,1.,.1),((1.,0.,0.),(2.,0.,0.),(3.,0.,0.)),((0.,)*3,)*3);p=Record();r=minimize(state,[p,AverageForce((0.,None,None))],MinimizationSettings(method='fire',dt=.1,dmax=.01,ftol=0.,maxiter=20));self.assertEqual(r.iterations,20)
        for old,new in zip(p.positions,p.positions[1:]):self.assertLessEqual(max(abs(a-b) for row,before in zip(new,old) for a,b in zip(row,before)),.01)
        self.assertAlmostEqual(r.state.positions[1][0]-r.state.positions[0][0],1.,places=14);self.assertAlmostEqual(r.state.positions[2][0]-r.state.positions[1][0],1.,places=14)

    def test_nonpositive_power_limit_and_energy_delay(self):
        class Absolute:
            def evaluate(self,state):
                x=state.positions[0][0];return Evaluation(abs(x),((-1. if x>0 else 1.,0.,0.),))
        state=State((0,),(1.,),((1.,0.,0.),),((0.,)*3,));r=minimize(state,[Absolute()],MinimizationSettings(method='fire',dt=1.,dmax=10.,ftol=0.,maxiter=100,fire=FIRESettings(vdfmax=2)));self.assertEqual(r.reason,'nonpositive power limit');self.assertFalse(r.converged);self.assertEqual(r.iterations,2)
        reference=replace(state,positions=((0.,)*3,));spring=ParticleSprings.from_state(reference,stiffness=1.);r=minimize(state,[spring],MinimizationSettings(method='fire',dt=.01,ftol=0.,etol=1.,fire=FIRESettings(delaystep=3)));self.assertEqual(r.reason,'energy tolerance');self.assertGreater(r.iterations,4)

    def test_zero_budget_does_not_initialize_leapfrog_artificial_motion(self):
        state=State((0,),(1e-308,),((0.,)*3,),((0.,)*3,));field=UniformField(force=(1e308,0.,0.))
        for options,reason in ((dict(maxiter=0),'iteration limit'),(dict(maxeval=1),'evaluation limit')):
            r=minimize(state,[field],MinimizationSettings(method='fire',dt=1.,fire=FIRESettings(integrator='leapfrog'),**options));self.assertIs(r.state,state);self.assertEqual(r.reason,reason);self.assertEqual(r.evaluations,1)

    def test_small_force_momentum_growth_and_stable_abc_factor(self):
        state=State((0,),(1.,),((1.,0.,0.),),((.1,.2,.3),));r=minimize(state,[UniformField(force=(1e-13,0.,0.))],MinimizationSettings(method='fire',dt=.01,ftol=0.,maxiter=20));self.assertEqual(r.iterations,20);self.assertGreater(r.state.positions[0][0],1.)
        state=replace(state,positions=((1e-100,0.,0.),));r=minimize(state,[UniformField(force=(1e-100,0.,0.))],MinimizationSettings(method='fire',dt=.1,ftol=0.,maxiter=2,fire=FIRESettings(abcfire=True,alpha0=1e-300)))
        with localcontext() as context:
            context.prec=100;expected=float(Decimal(1e-100)*(1+2*Decimal(.1)**2/Decimal(1e-10)))
        self.assertAlmostEqual(r.state.positions[0][0]/expected,1.,places=14);self.assertEqual(r.state.velocities,state.velocities)

    def test_settings_and_json_controls(self):
        for params in (dict(integrator='bad'),dict(abcfire=1),dict(tmax=.5),dict(tmin=2),dict(dtgrow=.9),dict(dtshrink=0),dict(alpha0=0),dict(alphashrink=2),dict(delaystep=True),dict(vdfmax=-1),dict(halfstepback=0),dict(initialdelay=None)):
            with self.assertRaises(ValueError):FIRESettings(**params)
        with self.assertRaises(ValueError):MinimizationSettings(method='fire',fire=None)
        reference,start,spring=system()
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],minimize=dict(method='fire',dt=.03,ftol=1e-8,fire=dict(integrator='verlet',abcfire=True)),steps=0)));run=read_run(path);self.assertEqual(run.minimize.fire,FIRESettings(integrator='verlet',abcfire=True));self.assertTrue(minimize(run.state,run.potentials,run.minimize).converged)


@skipUnless(np is not None,'requires arrays extra')
class AdaptiveProtocol(TestCase):
    def test_completed_relaxation_deleted_input_and_exact_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        reference,start,spring=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',minimize=dict(method='fire',dt=.03,ftol=1e-8,fire=dict(integrator='verlet',abcfire=True))),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
