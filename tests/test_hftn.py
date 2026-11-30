#!/usr/bin/env python3
"""Newton curvature, finite force differences, trust bounds and physical phase."""

from dataclasses import replace
from math import dist,fsum
from unittest import TestCase,skipUnless
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from matterweave.native import potential_spec

try:
    import numpy as np
except ImportError:
    np=None

from matterweave import (State,Evaluation,ParticleSprings,LennardJones,UniformField,
    DipoleField,ForceOverride,AverageForce,ForceProjection,Rattle,
    MinimizationSettings,minimize)
from tests.test_projected_minimization import system,target
from tests.test_orientation_minimization import system as rotor


class DenseWell:
    def __init__(self,offset=0.):self.calls=0;self.offset=offset
    def evaluate(self,state):
        self.calls+=1;x=tuple(a-b for a,b in zip(state.positions[0],(.1,.2,.3)));matrix=((4.,1.,0.),(1.,3.,.5),(0.,.5,2.));gradient=tuple(fsum(a*b for a,b in zip(row,x)) for row in matrix);return Evaluation(self.offset+.5*fsum(a*b for a,b in zip(x,gradient)),(tuple(-f for f in gradient),))


class NewtonRelaxation(TestCase):
    def test_closed_dense_minimum_and_force_resolution_with_energy_offset(self):
        start=State((0,),(2.,),((1.,-2.,.5),),((.1,.2,.3),),step=9)
        for offset in (0.,1e100):
            p=DenseWell(offset);r=minimize(start,[p],MinimizationSettings(method='hftn',ftol=1e-9,dmax=.5));self.assertTrue(r.converged,r.reason);self.assertLessEqual(r.force_norm,1e-9);self.assertLess(r.iterations,30);self.assertEqual(r.evaluations,p.calls)
            for actual,wanted in zip(r.state.positions[0],(.1,.2,.3)):self.assertAlmostEqual(actual,wanted,delta=1e-9)
            self.assertEqual(r.state.velocities,start.velocities);self.assertEqual(r.state.step,9)

    def test_unit_independent_tiny_curvature_and_large_force_products(self):
        reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,));start=replace(reference,positions=((1.,0.,0.),))
        for stiffness,tolerance in ((1e-10,1e-12),(1e-200,1e-210),(1e200,1e190)):
            model=ParticleSprings.from_state(reference,stiffness=stiffness);r=minimize(start,[model],MinimizationSettings(method='hftn',ftol=tolerance,maxiter=100,maxeval=1000));self.assertTrue(r.converged,(stiffness,r.reason));self.assertLess(abs(r.state.positions[0][0]),1e-9)

    def test_nonlinear_lj_minimum_and_force_norms(self):
        start=State((0,1),(1.,3.),((2.,2.,2.),(2.92,2.,2.)),((.1,.2,.3),)*2)
        for norm in ('two','max','inf'):
            r=minimize(start,[LennardJones()],MinimizationSettings(method='hftn',ftol=1e-9,norm=norm));self.assertTrue(r.converged,r.reason);self.assertAlmostEqual(dist(*r.state.positions),2**(1/6),delta=2e-10);self.assertEqual(r.state.velocities,start.velocities)

    def test_static_subspaces_all_shapes_and_conservative_snapshot_phase(self):
        for shape in ('point','sphere','body','mixed'):
            reference,start,spring=system(shape)
            for p in (ForceOverride((0.,None,0.),particles=(1,3)),AverageForce((0.,None,0.),particles=(0,2)),ForceProjection((1.,2.,-3.),'line'),ForceProjection((1.,2.,-3.),'plane')):
                r=minimize(start,[spring,p],MinimizationSettings(method='hftn',ftol=1e-8));self.assertTrue(r.converged,r.reason)
                for row,wanted in zip(r.state.positions,target(reference,start,p)):
                    for a,b in zip(row,wanted):self.assertAlmostEqual(a,b,delta=2e-8)
                self.assertEqual(r.state.velocities,start.velocities);self.assertEqual(r.state.angular_momenta,start.angular_momenta);self.assertEqual(r.state.angular_velocities,start.angular_velocities)

    def test_curved_orientation_and_distance_constrained_minima(self):
        state=rotor();field=DipoleField((0.,0.,1.),((1,.2,.3,.4),));r=minimize(state,[field],MinimizationSettings(method='hftn',ftol=1e-8,rotation_scale=.3));self.assertTrue(r.converged,r.reason);self.assertAlmostEqual(r.evaluation.energy,-(.2**2+.3**2+.4**2)**.5,places=13);self.assertEqual(r.state.angular_momenta,state.angular_momenta)
        state=State((0,1),(1.,3.),((0.,-.5,0.),(0.,.5,0.)),((0.,)*3,)*2);terms=[UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,))];r=minimize(state,terms,MinimizationSettings(method='hftn',ftol=1e-8),constraints=Rattle(((0,1,1.),)));self.assertTrue(r.converged,r.reason);self.assertAlmostEqual(r.evaluation.energy,-.01,places=12);self.assertAlmostEqual(dist(*r.state.positions),1.,delta=2e-9)

    def test_budgets_and_invalid_probe_or_trial_keep_the_last_valid_state(self):
        start=State((0,),(1.,),((1.,0.,0.),),((.1,.2,.3),))
        for limit in (1,2,3,4,5,6,8):
            p=DenseWell();r=minimize(start,[p],MinimizationSettings(method='hftn',ftol=0.,maxeval=limit));self.assertLessEqual(r.evaluations,limit);self.assertEqual(r.evaluations,p.calls);self.assertEqual(r.reason,'evaluation limit')
        p=DenseWell();r=minimize(start,[p],MinimizationSettings(method='hftn',maxiter=0));self.assertIs(r.state,start);self.assertEqual(r.evaluations,1)
        class Domain:
            def evaluate(self,s):
                if s.positions[0][0]<.99:raise ValueError('outside domain')
                return Evaluation(s.positions[0][0],((-1.,0.,0.),))
        r=minimize(start,[Domain()],MinimizationSettings(method='hftn',ftol=0.,maxeval=100));self.assertFalse(r.converged);self.assertGreaterEqual(r.state.positions[0][0],.99)

    def test_negative_curvature_trust_step_escapes_a_double_well(self):
        class DoubleWell:
            def evaluate(self,s):
                x=s.positions[0][0];return Evaluation((x*x-1)**2,((4*x*(1-x*x),0.,0.),))
        start=State((0,),(1.,),((.1,0.,0.),),((0.,)*3,));r=minimize(start,[DoubleWell()],MinimizationSettings(method='hftn',ftol=1e-9));self.assertTrue(r.converged,r.reason);self.assertAlmostEqual(r.state.positions[0][0],1.,delta=2e-10);self.assertLess(r.evaluation.energy,1e-18)


@skipUnless(np is not None,'requires arrays extra')
class NewtonProtocol(TestCase):
    def test_deleted_input_completed_minimization_and_exact_tail(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        reference,start,spring=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',minimize=dict(method='hftn',ftol=1e-8)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
