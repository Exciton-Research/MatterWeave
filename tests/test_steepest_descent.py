"""Steepest-descent search directions, constrained minima and run-file support."""

from dataclasses import replace
from itertools import product
import json
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,ParticleSprings,LennardJones,UniformField,Rattle,
    ForceOverride,AverageForce,ForceProjection,MinimizationSettings,minimize)
from matterweave.native import potential_spec
from tests.test_projected_minimization import system,target,SETTINGS


try:
    import numpy as np
except ImportError:
    np=None


class SteepestDescentPhysics(TestCase):
    def test_closed_two_step_anisotropic_descent_uses_current_downhill_force(self):
        reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,));start=replace(reference,positions=((1.,1.,0.),));terms=(ParticleSprings.from_state(reference,stiffness=1.,direction='x'),ParticleSprings.from_state(reference,stiffness=3.,direction='y'));first=minimize(start,terms,MinimizationSettings(method='sd',ftol=0.,maxiter=1,dmax=10.));second=minimize(start,terms,MinimizationSettings(method='sd',ftol=0.,maxiter=2,dmax=10.));self.assertEqual(first.reason,'iteration limit');self.assertEqual(second.reason,'iteration limit')
        for a,b in zip(first.state.positions[0],(.75,.25,0.)):self.assertAlmostEqual(a,b,delta=5e-16)
        for a,b in zip(second.state.positions[0],(.375,-.125,0.)):self.assertAlmostEqual(a,b,delta=5e-16)
        self.assertAlmostEqual(first.evaluation.energy,.375,delta=5e-16);self.assertAlmostEqual(second.evaluation.energy,.09375,delta=5e-16)

    def test_both_methods_reach_closed_nonlinear_lj_pair_minimum_and_preserve_state(self):
        start=State((0,1),(1.,3.),((2.,2.,2.),(2.92,2.,2.)),((.1,.2,.3),)*2,step=8)
        for method in ('cg','sd'):
            result=minimize(start,(LennardJones(),),MinimizationSettings(method=method,ftol=1e-9));self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,1e-9);self.assertAlmostEqual(dist(*result.state.positions),2**(1/6),delta=1e-10);self.assertEqual(replace(result.state,positions=start.positions),start)

    def test_static_projected_targets_for_masks_group_translation_and_both_directions(self):
        reference,start,spring=system()
        for p in (ForceOverride((0.,None,0.),particles=(1,3)),AverageForce((0.,None,0.),particles=(0,2)),ForceProjection((1.,2.,-3.),'line'),ForceProjection((1.,2.,-3.),'plane')):
            result=minimize(start,(spring,p),replace(SETTINGS,method='sd'));self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,SETTINGS.ftol);expected=target(reference,start,p)
            for row,other in zip(result.state.positions,expected):
                for a,b in zip(row,other):self.assertAlmostEqual(a,b,delta=2e-10)

    def test_unequal_stiffness_quadratic_and_body_coordinates(self):
        for shape in ('point','sphere','body','mixed'):
            reference,start,_=system(shape);terms=tuple(ParticleSprings.from_state(reference,stiffness=k,particles=(pid,)) for pid,k in zip(reference.ids,(.5,1.,2.,3.)));result=minimize(start,terms,replace(SETTINGS,method='sd'));self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,SETTINGS.ftol)
            for row,other in zip(result.state.positions,reference.positions):
                for a,b in zip(row,other):self.assertAlmostEqual(a,b,delta=2e-10)
            self.assertEqual(replace(result.state,positions=start.positions),start)

    def test_rattle_tangent_descent_reaches_closed_dimer_orientation(self):
        start=State((0,1),(1.,3.),((0.,-.5,0.),(0.,.5,0.)),((0.,)*3,)*2);terms=(UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,)));settings=MinimizationSettings(method='sd',ftol=1e-8,maxiter=3000,maxeval=30000);result=minimize(start,terms,settings,constraints=Rattle(((0,1,1.),)));self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,1e-8);self.assertAlmostEqual(dist(*result.state.positions),1.,delta=2e-9);self.assertAlmostEqual(result.evaluation.energy,-.01,delta=2e-12)

    def test_budgets_and_invalid_trials_keep_original_algorithm_limits(self):
        reference,start,spring=system()
        for options,reason in ((dict(maxiter=0),'iteration limit'),(dict(maxeval=1),'evaluation limit')):
            result=minimize(start,(spring,),MinimizationSettings(method='sd',**options));self.assertIs(result.state,start);self.assertEqual(result.reason,reason);self.assertEqual(result.evaluations,1)
        result=minimize(start,(spring,),MinimizationSettings(method='sd',dmax=.001,maxiter=1));self.assertEqual(result.iterations,1)
        for row,old in zip(result.state.positions,start.positions):
            for a,b in zip(row,old):self.assertLessEqual(abs(a-b),.001+1e-15)

    def test_json_method_roundtrip_default_and_all_static_projection_styles(self):
        from matterweave.runfile import read_run
        reference,start,spring=system()
        for p in (ForceOverride((0.,None,0.)),AverageForce((0.,None,0.)),ForceProjection((1.,2.,-3.),'plane')):
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'run.json';data=dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring),potential_spec(p)],minimize=dict(method='sd',ftol=1e-9),steps=0);path.write_text(json.dumps(data));run=read_run(path);self.assertEqual(run.minimize.method,'sd');self.assertTrue(minimize(run.state,run.potentials,run.minimize).converged);del data['minimize']['method'];path.write_text(json.dumps(data));self.assertEqual(read_run(path).minimize.method,'cg')

    def test_invalid_method_and_energy_model_rejections(self):
        for method in ('spin','invalid',None,True,0):
            with self.assertRaises(ValueError):MinimizationSettings(method=method)
        reference,start,spring=system()
        for method in ('cg','sd'):
            with self.assertRaises(ValueError):minimize(start,(spring,ForceOverride((.1,None,None))),MinimizationSettings(method=method))


@skipUnless(np is not None,'requires arrays extra')
class SteepestDescentProtocol(TestCase):
    def test_deleted_source_minimization_stage_and_exact_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        reference,start,spring=system();terms=(spring,AverageForce((0.,None,0.),particles=(0,2)));observed=[]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(p) for p in terms],dt=.0001,stages=[dict(name='relax',steps=0,minimize=dict(method='sd',ftol=1e-9)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True,on_minimize=lambda name,result:observed.append((name,result))));self.assertEqual(len(observed),1);self.assertTrue(observed[0][1].converged);self.assertLessEqual(observed[0][1].force_norm,1e-9);saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
