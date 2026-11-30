"""Safeguarded directional-force interpolation with unchanged backtracking defaults."""

from dataclasses import replace
from itertools import product
import json
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Evaluation,ParticleSprings,LennardJones,ForceOverride,
    DipoleField,UniformField,Rattle,
    AverageForce,ForceProjection,MinimizationSettings,minimize)
from matterweave.native import potential_spec
from tests.test_projected_minimization import system,target,SETTINGS

try:
    import numpy as np
except ImportError:
    np=None


class QuadraticLineSearchPhysics(TestCase):
    def test_closed_isotropic_quadratic_reaches_minimum_in_one_iteration(self):
        reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,));start=replace(reference,positions=((1.,0.,0.),));spring=ParticleSprings.from_state(reference,stiffness=5.)
        for method in ('cg','sd'):
            result=minimize(start,(spring,),MinimizationSettings(method=method,line_search='quadratic',ftol=1e-12,dmax=10.));self.assertTrue(result.converged);self.assertEqual(result.iterations,1);self.assertEqual(result.evaluations,3);self.assertEqual(result.state.positions,reference.positions)

    def test_closed_anisotropic_first_line_minimum_uses_force_secant(self):
        reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,));start=replace(reference,positions=((1.,1.,0.),));terms=(ParticleSprings.from_state(reference,stiffness=1.,direction='x'),ParticleSprings.from_state(reference,stiffness=3.,direction='y'));result=minimize(start,terms,MinimizationSettings(method='sd',line_search='quadratic',ftol=0.,maxiter=1,dmax=10.))
        for a,b in zip(result.state.positions[0],(9/14,-1/14,0.)):self.assertAlmostEqual(a,b,delta=8e-16)
        self.assertAlmostEqual(result.evaluation.energy,3/14,delta=8e-16)

    def test_large_constant_energy_offset_uses_force_information(self):
        class ShiftedWell:
            def evaluate(self,state):
                x=state.positions[0][0]
                return Evaluation(1e100+2.5*x*x,((-5*x,0.,0.),))
        state=State((0,),(1.,),((1.,0.,0.),),((0.,)*3,));r=minimize(state,(ShiftedWell(),),MinimizationSettings(line_search='quadratic',ftol=1e-12,dmax=10.));self.assertTrue(r.converged);self.assertEqual(r.iterations,1);self.assertEqual(r.state.positions,((0.,)*3,));self.assertEqual(r.evaluation.energy,1e100)

    def test_directional_force_differences_can_overflow_before_finite_root(self):
        reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,));start=replace(reference,positions=((1.,0.,0.),));spring=ParticleSprings.from_state(reference,stiffness=1e308);r=minimize(start,(spring,),MinimizationSettings(line_search='quadratic',ftol=1e-12,dmax=10.,maxeval=10));self.assertTrue(r.converged);self.assertEqual(r.state.positions,reference.positions);self.assertEqual(r.iterations,1);self.assertEqual(r.evaluations,5)

    def test_invalid_trials_and_evaluation_budgets_keep_last_accepted_state(self):
        class Well:
            def __init__(self):self.calls=0
            def evaluate(self,state):
                self.calls+=1;x=state.positions[0][0]
                if x<.25:raise ValueError('outside allowed well')
                return Evaluation((x-.5)**2,((1-2*x,0.,0.),))
        state=State((0,),(1.,),((1.,0.,0.),),((0.,)*3,))
        for limit in (2,3):
            well=Well();r=minimize(state,(well,),MinimizationSettings(line_search='quadratic',dmax=1.,maxeval=limit));self.assertEqual(r.evaluations,well.calls);self.assertEqual(r.evaluations,limit)
            if limit==2:self.assertIs(r.state,state);self.assertFalse(r.converged)
            else:self.assertEqual(r.state.positions,((.5,0.,0.),));self.assertTrue(r.converged)

    def test_methods_norms_and_static_subspaces_keep_analytic_targets(self):
        reference,start,spring=system()
        for method,norm,p in product(('cg','sd'),('two','max','inf'),(ForceOverride((0.,None,0.),particles=(1,3)),AverageForce((0.,None,0.),particles=(0,2)),ForceProjection((1.,2.,-3.),'line'),ForceProjection((1.,2.,-3.),'plane'))):
            r=minimize(start,(spring,p),replace(SETTINGS,method=method,norm=norm,line_search='quadratic'));self.assertTrue(r.converged);self.assertLessEqual(r.force_norm,SETTINGS.ftol);expected=target(reference,start,p)
            for row,other in zip(r.state.positions,expected):
                for a,b in zip(row,other):self.assertAlmostEqual(a,b,delta=2e-10)

    def test_nonlinear_lj_and_unchanged_default_backtracking(self):
        start=State((0,1),(1.,3.),((2.,2.,2.),(2.92,2.,2.)),((.1,.2,.3),)*2)
        for method in ('cg','sd'):
            r=minimize(start,(LennardJones(),),MinimizationSettings(method=method,line_search='quadratic',ftol=1e-9));self.assertTrue(r.converged);self.assertAlmostEqual(dist(*r.state.positions),2**(1/6),delta=1e-10)
            default=minimize(start,(LennardJones(),),MinimizationSettings(method=method,ftol=1e-9));explicit=minimize(start,(LennardJones(),),MinimizationSettings(method=method,line_search='backtrack',ftol=1e-9));self.assertEqual(default,explicit)

    def test_conservative_body_orientation_and_distance_retraction(self):
        from tests.test_orientation_minimization import system as body_system
        state=body_system();field=DipoleField((0.,0.,1.),((1,.2,.3,.4),));result=minimize(state,(field,),MinimizationSettings(line_search='quadratic',ftol=1e-8,rotation_scale=.3));self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,1e-8)
        state=State((0,1),(1.,3.),((0.,-.5,0.),(0.,.5,0.)),((0.,)*3,)*2);terms=(UniformField(force=(.01,0.,0.),particles=(0,)),UniformField(force=(-.01,0.,0.),particles=(1,)));result=minimize(state,terms,MinimizationSettings(method='sd',line_search='quadratic',ftol=1e-8,maxiter=3000,maxeval=30000),constraints=Rattle(((0,1,1.),)));self.assertTrue(result.converged);self.assertAlmostEqual(dist(*result.state.positions),1.,delta=2e-9);self.assertAlmostEqual(result.evaluation.energy,-.01,delta=2e-12)

    def test_json_and_invalid_line_search_values(self):
        from matterweave.runfile import read_run
        reference,start,spring=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';data=dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],minimize=dict(method='sd',norm='inf',line_search='quadratic',ftol=1e-9),steps=0);path.write_text(json.dumps(data));self.assertEqual(read_run(path).minimize.line_search,'quadratic');del data['minimize']['line_search'];path.write_text(json.dumps(data));self.assertEqual(read_run(path).minimize.line_search,'backtrack')
        for line in ('invalid','forcezero',None,True):
            with self.assertRaises(ValueError):MinimizationSettings(line_search=line)


@skipUnless(np is not None,'requires arrays extra')
class QuadraticLineSearchProtocol(TestCase):
    def test_deleted_source_quadratic_relaxation_and_exact_protocol_tail(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        reference,start,spring=system();observed=[]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',steps=0,minimize=dict(method='sd',norm='inf',line_search='quadratic',ftol=1e-9)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True,on_minimize=lambda name,result:observed.append(result)));self.assertEqual(len(observed),1);self.assertTrue(observed[0].converged);saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
