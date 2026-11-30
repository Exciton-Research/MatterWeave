"""Selected convergence norms without changing Euclidean search directions."""

from dataclasses import replace
from itertools import product
import json
from math import dist,hypot,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,UniformField,DipoleField,ParticleSprings,LennardJones,
    ForceOverride,Rattle,MinimizationSettings,minimize,evaluate)
from matterweave.native import potential_spec
from tests.test_projected_minimization import system

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    state=State((0,1),(1.,3.),((0.,)*3,)*2,((0.,)*3,)*2)
    return state,(UniformField(force=(3.,4.,0.),particles=(0,)),UniformField(force=(1.,2.,2.),particles=(1,)))


def selected(rows,style):
    if style=='two':return hypot(*(hypot(*row) for row in rows))
    if style=='max':return max(hypot(*row) for row in rows)
    return max(abs(v) for row in rows for v in row)


class MinimizationNormPhysics(TestCase):
    def test_closed_global_per_vector_and_component_norms_and_methods(self):
        state,terms=fixture()
        for method,(norm,expected) in product(('cg','sd'),(('two',sqrt(34.)),('max',5.),('inf',4.))):
            r=minimize(state,terms,MinimizationSettings(method=method,norm=norm,ftol=0.,maxiter=0));self.assertEqual(r.force_norm,expected);self.assertIs(r.state,state);self.assertEqual(r.reason,'iteration limit')

    def test_initial_force_tolerance_uses_selected_criterion(self):
        state,terms=fixture()
        for ftol,norm in product((4.5,5.5,6.),('two','max','inf')):
            r=minimize(state,terms,MinimizationSettings(norm=norm,ftol=ftol,maxiter=0));expected=dict(two=sqrt(34.),max=5.,inf=4.)[norm];self.assertEqual(r.converged,expected<=ftol);self.assertEqual(r.iterations,0);self.assertEqual(r.evaluations,1)

    def test_norm_does_not_rescale_cg_or_sd_search_directions(self):
        reference=State((0,),(1.,),((0.,)*3,),((0.,)*3,));state=replace(reference,positions=((1.,1.,0.),));terms=(ParticleSprings.from_state(reference,stiffness=1.,direction='x'),ParticleSprings.from_state(reference,stiffness=3.,direction='y'))
        for method in ('cg','sd'):
            results=[minimize(state,terms,MinimizationSettings(method=method,norm=norm,ftol=0.,maxiter=2,dmax=10.)) for norm in ('two','max','inf')]
            for r in results[1:]:self.assertEqual(r.state.positions,results[0].state.positions);self.assertEqual(r.evaluation.energy,results[0].evaluation.energy);self.assertEqual(r.evaluations,results[0].evaluations)
            for norm,r in zip(('two','max','inf'),results):self.assertEqual(r.force_norm,selected(r.evaluation.forces,norm))

    def test_body_rotation_scale_contributes_independent_three_vector_blocks(self):
        from tests.test_orientation_minimization import system as body_system
        state=body_system();terms=(DipoleField((0.,0.,1.),((1,.2,.3,.4),)),);r=evaluate(state,terms)
        for scale,norm in product((.3,2.),('two','max','inf')):
            rows=r.forces+tuple(tuple(t/scale for t in row) for row in r.torques);result=minimize(state,terms,MinimizationSettings(norm=norm,rotation_scale=scale,ftol=0.,maxiter=0));self.assertEqual(result.force_norm,selected(rows,norm))

    def test_static_projection_and_rattle_use_allowed_direction_norms(self):
        reference,start,spring=system();p=ForceOverride((0.,None,0.),particles=(0,2));r=evaluate(start,(spring,p))
        for norm in ('two','max','inf'):
            result=minimize(start,(spring,p),MinimizationSettings(norm=norm,ftol=0.,maxiter=0));self.assertEqual(result.force_norm,selected(r.forces,norm))
        state=State((0,1),(1.,3.),((-.5,0.,0.),(.5,0.,0.)),((0.,)*3,)*2);terms=(UniformField(force=(3.,4.,0.),particles=(0,)),UniformField(force=(-3.,-4.,0.),particles=(1,)));constraint=Rattle(((0,1,1.),))
        for norm,expected in (('two',sqrt(32.)),('max',4.),('inf',4.)):
            result=minimize(state,terms,MinimizationSettings(norm=norm,ftol=0.,maxiter=0),constraints=constraint);self.assertEqual(result.force_norm,expected)

    def test_large_forces_avoid_squares_and_initial_selected_norm_can_fit_alone(self):
        state=State((0,),(1.,),((0.,)*3,),((0.,)*3,));terms=(UniformField(force=(1e200,)*3),)
        for norm in ('two','max','inf'):
            result=minimize(state,terms,MinimizationSettings(norm=norm,ftol=2e200));self.assertTrue(result.converged);self.assertEqual(result.iterations,0);self.assertEqual(result.force_norm,selected(((1e200,)*3,),norm))
        result=minimize(state,(UniformField(force=(1.7e308,)*3),),MinimizationSettings(norm='inf',ftol=1.75e308));self.assertTrue(result.converged);self.assertEqual(result.force_norm,1.7e308)
        result=minimize(state,(UniformField(force=(1.7e308,)*3),),MinimizationSettings(norm='inf',ftol=0.,maxiter=0));self.assertEqual(result.reason,'iteration limit');self.assertEqual(result.force_norm,1.7e308)
        with self.assertRaises(ValueError):minimize(state,(UniformField(force=(1.7e308,)*3),),MinimizationSettings(norm='two',ftol=1.75e308))

    def test_both_methods_and_norms_reach_closed_lj_minimum(self):
        state=State((0,1),(1.,3.),((2.,2.,2.),(2.92,2.,2.)),((0.,)*3,)*2)
        for method,norm in product(('cg','sd'),('two','max','inf')):
            r=minimize(state,(LennardJones(),),MinimizationSettings(method=method,norm=norm,ftol=1e-8));self.assertTrue(r.converged);self.assertLessEqual(r.force_norm,1e-8);self.assertAlmostEqual(dist(*r.state.positions),2**(1/6),delta=1e-9)

    def test_json_norm_default_and_invalid_values(self):
        from matterweave.runfile import read_run
        reference,start,spring=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';data=dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],minimize=dict(method='sd',norm='inf',ftol=1e-9),steps=0);path.write_text(json.dumps(data));self.assertEqual(read_run(path).minimize.norm,'inf');del data['minimize']['norm'];path.write_text(json.dumps(data));self.assertEqual(read_run(path).minimize.norm,'two')
        for norm in ('invalid','euclidean',None,True,0):
            with self.assertRaises(ValueError):MinimizationSettings(norm=norm)


@skipUnless(np is not None,'requires arrays extra')
class MinimizationNormProtocol(TestCase):
    def test_selected_norm_survives_deleted_source_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        reference,start,spring=system();observed=[]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring)],dt=.0001,stages=[dict(name='relax',steps=0,minimize=dict(method='sd',norm='max',ftol=1e-9)),dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True,on_minimize=lambda name,result:observed.append(result)));self.assertEqual(len(observed),1);self.assertTrue(observed[0].converged);self.assertLessEqual(observed[0].force_norm,1e-9);saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
