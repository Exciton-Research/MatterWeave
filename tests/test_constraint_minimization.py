"""Exact-distance energy relaxation and constrained stationary forces."""

from dataclasses import replace
import json
from math import dist,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,MinimizationSettings,Rattle,State,UniformField,minimize

try:
    import numpy as np
except ImportError:
    np = None


def dimer():
    return State((0,1),(1.,2.),((3.,3.,3.),(4.2,3.2,3.3)),((.1,.2,.3),(-.1,.3,.2)),
                 Cell((8.,)*3,(.2,.1,.15)),step=17)


def fields(force=(.2,.4,.6)):
    return (UniformField(force=force,particles=(0,)),
            UniformField(force=tuple(-v for v in force),particles=(1,)))


class ConstrainedMinimum(TestCase):
    def test_analytic_dimer_projection_stationarity_and_invariants(self):
        state = dimer()
        constraints = Rattle(((0,1,1.),),tolerance=1e-13)
        settings = MinimizationSettings(ftol=1e-10,maxiter=2000)
        result = minimize(state,fields(),settings,constraints=constraints)
        self.assertTrue(result.converged,result.reason)
        self.assertLess(result.force_norm,settings.ftol)
        self.assertAlmostEqual(dist(*result.state.positions),1.,delta=6e-14)
        expected = -sqrt(.2**2+.4**2+.6**2)
        self.assertAlmostEqual(result.evaluation.energy,expected,delta=8e-14)
        self.assertGreater(sum(v*v for v in result.evaluation.forces[0]),.5)
        self.assertEqual(result.state.velocities,state.velocities)
        self.assertEqual(result.state.step,state.step)
        self.assertEqual(result.state.cell,state.cell)
        self.assertEqual(result.state.removed_dof,1)
        for a,b,c,d in zip(*result.state.positions,*state.positions):
            self.assertAlmostEqual(a+b,c+d,delta=3e-14)
        for masses in ((1.,1.),(10.,.2)):
            other = minimize(replace(state,masses=masses),fields(),settings,constraints=constraints)
            self.assertEqual(other.state.positions,result.state.positions)

    def test_step_bound_singular_constraints_and_input_validation(self):
        state = dimer()
        length = dist(*state.positions)
        result = minimize(state,fields((20.,40.,60.)),MinimizationSettings(dmax=.03,maxiter=1),
                          constraints=Rattle(((0,1,length),)))
        self.assertLessEqual(max(abs(a-b) for row,old in zip(result.state.positions,state.positions) for a,b in zip(row,old)),.03)
        singular = State((0,1,2),(1.,)*3,((0.,0.,0.),(1.,0.,0.),(2.,0.,0.)),((0.,)*3,)*3)
        with self.assertRaisesRegex(ValueError,'dependent'):
            minimize(singular,(),constraints=Rattle(((0,1,1.),(1,2,1.),(0,2,2.))))
        with self.assertRaisesRegex(ValueError,'Rattle'):
            minimize(state,(),constraints={})


@skipUnless(np is not None,'requires arrays extra')
class RigidRelaxation(TestCase):
    def test_rigid_triangle_known_rotation(self):
        x = np.array(((2.,2.,2.),(3.,2.,2.),(2.,3.,2.)))
        center = x.mean(axis=0)
        centered = x-center
        rotated = centered[:,[2,0,1]]
        terms = tuple(UniformField(force=tuple(v),particles=(i,)) for i,v in enumerate(rotated))
        constraints = Rattle(tuple((i,j,float(np.linalg.norm(x[i]-x[j]))) for i,j in ((0,1),(1,2),(0,2))),tolerance=1e-13)
        state = State(range(3),(1.,2.,3.),x,np.zeros_like(x))
        result = minimize(state,terms,MinimizationSettings(ftol=1e-8,maxiter=3000,dmax=.05),constraints=constraints)
        self.assertTrue(result.converged,result.reason)
        np.testing.assert_allclose(result.state.positions,center+rotated,rtol=0,atol=3e-8)
        self.assertAlmostEqual(result.evaluation.energy,-float((centered*centered).sum()),delta=2e-13)

    def test_protocol_minimize_then_dynamics_and_deleted_input_restart(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.native import potential_spec
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        state = dimer()
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'saved.npz'
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                masses=state.masses,box=state.cell.lengths,tilts=state.cell.tilts,potentials=[potential_spec(p) for p in fields()],
                constraints=dict(bonds=[[0,1,1.]]),dt=.0002,stages=[
                    dict(name='relax',minimize=dict(ftol=1e-8)),dict(name='nve',steps=3),
                    dict(name='nvt',steps=4,nvt=dict(temperature=.1,tdamp=.3))])))
            frames = list(run_protocol(read_run(source),pressure=True))
            source.unlink()
            for frame in frames:
                self.assertAlmostEqual(float(np.linalg.norm(frame.positions[0]-frame.positions[1])),1.,delta=1e-12)
            for split in (0,2,5):
                save_checkpoint(path,frames[split])
                actual = list(restart(path,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames[split:]))
                for a,b in zip(actual,frames[split:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    np.testing.assert_array_equal(a.constraint_forces,b.constraint_forces)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()
