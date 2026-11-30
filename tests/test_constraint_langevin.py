"""Constrained stochastic dynamics, backends and exact random continuation."""

from math import dist,exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,Langevin,Rattle,State,velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


class ConstrainedBath(TestCase):
    def test_zero_temperature_com_motion_and_distance(self):
        s = State((7,9),(1.,2.),((1.,1.,1.),(2.,1.,1.)),((.1,.2,.3),)*2,Cell((8.,)*3))
        bath = Langevin(0.,.2,17)
        frames = list(velocity_verlet(s,[],.0002,100,thermostat=bath,constraints=Rattle(((7,9,1.),)),virial=True))
        for state,result in frames:
            self.assertAlmostEqual(dist(*state.positions),1.,delta=2e-12)
            for a,b in zip(*state.velocities):
                self.assertAlmostEqual(a,b,delta=2e-12)
        final = frames[-1][0]
        for actual,initial in zip(final.velocities[0],s.velocities[0]):
            self.assertAlmostEqual(actual,initial*exp(-.02/.2),delta=2e-5)


@skipUnless(np is not None,'requires arrays extra')
class ConstraintBathArrays(TestCase):
    def test_selection_ramp_backend_agreement_and_checkpoint(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        x = np.array(((1.,1.,1.),(2.,1.,1.),(1.2,1.8,1.)))
        v = np.array(((.1,.2,.3),(-.1,.1,.2),(.2,-.1,.1)))
        mass = (3.,1.,2.)
        constraints = Rattle(tuple((i,j,float(np.linalg.norm(x[i]-x[j]))) for i,j in ((0,1),(1,2),(0,2))))
        bath = Langevin(.2,.1,17,final_temperature=.5,ramp_steps=30,particles=(1,0),zero=True)
        s = State(range(3),mass,x,v,Cell((8.,)*3))
        scalar = list(velocity_verlet(s,[],.001,50,thermostat=bath,constraints=constraints,virial=True))
        frames = list(periodic_md(x,v,s.cell,masses=mass,constraints=constraints,thermostat=bath,
                                 dt=.001,steps=50,pressure=True))
        for (a,result),b in zip(scalar,frames):
            np.testing.assert_allclose(a.positions,b.positions,atol=3e-13,rtol=0.)
            np.testing.assert_allclose(a.velocities,b.velocities,atol=3e-12,rtol=0.)
            for i,j,length in constraints.bonds:
                delta = b.positions[i]-b.positions[j]
                self.assertAlmostEqual(float(np.linalg.norm(delta)),length,delta=2e-12)
                self.assertLess(abs(float(delta@(b.velocities[i]-b.velocities[j]))),2e-9)
        for middle in (0,17,49):
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'bath.npz'
                save_checkpoint(path,frames[middle])
                actual = list(restart(path,steps=50-middle,pressure=True))
            self.assertEqual(len(actual),51-middle)
            for a,b in zip(actual,frames[middle:]):
                for name in ('positions','velocities','forces','constraint_forces'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()
