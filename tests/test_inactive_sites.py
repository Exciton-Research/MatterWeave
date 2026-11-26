"""Zero pair coefficients omit work without omitting other particle forces."""

from unittest import TestCase,skipUnless

from matterweave import Cell,LennardJones,LennardJonesMixture,SpecialBonds,State,velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


@skipUnless(np is not None,'requires arrays extra')
class InactiveSites(TestCase):
    def test_mixture_zero_sites_agree_with_scalar_and_threaded_forces(self):
        from matterweave.array_md import periodic_md
        x = np.array([(1.3*i,1.3*j,1.3*k) for i in range(4) for j in range(4) for k in range(4)])
        labels = np.where(np.arange(len(x))%3,7,1)
        velocity = np.random.default_rng(42).normal(0,.1,x.shape)
        special = SpecialBonds([(0,3),(3,6)],[0,.5,1])
        model = LennardJonesMixture([(1,1,.7,1,2.5),(7,7,0.,1,2.5)],skin=.3,special_bonds=special)
        state = State(range(len(x)),[1.]*len(x),x,velocity,Cell([8]*3),types=labels)
        expected = list(velocity_verlet(state,[model],.001,6,virial=True))
        for workers in (1,4):
            actual = list(periodic_md(x,velocity,state.cell,types=labels,model=model,dt=.001,steps=6,
                                      workers=workers,pressure=True))
            self.assertEqual(len(actual),len(expected))
            for frame,(reference,evaluation) in zip(actual,expected):
                np.testing.assert_allclose(frame.positions,reference.positions,rtol=0,atol=1e-14)
                np.testing.assert_allclose(frame.forces,evaluation.forces,rtol=0,atol=1e-13)
                np.testing.assert_array_equal(frame.forces[labels==7],0.)
                self.assertAlmostEqual(frame.potential_energy,evaluation.energy,delta=1e-13)

    def test_nonzero_cross_interaction_with_zero_diagonals_is_retained(self):
        from matterweave.array_md import periodic_md
        x,v = [[1,1,1],[2.4,1,1]],[[0,0,0]]*2
        mixture = LennardJonesMixture([(1,1,0.,1,2.5),(2,2,0.,1,2.5),(1,2,.4,1,2.5)])
        for workers in (1,4):
            actual = next(periodic_md(x,v,[8]*3,types=[1,2],model=mixture,workers=workers,steps=0))
            expected = next(periodic_md(x,v,[8]*3,model=LennardJones(epsilon=.4),workers=workers,steps=0))
            np.testing.assert_array_equal(actual.forces,expected.forces)
            self.assertEqual(actual.potential_energy,expected.potential_energy)

    def test_other_forces_survive_an_empty_pair_model(self):
        from matterweave.array_md import periodic_md
        def external(x,box):
            return -float(np.sum(x[:,0])),np.tile([1.,0.,0.],(len(x),1))
        for workers in (1,4):
            frames = list(periodic_md(np.zeros((12,3)),np.zeros((12,3)),[8]*3,
                model=LennardJones(epsilon=0.,skin=.1),workers=workers,steps=5,dt=.01,
                extra_potentials={'constant':external}))
            for frame in frames:
                np.testing.assert_array_equal(frame.forces,np.tile([1.,0.,0.],(12,1)))
                np.testing.assert_allclose(frame.positions[:,0],.5*(frame.step*.01)**2,atol=1e-18)
