"""Independent analytic and gauge controls for the exploratory EAM split."""

from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from benchmarks.copper_mechanism import split_regular
    from benchmarks.copper_ensemble_curvature import FrozenShear
    from matterweave import Cell, EAM


@skipUnless(np is not None, 'requires arrays extra')
class CopperMechanism(TestCase):
    @staticmethod
    def example():
        grid = np.arange(31)*.1
        model = EAM(('X',), (tuple((np.arange(101)*.1)**2),),
            (tuple((3-grid)**2),), ((0.,)*31,), .1, .1, 3., array_backend='numpy')
        x = np.array(((0., 0., 0.), (1.3, .7, .2)))
        return FrozenShear(model, x, Cell((8.,)*3)), x[0]-x[1]

    def test_independent_two_atom_polynomial_and_affine_difference(self):
        frozen, delta = self.example(); r = np.linalg.norm(delta); u = 3-r
        rp = delta[0]*delta[1]/r; rpp = delta[1]**2/r-(delta[0]*delta[1])**2/r**3
        split = split_regular(frozen)
        self.assertAlmostEqual(split['nonlinear_density'], 16*u*u*rp*rp, places=10)
        self.assertAlmostEqual(split['remaining_regular'], 8*u*u*rp*rp-8*u**3*rpp, places=10)
        h = 1e-4
        def energy(gamma):
            d = delta.copy(); d[0] += gamma*d[1]
            return 2*(3-np.linalg.norm(d))**4
        self.assertAlmostEqual(sum(split.values()), (energy(h)-2*energy(0)+energy(-h))/h**2, delta=3e-6)

    def test_transfer_and_density_normalization_preserve_both_groups(self):
        frozen, _ = self.example(); baseline = split_regular(frozen)
        for transfer in (-.7, 0., .7):
            for scale in (.25, 1., 4.):
                changed = split_regular(frozen, transfer, scale)
                for key in baseline:
                    self.assertAlmostEqual(changed[key], baseline[key], places=11)
        for transfer, scale in ((float('nan'), 1.), (0., 0.), (0., float('inf'))):
            with self.assertRaises(ValueError):
                split_regular(frozen, transfer, scale)
