"""Conserved velocity degrees of freedom affect thermostat work and restarts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import IsotropicNPT, Langevin, NoseHoover

try:
    import numpy as np
except ImportError:
    np = None


class Settings(TestCase):
    def test_prescribed_exclusions_are_nonnegative_integers(self):
        for control in (lambda n: NoseHoover(1., .1, extra_dof=n),
                        lambda n: Langevin(1., .1, 31, extra_dof=n),
                        lambda n: IsotropicNPT(1., 0., .1, 1., extra_dof=n)):
            for value in (-1, True, 1.5, float('nan')):
                with self.assertRaises(ValueError):
                    control(value)


@skipUnless(np is not None, 'requires arrays extra')
class Motion(TestCase):
    def test_zero_momentum_target_is_stationary_with_three_exclusions(self):
        from matterweave.array_md import periodic_md
        x = np.zeros((2, 3))
        v = np.array(((-1., -1., -1.), (1., 1., 1.)))/np.sqrt(2.)
        frames = list(periodic_md(x, v, (4.,)*3, nvt=NoseHoover(1., .1, tchain=1, extra_dof=3), steps=30))
        np.testing.assert_allclose(frames[-1].velocities, v, atol=2e-15)
        np.testing.assert_allclose(frames[-1].positions, x+.06*v, atol=2e-15)
        self.assertEqual(frames[-1].removed_dof, 3)
        wrong = list(periodic_md(x, v, (4.,)*3, nvt=NoseHoover(1., .1, tchain=1), steps=30))
        self.assertGreater(wrong[-1].kinetic_energy, frames[-1].kinetic_energy)

    def test_exclusions_are_preserved_by_checkpoint_and_change_motion(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        rng = np.random.default_rng(9301)
        x, v = rng.uniform(0, 2, (5, 3)), rng.normal(size=(5, 3))
        v -= v.mean(axis=0)
        for mode, control in (('nvt', NoseHoover(1., .2, extra_dof=3)),
                              ('npt', IsotropicNPT(1., .1, .2, 2., tchain=3, pchain=3, extra_dof=3)),
                              ('thermostat', Langevin(1., .2, 415, zero=True, extra_dof=3))):
            frames = list(periodic_md(x, v, (5.,)*3, steps=40, **{mode: control}))
            with TemporaryDirectory() as directory:
                path = Path(directory)/'phase.npz'
                save_checkpoint(path, frames[17])
                repeated = list(restart(path, steps=23))
            for actual, expected in zip(repeated, frames[17:], strict=True):
                np.testing.assert_array_equal(actual.positions, expected.positions)
                np.testing.assert_array_equal(actual.velocities, expected.velocities)
                self.assertEqual(actual.chain_state, expected.chain_state)
                self.assertEqual(actual.removed_dof, 3)
                self.assertEqual(getattr(actual.settings, mode).extra_dof, 3)

    def test_nonpositive_remaining_dof_is_rejected(self):
        from matterweave.array_md import periodic_md
        for mode, control in (('nvt', NoseHoover(1., .1, extra_dof=3)),
                              ('npt', IsotropicNPT(1., 0., .1, 1., extra_dof=3)),
                              ('thermostat', Langevin(1., .1, 31, extra_dof=3))):
            with self.assertRaisesRegex(ValueError, 'degrees of freedom'):
                next(periodic_md([[0., 0., 0.]], [[0., 0., 0.]], (4.,)*3, **{mode: control}))

    def test_langevin_declaration_changes_reporting_and_preserves_forces(self):
        from matterweave.array_md import periodic_md
        from matterweave import State
        from matterweave.core import kinetic_temperature
        x = np.zeros((4, 3)); v = np.zeros_like(x)
        from dataclasses import replace
        bath = Langevin(1., .1, 34, zero=True)
        a = list(periodic_md(x, v, (4.,)*3, thermostat=bath, steps=30))
        b = list(periodic_md(x, v, (4.,)*3, thermostat=replace(bath, extra_dof=3), steps=30))
        np.testing.assert_array_equal(a[-1].velocities, b[-1].velocities)
        np.testing.assert_allclose(b[-1].velocities.sum(axis=0), 0., atol=1e-14)
        self.assertEqual(b[-1].removed_dof, 3)
        state = State(range(4), (1.,)*4, b[-1].positions, b[-1].velocities, removed_dof=b[-1].removed_dof)
        self.assertAlmostEqual(kinetic_temperature(state), 2*b[-1].kinetic_energy/9)
        from matterweave import velocity_verlet
        original = State(range(4), (1.,)*4, x, v)
        states = list(velocity_verlet(original, (), .002, 30, thermostat=replace(bath, extra_dof=3)))
        continued = list(velocity_verlet(states[-1][0], (), .002, 1, thermostat=replace(bath, extra_dof=3)))
        self.assertEqual(states[-1][0].removed_dof, 3)
        self.assertEqual(continued[-1][0].removed_dof, 3)
        self.assertAlmostEqual(kinetic_temperature(states[-1][0]), kinetic_temperature(state), places=12)

    def test_finite_particle_exclusions_reach_temperature_reporting(self):
        from matterweave.array_md import periodic_md
        x = np.zeros((2, 3)); v = np.array(((-1.,)*3, (1.,)*3))*np.sqrt(1.5)
        for shape in (dict(radii=(.2, .2), angular_velocities=np.zeros_like(x)),
                      dict(semiaxes=((.2, .3, .4),)*2, angular_momenta=np.zeros_like(x))):
            frames = list(periodic_md(x, v, (4.,)*3, nvt=NoseHoover(1., .1, tchain=1, extra_dof=3), steps=10, **shape))
            np.testing.assert_allclose(frames[-1].velocities, v, atol=2e-14)
            self.assertEqual(frames[-1].removed_dof, 3)

    def test_bond_constraint_and_momentum_exclusions_add_and_restart(self):
        from matterweave import Rattle
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint, restart
        x = np.array(((0., 0., 0.), (1., 0., 0.), (2., 0., 0.)))
        v = np.array(((1., 0., 0.), (1., 0., 0.), (-2., 0., 0.)))*np.sqrt(5/6)
        frames = list(periodic_md(x, v, (6.,)*3, nvt=NoseHoover(1., .1, tchain=1, extra_dof=3),
                                  constraints=Rattle(((0, 1, 1.),)), steps=20))
        self.assertEqual(frames[-1].removed_dof, 4)
        np.testing.assert_allclose(frames[-1].velocities, v, atol=2e-12)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'phase.npz'; save_checkpoint(path, frames[9])
            actual = list(restart(path, steps=11))
        for a, b in zip(actual, frames[9:], strict=True):
            np.testing.assert_array_equal(a.velocities, b.velocities)
            self.assertEqual(a.removed_dof, 4)
