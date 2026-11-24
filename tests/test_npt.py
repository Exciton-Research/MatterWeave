from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import IsotropicNPT, Langevin, LennardJones, LennardJonesMixture, SpecialBonds
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


class Settings(TestCase):
    def test_invalid_npt_parameters(self):
        for params in ((0., 1., .1, .5), (1., float("inf"), .1, .5),
                       (True, 1., .1, .5), (1., 1., -.1, .5), (1., 1., .1, 0)):
            with self.assertRaises(ValueError):
                IsotropicNPT(*params)

    def test_linear_ramp_targets_and_validation(self):
        heating = IsotropicNPT(1., 2., .1, .5, final_temperature=3., ramp_steps=100)
        self.assertEqual(heating.targets(0), (1., 2.))
        self.assertEqual(heating.targets(25), (1.5, 2.))
        self.assertEqual(heating.targets(100), (3., 2.))
        self.assertEqual(heating.targets(101), (3., 2.))
        cooling = replace(heating, final_temperature=.5, final_pressure=-2.)
        self.assertEqual(cooling.targets(50), (.75, 0.))
        pressure = IsotropicNPT(1., 2., .1, .5, final_pressure=4., ramp_steps=100)
        self.assertEqual(pressure.targets(50), (1., 3.))
        for params in ({"ramp_steps": 10}, {"final_pressure": 2.},
                       {"final_temperature": 0., "ramp_steps": 10},
                       {"final_pressure": float("nan"), "ramp_steps": 10},
                       {"final_pressure": 2., "ramp_steps": True},
                       {"final_pressure": 2., "ramp_steps": 0}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                IsotropicNPT(1., 1., .1, .5, **params)
        for step in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                heating.targets(step)


@skipUnless(np is not None, "requires arrays extra")
class Ensemble(TestCase):
    def test_immutable_box_and_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint

        run = read_run(Path(__file__).resolve().parents[1]/"examples"/"weighted-chain.json")
        bonds, _ = run.potentials
        state = run.state
        settings = IsotropicNPT(1.3, .03, .2, 1.5)
        model = LennardJonesMixture([(1,1,1.,1.,2.5), (2,2,.8,.95,2.3)],
                                    skin=.2, special_bonds=SpecialBonds(bonds.bonds, (0,0,.5)))
        for workers in (1, 2):
            args = dict(model=model, bonds=bonds, npt=settings, workers=workers,
                        types=[1, 2, 1, 2], masses=[1, 2, 1, 2], steps=80)
            frames = list(periodic_md(state.positions, state.velocities, (8., 7., 6.), **args))
            self.assertFalse(frames[0].settings.box.flags.writeable)
            np.testing.assert_array_equal(frames[0].settings.box, [8., 7., 6.])
            ratio = frames[-1].settings.box/frames[0].settings.box
            self.assertNotEqual(ratio[0], 1.)
            np.testing.assert_allclose(ratio, ratio[0], atol=1e-14)
            for i in (0, 31):
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/"restart.npz"
                    save_checkpoint(path, frames[i])
                    for a, b in zip(restart(path, steps=80-i, workers=workers, pressure=True),
                                    frames[i:], strict=True):
                        np.testing.assert_array_equal(a.settings.box, b.settings.box)
                        np.testing.assert_array_equal(a.positions, b.positions)
                        np.testing.assert_array_equal(a.velocities, b.velocities)
                        np.testing.assert_array_equal(a.forces, b.forces)
                        self.assertEqual(a.potential_energy, b.potential_energy)
                        self.assertEqual(a.settings.model, model)
                        self.assertEqual(a.npt_rates, b.npt_rates)
                        self.assertIsNotNone(a.pressure_tensor)

    def test_ramps_restart_before_during_and_after_schedule(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint, restart
        ensemble = IsotropicNPT(1., .03, .2, .7, final_temperature=.8,
                                final_pressure=.05, ramp_steps=30)
        x = [[1., 0., 0.], [2.2, 0., 0.]]
        v = [[.1, .8, .3], [-.1, -.8, -.3]]
        args = dict(npt=ensemble, dt=.002, steps=50, model=LennardJones(), masses=[1., 2.])
        frames = list(periodic_md(x, v, (8.,)*3, **args))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"ramp.npz"
            for step in (0, 13, 30, 40):
                save_checkpoint(path, frames[step])
                for actual, expected in zip(restart(path, steps=50-step), frames[step:], strict=True):
                    np.testing.assert_array_equal(actual.positions, expected.positions)
                    np.testing.assert_array_equal(actual.velocities, expected.velocities)
                    np.testing.assert_array_equal(actual.settings.box, expected.settings.box)
                    self.assertEqual(actual.npt_rates, expected.npt_rates)
                    self.assertEqual(actual.settings.npt, ensemble)
        constant = replace(ensemble, final_temperature=None, final_pressure=None, ramp_steps=None)
        flat = replace(constant, final_temperature=constant.temperature,
                       final_pressure=constant.pressure, ramp_steps=1)
        a = list(periodic_md(x, v, (8.,)*3, **{**args, "npt": constant}))
        b = list(periodic_md(x, v, (8.,)*3, **{**args, "npt": flat}))
        np.testing.assert_array_equal(a[-1].positions, b[-1].positions)
        self.assertEqual(a[-1].npt_rates, b[-1].npt_rates)

    def test_box_contraction_updates_cached_neighbors(self):
        from matterweave.array_md import periodic_md
        x = [(0., 0., 0.), (7.85, 0., 0.)]  # Initial minimum distance 2.15.
        model = LennardJones(sigma=.6, cutoff=2., skin=.1)
        args = dict(npt=IsotropicNPT(1., .1, 10., 10.), dt=.01, steps=15,
                    _npt_rates=(0., -1., 0.))
        def simulate(model):
            return list(periodic_md(x, np.zeros((2, 3)), (10.,)*3, model=model, **args))
        frames = simulate(model)
        self.assertEqual(frames[0].potential_energy, 0.)
        self.assertLess(frames[-1].potential_energy, 0.)
        for f, ref in zip(frames, simulate(replace(model, skin=0)), strict=True):
            np.testing.assert_array_equal(f.forces, ref.forces)
            np.testing.assert_array_equal(f.settings.box, ref.settings.box)

    def test_reversibility_and_box_dependent_custom_virial(self):
        from matterweave.array_md import periodic_md
        ensemble = IsotropicNPT(1.2, .3, .2, .7)
        x = np.array([[.3, .4, .1], [2., 1., 1.]])
        v = np.array([[.1, 1., .7], [-.4, .1, -1.]])
        box = np.array([4., 3., 2.])
        def field(x, box):
            volume = np.prod(box)
            # U = 0.25 V supplies isotropic pressure -0.25.
            return .25*volume, np.zeros_like(x), np.array([-1,-1,-1,0,0,0])*.25*volume
        args = dict(npt=ensemble, dt=.002, steps=50, extra_potentials={"volume-energy": field})
        last = list(periodic_md(x, v, box, **args))[-1]
        rev = list(periodic_md(last.positions, -last.velocities, last.settings.box,
                               _npt_rates=[-r for r in last.npt_rates], **args))[-1]
        np.testing.assert_allclose(rev.settings.box, box, atol=3e-13, rtol=0)
        np.testing.assert_allclose(rev.positions, x, atol=3e-13, rtol=0)
        np.testing.assert_allclose(rev.velocities, -v, atol=3e-13, rtol=0)

    def test_npt_rejects_incompatible_settings_and_box(self):
        from matterweave.array_md import periodic_md
        args = ([(0.,)*3], [(1.,)*3], (4.,)*3)
        opts = dict(npt=IsotropicNPT(1., .1, 1., 1.))
        with self.assertRaisesRegex(ValueError, "Langevin"):
            next(periodic_md(*args, thermostat=Langevin(1., .1, 7), **opts))
        with self.assertRaisesRegex(ValueError, "virial components"):
            next(periodic_md(*args, extra_potentials={"x": lambda x, b: (0., np.zeros_like(x))}, **opts))
        with self.assertRaisesRegex(ValueError, "contracted"):
            list(periodic_md(*args, model=LennardJones(cutoff=2.), _npt_rates=(0., -1., 0.), **opts))
