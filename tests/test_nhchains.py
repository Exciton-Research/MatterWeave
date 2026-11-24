from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

try:
    import numpy as np
except ImportError:
    np = None

from unittest import skipUnless
from matterweave import IsotropicNPT, NoseHoover


class Settings(TestCase):
    def test_settings_validation(self):
        for field in ("tchain", "pchain", "tloop", "ploop"):
            for value in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    IsotropicNPT(1., 1., .1, .5, **{field: value})
        for kwargs in ({"tdamp": 0}, {"tchain": True}, {"temperature": float("nan")},
                       {"final_temperature": 2.}, {"ramp_steps": 10}):
            with self.assertRaises(ValueError):
                NoseHoover(**dict(dict(temperature=1., tdamp=.1), **kwargs))


@skipUnless(np is not None, "requires arrays extra")
class Dynamics(TestCase):
    def test_exact_restart_with_chains_and_ramps(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint, restart
        rng = np.random.default_rng(42)
        x, v = rng.random((8, 3)), rng.normal(size=(8, 3))
        for mode in ("nvt", "npt"):
            for loops in (1, 3):
                config = (NoseHoover(1., .1, tchain=3, tloop=loops, final_temperature=1.5, ramp_steps=20)
                          if mode == "nvt" else
                          IsotropicNPT(1., .5, .1, .5, tchain=3, pchain=4, tloop=loops, ploop=loops,
                                       final_temperature=1.5, final_pressure=.6, ramp_steps=20))
                frames = list(periodic_md(x, v, (3.,)*3, steps=35, **{mode: config}))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/"state.npz"
                    for step in (0, 13, 20, 27):
                        save_checkpoint(path, frames[step])
                        actual = list(restart(path, steps=35-step))
                        for a, b in zip(actual, frames[step:], strict=True):
                            np.testing.assert_array_equal(a.positions, b.positions)
                            np.testing.assert_array_equal(a.velocities, b.velocities)
                            np.testing.assert_array_equal(a.settings.box, b.settings.box)
                            self.assertEqual(a.chain_state, b.chain_state)
                            self.assertEqual(getattr(a.settings, mode), config)

    def test_nvt_force_free_motion_and_mutual_exclusion(self):
        from matterweave.array_md import periodic_md
        config = NoseHoover(1., .1)
        # Exactly target kinetic energy gives a stationary one-link thermostat.
        x = np.zeros((2, 3))
        v = np.ones((2, 3))
        frames = list(periodic_md(x, v, (4.,)*3, nvt=NoseHoover(1., .1, tchain=1), steps=20))
        np.testing.assert_allclose(frames[-1].positions, x+.04*v, atol=1e-15)
        np.testing.assert_array_equal(frames[-1].velocities, v)
        for kwargs in (dict(npt=IsotropicNPT(1., 1., .1, .5)),):
            with self.assertRaises(ValueError):
                next(periodic_md(x, v, (4.,)*3, nvt=config, **kwargs))
