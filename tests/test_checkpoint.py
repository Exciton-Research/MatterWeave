from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from matterweave import HarmonicBonds, LennardJones


@skipUnless(np is not None, "requires arrays extra")
class Checkpoints(TestCase):
    def test_restart_through_rebuilds_and_periodic_boundary(self):
        from matterweave.array_md import periodic_lj
        from matterweave.checkpoint import restart, save_checkpoint

        x = [(5.99, 0., 0.), (1.15, 0., 0.), (2.4, .1, 0.), (3.9, .3, .1)]
        v = [(0.9, 0., 0.), (.12, 0., 0.), (0., -.2, 0.), (-.4, .1, 0.)]
        model = LennardJones(epsilon=.8, sigma=.98, cutoff=2.75, skin=.02)
        with TemporaryDirectory() as directory:
            for bonds in (None, HarmonicBonds(((0, 1), (1, 2)), 13., 1.14)):
                with self.subTest(bonded=bonds is not None):
                    frames = list(periodic_lj(x, v, (6., 7., 8.), masses=(1., 2., 1.5, .7),
                                              model=model, dt=.003, workers=2, steps=30, bonds=bonds))
                    self.assertGreater(sum(f.neighbors_rebuilt for f in frames), 2)
                    self.assertGreater(frames[-1].positions[0, 0], 6.)
                    path = Path(directory) / "snapshot.npz"
                    split = next(i for i in range(10, 20) if not frames[i].neighbors_rebuilt)
                    save_checkpoint(path, frames[split])
                    continued = restart(path, steps=30-split, workers=2)
                    for expected, actual in zip(frames[split:], continued, strict=True):
                        self.assertEqual(actual.step, expected.step)
                        for field in ("positions", "velocities", "forces"):
                            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
                        self.assertEqual(actual.potential_energy, expected.potential_energy)
                        self.assertEqual(actual.kinetic_energy, expected.kinetic_energy)

    def test_failed_write_preserves_checkpoint(self):
        from matterweave.array_md import periodic_lj
        from matterweave.checkpoint import restart, save_checkpoint

        frames = list(periodic_lj([[0., 0., 0.]], [[1., 0., 0.]], (8.,)*3, steps=1))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state"
            save_checkpoint(path, frames[0])
            with patch("matterweave.checkpoint.os.replace", side_effect=OSError("disk failure")):
                with self.assertRaises(OSError):
                    save_checkpoint(path, frames[1])
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(next(restart(path, steps=0)).step, 0)
            save_checkpoint(path, frames[1])
            self.assertEqual(next(restart(path, steps=0)).step, 1)

    def test_unknown_version(self):
        from matterweave.checkpoint import restart

        with TemporaryDirectory() as directory:
            path = Path(directory) / "new.npz"
            np.savez(path, metadata='{"version":99}')
            with self.assertRaisesRegex(ValueError, "version"):
                restart(path, steps=0)
