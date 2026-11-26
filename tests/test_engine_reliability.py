"""Invalid states must not be published as completed simulation steps."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Evaluation, State, evaluate, velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


class SerialSafety(TestCase):
    def test_total_energy_overflow(self):
        state = State([0], [1.], [[0., 0., 0.]], [[1.3e154, 0., 0.]])
        class Offset:
            def evaluate(self, state):
                return Evaluation(1e308, ((0., 0., 0.),))
        with self.assertRaisesRegex(ValueError, "total energy"):
            next(velocity_verlet(state, [Offset()], .01, 0))
    def test_composed_energy_and_force_overflow(self):
        state = State([0], [1.], [[0., 0., 0.]], [[0., 0., 0.]])
        class Large:
            def evaluate(self, state):
                return Evaluation(1e308, ((1e308, 0., 0.),))
        with self.assertRaises(ValueError):
            evaluate(state, [Large(), Large()])
        with self.assertRaisesRegex(ValueError, "kinetic"):
            next(velocity_verlet(replace(state, velocities=((1e308, 0., 0.),)), [], .01, 0))


@skipUnless(np is not None, "requires arrays extra")
class ArraySafety(TestCase):
    def test_total_energy_overflow(self):
        from matterweave.array_md import periodic_md
        with self.assertRaisesRegex(ValueError, "total energy"):
            next(periodic_md([[0.,0.,0.]], [[1.3e154,0.,0.]], (8.,)*3, steps=0,
                             extra_potentials={'offset': lambda x, box: (1e308, np.zeros_like(x))}))
    def test_failed_drift_preserves_checkpoint(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        frames = periodic_md([[1e308, 0., 0.]], [[1., 0., 0.]], (8.,)*3, dt=1e308, steps=1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.npz"
            frame = next(frames)
            save_checkpoint(path, frame)
            before = path.read_bytes()
            with np.errstate(over="ignore"), self.assertRaisesRegex(ValueError, "nonfinite"):
                next(frames)
            with self.assertRaises(ValueError):
                save_checkpoint(path, replace(frame, positions=np.array([[float('inf'), 0., 0.]])))
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(next(restart(path, steps=0)).step, 0)

    def test_malformed_checkpoint_metadata(self):
        from matterweave.checkpoint import restart
        valid = dict(version=1, step=0, dt=.01, bonds=None, model={})
        cases = [[], None, 1, {}, dict(valid, version=True), dict(valid, step=True),
                 dict(valid, step=-1), dict(valid, dt=float('nan')), dict(valid, model=[]),
                 dict(valid, extra_potentials=[[]]), dict(valid, extra_potentials=['a', 'a']), valid]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.npz"
            for metadata in cases:
                np.savez(path, metadata=json.dumps(metadata))
                with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                    restart(path, steps=0)
