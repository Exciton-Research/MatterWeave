import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import CustomIntegrator, IsotropicNPT, LennardJones, SpecialBonds

velocity_verlet = runpy.run_path(
    str(Path(__file__).resolve().parents[1]/"examples"/"custom_integrator.py"))["velocity_verlet"]

try:
    import numpy as np
except ImportError:
    np = None


@skipUnless(np is not None, "requires arrays extra")
class CustomIntegration(TestCase):
    def test_matches_builtin_and_preserves_snapshots(self):
        from matterweave.array_md import periodic_lj
        args = dict(masses=[1., 2.], dt=.003, steps=50, pressure=True,
                    model=LennardJones(cutoff=2.5, skin=.3))
        initial = ([[1., 0., 0.], [2.2, 0., 0.]], [[.1, 0., 0.], [-.1, 0., 0.]], (8.,)*3)
        expected = list(periodic_lj(*initial, **args))
        frames = list(periodic_lj(*initial, **args, integrator=velocity_verlet()))
        for a, b in zip(frames, expected, strict=True):
            np.testing.assert_array_equal(a.positions, b.positions)
            np.testing.assert_array_equal(a.velocities, b.velocities)
            self.assertEqual(a.pressure_tensor, b.pressure_tensor)
            self.assertEqual(json.loads(a.integrator_state)["completed_steps"], a.step)
        self.assertFalse(frames[0].positions.flags.writeable)

    def test_stateful_restart_and_reuse(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint, restart
        def initial(c, state):
            self.assertEqual(c.step, state["count"]+1)
            self.assertEqual(c.masses.shape, (2, 1))
            for array in (c.positions, c.velocities, c.forces, c.masses, c.box):
                self.assertFalse(array.flags.writeable)
            state["count"] += 1
            v = c.velocities + c.dt*c.forces/c.masses + state["count"]*.0001
            return c.positions+c.dt*v, v, state
        def final(c, state):
            return c.velocities, state
        integrator = CustomIntegrator("stateful-euler-v1", initial, final, {"count": 0})
        model = LennardJones(special_bonds=SpecialBonds([(0, 1)], (.5, 1., 1.)))
        args = dict(integrator=integrator, model=model, types=[1, 2], steps=20)
        initial_state = ([[1., 0., 0.], [2.2, 0., 0.]], [[0., 0., 0.]]*2, (8.,)*3)
        frames = list(periodic_md(*initial_state, **args))
        np.testing.assert_array_equal(list(periodic_md(*initial_state, **args))[-1].positions,
                                      frames[-1].positions)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.npz"
            save_checkpoint(path, frames[7])
            for a, b in zip(restart(path, steps=13, integrator=integrator), frames[7:], strict=True):
                np.testing.assert_array_equal(a.positions, b.positions)
                np.testing.assert_array_equal(a.velocities, b.velocities)
                self.assertEqual(a.integrator_state, b.integrator_state)
                self.assertEqual(a.settings.model, model)
            with self.assertRaisesRegex(ValueError, "requires custom integrator"):
                restart(path, steps=1)
            with self.assertRaisesRegex(ValueError, "requires custom integrator"):
                restart(path, steps=1, integrator=velocity_verlet())

    def test_invalid_hook_outputs_leave_checkpoint_usable(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint, restart
        def initial(c, state):
            return c.positions, c.velocities, state
        def final(c, state):
            return c.velocities*np.nan, state
        bad = CustomIntegrator("failing-v1", initial, final)
        frames = periodic_md([[0., 0., 0.]], [[1., 0., 0.]], (8.,)*3,
                             integrator=bad, steps=1)
        first = next(frames)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"saved.npz"
            save_checkpoint(path, first)
            with self.assertRaisesRegex(ValueError, "finite N by 3"):
                next(frames)
            restored = next(restart(path, steps=0, integrator=bad))
            np.testing.assert_array_equal(restored.velocities, first.velocities)
        for value in ([1., 2., 3.], [[1j, 0., 0.]]):
            hook = CustomIntegrator("invalid", lambda c, s: (value, c.velocities, s), final)
            with self.assertRaisesRegex(ValueError, "finite N by 3"):
                list(periodic_md([[0., 0., 0.]], [[1., 0., 0.]], (8.,)*3, integrator=hook))

    def test_exclusive_integration_and_legacy_checkpoint(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        args = ([[0., 0., 0.]], [[1., 0., 0.]], (8.,)*3)
        with self.assertRaisesRegex(ValueError, "exclusive control"):
            next(periodic_md(*args, npt=IsotropicNPT(1., 1., 1., 1.), integrator=velocity_verlet()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"legacy.npz"
            save_checkpoint(path, next(periodic_md(*args)))
            with self.assertRaisesRegex(ValueError, "does not use"):
                restart(path, steps=1, integrator=velocity_verlet())


class IntegratorSettings(TestCase):
    def test_invalid_settings(self):
        for name, first, last, state in (("", print, print, None), ("a", None, print, None),
                                        ("a", print, print, float("nan"))):
            with self.assertRaises(ValueError):
                CustomIntegrator(name, first, last, state)
