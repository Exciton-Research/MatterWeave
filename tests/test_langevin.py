from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, Langevin, LennardJones, State, kinetic_temperature, velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


class LangevinDynamics(TestCase):
    def test_measured_temperature(self):
        state = State((0, 1), (1., 4.), ((0.,)*3,)*2, ((2., 0., 0.), (-.5, 0., 0.)))
        self.assertAlmostEqual(kinetic_temperature(state), 5/6)
        self.assertAlmostEqual(kinetic_temperature(state, extra_dof=3), 5/3)
        self.assertEqual(kinetic_temperature(state, extra_dof=6), 0.)
        with self.assertRaises(ValueError):
            kinetic_temperature(state, extra_dof=7)

    def test_free_particle_drag_and_group_identity(self):
        dt, damp = .01, .1
        state = State((42, 7), (1., 4.), ((0.,)*3, (0.,)*3), ((1., 0., 0.), (2., 0., 0.)))
        bath = Langevin(0, damp, 21, particles=[7])
        h = dt/damp
        for current, result in velocity_verlet(state, [], dt, 20, thermostat=bath):
            n = current.step
            self.assertEqual(result.energy, 0.)
            self.assertAlmostEqual(current.positions[0][0], dt*n)
            self.assertEqual(result.forces[0], (0.,)*3)
            if n:
                # The first half kick uses the initial full-step velocity.
                mid = 2*(1-h/2)*(1-h)**(n-1)
                self.assertAlmostEqual(current.positions[1][0], dt*2*(1-h/2)*(1-(1-h)**n)/h)
                self.assertAlmostEqual(current.velocities[1][0], (1-h/2)*mid)
                self.assertAlmostEqual(result.forces[1][0], -4*mid/damp)

    def test_ramp_and_seeded_random_force(self):
        bath = Langevin(1., .1, 19, final_temperature=4., ramp_steps=10)
        self.assertEqual([bath.target(n) for n in (0, 5, 10, 20)], [1., 2.5, 4., 4.])
        state = State((0, 1), (1., 4.), ((0.,)*3,)*2, ((0.,)*3,)*2)
        def initial(config, initial_state=state):
            return next(velocity_verlet(initial_state, [], .01, 0, thermostat=config))[1].forces
        forces = initial(bath)
        self.assertEqual(forces, initial(bath))
        self.assertNotEqual(forces, initial(replace(bath, seed=20)))
        doubled = initial(replace(bath, temperature=4.))
        heavy = initial(bath, replace(state, masses=(4., 16.)))
        for row, warm, massive in zip(forces, doubled, heavy):
            for f, g, h in zip(row, warm, massive):
                self.assertAlmostEqual(2*f, g)
                self.assertAlmostEqual(2*f, h)
        zeroed = initial(replace(bath, zero=True))
        for axis in zip(*zeroed):
            self.assertAlmostEqual(sum(axis), 0.)

    def test_invalid_baths(self):
        for params in ({"temperature": -1}, {"damp": 0}, {"seed": True}, {"zero": "yes"},
                       {"final_temperature": 0}, {"ramp_steps": 3}, {"particles": []},
                       {"particles": [1, 1]}, {"temperature": float("nan")}):
            with self.assertRaises(ValueError):
                Langevin(**{"temperature": 1., "damp": .1, "seed": 42, **params})
        state = State((1,), (1.,), ((0.,)*3,), ((0.,)*3,))
        with self.assertRaisesRegex(ValueError, "unknown Langevin particle"):
            next(velocity_verlet(state, [], .01, 0, thermostat=Langevin(1., .1, 3, particles=[8])))

    @skipUnless(np is not None, "requires arrays extra")
    def test_backend_agreement_and_checkpoint_during_ramp(self):
        from matterweave.array_md import periodic_lj
        from matterweave.checkpoint import save_checkpoint, restart

        state = State((0, 1, 2), (1., 2., 4.), ((7.99, 0., 0.), (1.2, 0., 0.), (2.5, .2, 0.)),
                      ((.8, 0., 0.), (.1, 0., 0.), (0., 0., 0.)), Cell((8.,)*3))
        bath = Langevin(.5, .2, 42, final_temperature=1.5, ramp_steps=15, particles=(2, 0), zero=True)
        model = LennardJones(skin=.02)
        direct = list(velocity_verlet(state, [model], .003, 30, thermostat=bath))
        for workers in (1, 2):
            frames = list(periodic_lj(state.positions, state.velocities, state.cell.lengths,
                                      masses=state.masses, model=model, steps=30, dt=.003,
                                      workers=workers, thermostat=bath))
            for frame, (expected, result) in zip(frames, direct, strict=True):
                np.testing.assert_allclose(frame.positions, expected.positions, rtol=0, atol=1e-13)
                np.testing.assert_allclose(frame.forces, result.forces, rtol=0, atol=2e-12)
                np.testing.assert_allclose(frame.velocities, expected.velocities, rtol=0, atol=1e-13)
                self.assertAlmostEqual(frame.potential_energy, result.energy)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"bath.npz"
                for split in (0, 7, 20):
                    save_checkpoint(path, frames[split])
                    resumed = restart(path, steps=30-split, workers=workers)
                    for actual, expected in zip(resumed, frames[split:], strict=True):
                        self.assertEqual(actual.settings.thermostat, bath)
                        for field in ("positions", "velocities", "forces"):
                            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
