from dataclasses import replace
from math import dist
from unittest import TestCase

from matterweave import Cell, Evaluation, LennardJones, MinimizationSettings, State, evaluate, minimize


class Minimization(TestCase):
    def setUp(self):
        self.state = State((2, 9), (3., 1.), ((7.8, 0., 0.), (.72, 0., 0.)),
                           ((.2, .1, 0.), (0., -.2, 0.)), Cell((8.,)*3), step=12, types=(2, 1))
        self.terms = [LennardJones(skin=.2)]

    def test_periodic_pair_energy_and_invariants(self):
        result = minimize(self.state, self.terms, MinimizationSettings(ftol=1e-8))
        self.assertTrue(result.converged)
        self.assertEqual(result.reason, "force tolerance")
        self.assertLessEqual(result.force_norm, 1e-8)
        r = dist(result.state.displacement(0, 1), (0.,)*3)
        self.assertAlmostEqual(r, 2**(1/6), places=8)
        qc = 2.5**-6
        self.assertAlmostEqual(result.evaluation.energy, -1-4*qc*(qc-1), places=14)
        self.assertEqual(replace(result.state, positions=self.state.positions), self.state)
        self.assertEqual(result.evaluation, evaluate(result.state, self.terms))

    def test_initial_convergence_and_limits(self):
        stationary = minimize(self.state, [], MinimizationSettings(ftol=0.))
        self.assertEqual((stationary.reason, stationary.evaluations, stationary.iterations), ("zero force", 1, 0))
        for opts, reason in ((dict(maxiter=0), "iteration limit"), (dict(maxeval=1), "evaluation limit")):
            result = minimize(self.state, self.terms, MinimizationSettings(**opts))
            self.assertFalse(result.converged)
            self.assertIs(result.state, self.state)
            self.assertEqual(result.reason, reason)
        limited = minimize(self.state, self.terms, MinimizationSettings(dmax=.001, maxiter=1))
        self.assertEqual(limited.iterations, 1)
        self.assertEqual(limited.reason, "iteration limit")
        for x, y in zip(limited.state.positions, self.state.positions):
            self.assertLessEqual(dist(x, y), .001000000001)
        energy = minimize(self.state, self.terms, MinimizationSettings(dmax=.001, etol=1.))
        self.assertEqual(energy.reason, "energy tolerance")
        self.assertTrue(energy.converged)

    def test_backtracking_counts_invalid_trials_and_keeps_accepted_state(self):
        class Well:
            def __init__(self):
                self.calls = 0

            def evaluate(self, state):
                self.calls += 1
                x = state.positions[0][0]
                if x < .25:
                    raise ValueError("outside valid range")
                return Evaluation((x-.5)**2, ((1-2*x, 0., 0.),))

        state = State((0,), (1.,), ((1., 0., 0.),), ((0.,)*3,))
        for limit in (2, 3):
            well = Well()
            result = minimize(state, [well], MinimizationSettings(dmax=1., maxeval=limit))
            self.assertEqual(result.evaluations, well.calls)
            self.assertEqual(result.evaluations, limit)
            if limit == 2:
                self.assertIs(result.state, state)
                self.assertEqual(result.evaluation.energy, .25)
                self.assertEqual(result.iterations, 0)
                self.assertEqual(result.reason, "evaluation limit")
            else:
                self.assertEqual(result.state.positions[0][0], .5)
                self.assertTrue(result.converged)
        with self.assertRaisesRegex(ValueError, "outside valid range"):
            minimize(replace(state, positions=((0.,)*3,)), [Well()])

    def test_unrepresentable_displacement_stalls(self):
        class ConstantForce:
            def evaluate(self, state):
                return Evaluation(-state.positions[0][0], ((1., 0., 0.),))
        state = State((0,), (1.,), ((1e20, 0., 0.),), ((0.,)*3,))
        result = minimize(state, [ConstantForce()])
        self.assertEqual(result.reason, "line search stalled")
        self.assertEqual(result.evaluations, 1)
        self.assertFalse(result.converged)

    def test_invalid_settings(self):
        for opts in (dict(maxiter=True), dict(maxeval=0), dict(dmax=float("nan")),
                     dict(ftol=-1), dict(etol=float("inf")), dict(dmax=0), dict(ftol="1")):
            with self.assertRaises(ValueError):
                MinimizationSettings(**opts)
