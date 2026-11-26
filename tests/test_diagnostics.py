"""Independent accuracy checks for autonomous extended dynamics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import HarmonicBonds, NoseHoover, IsotropicNPT

try:
    import numpy as np
except ImportError:
    np = None


@skipUnless(np is not None, "requires arrays extra")
class Diagnostics(TestCase):
    def initial(self):
        rng = np.random.default_rng(42)
        return rng.random((8, 3)), rng.normal(size=(8, 3))

    def ensembles(self):
        return [dict(nvt=NoseHoover(1., .2)), dict(npt=IsotropicNPT(1., .1, .2, 1.)),
                dict(npt=IsotropicNPT(1., .1, .2, 1., tchain=3, pchain=3))]

    def test_extended_energy_convergence(self):
        from matterweave.array_md import periodic_md
        for options in self.ensembles():
            errors = []
            for dt in (.002, .001):
                values = [f.extended_energy for f in periodic_md(*self.initial(), (4.,)*3,
                          dt=dt, steps=round(.5/dt), **options)]
                errors.append(max(abs(e-values[0]) for e in values))
            self.assertAlmostEqual(errors[0]/errors[1], 4., delta=.03)

    def test_time_reversal_and_diagnostic_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        x, v = self.initial()
        for options in self.ensembles():
            frames = list(periodic_md(x, v, (4.,)*3, steps=50, **options))
            last = frames[-1]
            saved = json.loads(last.chain_state)
            for chain in saved.values():
                if isinstance(chain, dict):
                    chain['rates'] = [-r for r in chain['rates']]
            reverse_options = dict(options, _chain_state=json.dumps(saved))
            if last.npt_rates is not None:
                reverse_options['_npt_rates'] = [-r for r in last.npt_rates]
            backwards = list(periodic_md(last.positions, -last.velocities, last.settings.box,
                             steps=50, **reverse_options))[-1]
            np.testing.assert_allclose(backwards.positions, x, rtol=0, atol=1e-13)
            np.testing.assert_allclose(backwards.velocities, -v, rtol=0, atol=1e-13)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'extended.npz'
                save_checkpoint(path, frames[23])
                for actual, expected in zip(restart(path, steps=27), frames[23:]):
                    self.assertEqual(actual.chain_state, expected.chain_state)
                    self.assertEqual(actual.extended_energy, expected.extended_energy)

    def test_extended_energy_with_conservative_forces(self):
        from matterweave.array_md import periodic_md
        for options in self.ensembles():
            errors = []
            for dt in (.002, .001):
                values = [f.extended_energy for f in periodic_md(*self.initial(), (4.,)*3,
                          dt=dt, steps=round(.5/dt), bonds=HarmonicBonds([(0,1)], 5., .7), **options)]
                errors.append(max(abs(e-values[0]) for e in values))
            self.assertAlmostEqual(errors[0]/errors[1], 4., delta=.03)

    def test_ramps_have_no_conservation_claim(self):
        from matterweave.array_md import periodic_md
        config = NoseHoover(1., .2, final_temperature=2., ramp_steps=10)
        self.assertIsNone(next(periodic_md(*self.initial(), (4.,)*3, nvt=config)).extended_energy)
