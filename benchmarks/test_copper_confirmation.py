#!/usr/bin/env python3
"""Frozen cohort completeness and physical construction of the volume control."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from benchmarks.copper_confirmation import PROTOCOL, roots, branches, initial, branch_initial


class Design(TestCase):
    def test_all_planned_roots_and_branches_have_distinct_identifiers(self):
        p = json.loads(PROTOCOL.read_text()); base = roots(p); strains = branches(p)
        self.assertEqual(len(base), 48)
        self.assertEqual(len(strains), 348)
        self.assertEqual(len({row['name'] for row in base+strains}), 396)
        self.assertEqual(len({row['seed'] for row in base}), 48)
        fixed = [row for row in strains if row['reference'] == 'cold_npt_volume']
        self.assertEqual(len(fixed), 48)
        self.assertTrue(all(row['target'] == 600 and row['reference_temperature'] == 300 for row in fixed))
        names = {row['name'] for row in base+strains}
        self.assertTrue(set(p['recordings']['cases']) <= names)
        for parent in base:
            group = [row for row in strains if row['root_name'] == parent['name'] and row['reference'] == 'own_npt_volume']
            self.assertEqual(len({row['bath_seed'] for row in group}), 1)
            self.assertTrue({-1, 1} == {int(np.sign(row['amount'])) for row in group})

    def test_initial_momentum_is_zero_without_speed_rescaling(self):
        p = json.loads(PROTOCOL.read_text()); a, b = [initial(row, p) for row in roots(p)[:2]]
        np.testing.assert_allclose(np.sum(np.asarray(a.velocities)*np.array(a.masses)[:, None], axis=0), 0., atol=3e-15)
        self.assertFalse(np.array_equal(a.velocities, b.velocities))
        self.assertFalse(np.array_equal(a.positions, b.positions))
        self.assertEqual(a.removed_dof, 3)
        self.assertNotAlmostEqual(a.kinetic_energy, (3*len(a.ids)-3)*p['units']['kb_eV_per_K']*300/2, delta=1e-8)

    def test_fixed_volume_heating_doubles_kinetic_energy_and_preserves_strain(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            np.savez(parent/'branch-state.npz', positions=((1., 2., 3.), (3., 4., 5.)),
                     velocities=((.1, .2, .3), (-.1, -.2, -.3)), lengths=(12.,)*3, mean_lattice=4.)
            case = dict(side=3, mode='uniaxial_x', amount=.005, reference='own_npt_volume', target=300)
            cold = branch_initial(parent, case)
            warm = branch_initial(parent, dict(case, reference='cold_npt_volume', target=600, reference_temperature=300))
        self.assertEqual(cold.cell, warm.cell)
        self.assertAlmostEqual(warm.cell.lengths[0], 12*1.005)
        self.assertAlmostEqual(warm.cell.volume, 12**3*1.005)
        self.assertAlmostEqual(warm.kinetic_energy, 2*cold.kinetic_energy)
        np.testing.assert_allclose(np.sum(warm.velocities, axis=0), 0., atol=1e-15)
