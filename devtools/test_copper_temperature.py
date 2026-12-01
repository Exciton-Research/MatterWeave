#!/usr/bin/env python3
"""Analytic and design controls for finite-temperature material estimates."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "research analysis requires NumPy")
class CopperTemperature(unittest.TestCase):
    def test_constant_decimal_lattice_is_not_reported_as_a_slow_fluctuation(self):
        from benchmarks.copper_temperature_analysis import describe
        rows = [dict(step=i, lattice=.1, temperature=300.+(-1)**i, pressure=.01*(-1)**i) for i in range(40)]
        result = describe(rows, .1, 0., 4.)
        self.assertTrue(result["correlation"]["lattice"]["constant"])
        self.assertEqual(result["correlation"]["lattice"]["g"], 1.)
        self.assertFalse(result["correlation"]["temperature"]["constant"])

    def test_control_archive_preserves_all_trial_receipts_and_rejects_changed_bytes(self):
        import hashlib
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from benchmarks.publish_copper_temperature import verify_controls
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            records = []
            for index in range(6):
                case = folder/str(index); case.mkdir()
                payload = f"step,total\n0,{index}\n".encode("ascii")
                (case/"observations.csv").write_bytes(payload)
                record = dict(trial=index, source_sha256={"observations.csv": hashlib.sha256(payload).hexdigest()})
                records.append(record)
                (case/"result.json").write_text(json.dumps(record))
            (folder/"results.json").write_text(json.dumps(dict(planned=6, failed=0, cases=records)))
            verify_controls(folder)
            (folder/"2/observations.csv").write_text("changed measurement\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_controls(folder)

    def test_stress_slopes_recover_cubic_hooke_response_and_pressure_sign(self):
        from benchmarks.copper_temperature_analysis import stiffness
        h = .005
        data = {}
        for mode in ("isotropic", "uniaxial_x", "simple_xy_shear"):
            for sign in (-1, 1):
                row = dict(pressure=2., pxx=2., pyy=2., pzz=2., pxy=1.)
                if mode == "isotropic":
                    row["pressure"] -= 3*140*sign*h
                elif mode == "uniaxial_x":
                    row.update(pxx=2.-220*sign*h, pyy=2.-100*sign*h, pzz=2.-100*sign*h)
                else:
                    row["pxy"] -= 60*sign*h
                data[mode, sign] = row
        result = stiffness(data, h)
        for key, expected in dict(C11=220., C12=100., C44=60., B=140.).items():
            self.assertAlmostEqual(result[key], expected, places=11)

    def test_independent_temperature_groups_use_group_variance_not_cross_products(self):
        from benchmarks.copper_temperature_analysis import expansion
        from math import log, sqrt
        import numpy as np
        low = [3.60, 3.61, 3.62, 3.63]
        high = [3.63, 3.64, 3.65, 3.66]
        value = expansion(low, high, 300)
        expected = sqrt(np.var(low, ddof=1)/(4*np.mean(low)**2)+np.var(high, ddof=1)/(4*np.mean(high)**2))/300
        self.assertAlmostEqual(value["log_coefficient_per_K"], log(np.mean(high)/np.mean(low))/300)
        self.assertAlmostEqual(value["standard_error"], expected)
        self.assertEqual(len(value["sensitivity_all_combinations_per_K"]), 16)
        with self.assertRaises(ValueError):
            expansion(low[:-1], high, 300)

    def test_frozen_design_has_disjoint_roots_and_paired_strain_streams(self):
        import json
        from benchmarks.copper_temperature import PROTOCOL, cases, branches
        plan = json.loads(PROTOCOL.read_text())
        roots, children = cases(plan), branches(plan)
        self.assertEqual(len(roots), 16)
        self.assertEqual(len({row["seed"] for row in roots}), 16)
        self.assertEqual(len(children), 108)
        self.assertEqual(len({row["name"] for row in children}), 108)
        for parent in roots:
            seed_set = {row["seed"] for row in children if row["root_name"] == parent["name"]}
            self.assertEqual(seed_set, {parent["seed"]})

    def test_temperature_difference_does_not_treat_equal_replica_numbers_as_pairs(self):
        from benchmarks.copper_temperature_analysis import independent_difference
        from math import sqrt
        import numpy as np
        low, high = [1., 2., 3., 4.], [11., 12., 13., 14.]
        result = independent_difference(low, high)
        self.assertEqual(result["mean"], 10.)
        self.assertAlmostEqual(result["standard_error"], sqrt(2*np.var(low, ddof=1)/4))
        self.assertGreater(result["upper"], 10.)
        with self.assertRaises(ValueError):
            independent_difference(low[:-1], high)


if __name__ == "__main__":
    unittest.main()
