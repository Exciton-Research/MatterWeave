import csv
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


class RunCLI(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.input = self.directory / "run.json"
        self.dump = self.directory / "run.dump"
        self.checkpoint = self.directory / "saved.npz"
        self.spec = dict(version=1, box=[8, 8, 8], positions=[[7.9, 0, 0], [1.1, 0, 0]],
                         velocities=[[1, 0, 0], [1, 0, 0]], masses=[1, 2], dt=.1, steps=3,
                         potentials={"lennard_jones": {"cutoff": 1.}})
        self.input.write_text(json.dumps(self.spec))

    def cli(self, *args, success=True):
        result = subprocess.run([sys.executable, "-m", "matterweave", *map(str, args)],
                                cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Traceback", result.stderr)
        return result

    def test_custom_run_and_periodic_dump(self):
        result = self.cli("--input", self.input, "--dump", self.dump, "--dump-every", 2)
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        self.assertEqual([int(r["step"]) for r in rows], [0, 1, 2, 3])
        self.assertTrue(all(float(r["total"]) == 1.5 for r in rows))
        samples = self.dump.read_text().split("ITEM: TIMESTEP\n")[1:]
        self.assertEqual([int(s.splitlines()[0]) for s in samples], [0, 2, 3])
        final = samples[-1].splitlines()
        self.assertEqual(final[1:8], ["ITEM: NUMBER OF ATOMS", "2", "ITEM: BOX BOUNDS pp pp pp",
                                      "0 8", "0 8", "0 8", "ITEM: ATOMS id type xu yu zu vx vy vz fx fy fz"])
        atom = final[8].split()
        self.assertEqual(atom[:2], ["1", "1"])
        self.assertAlmostEqual(float(atom[2]), 8.2)
        self.assertEqual(list(map(float, atom[3:])), [0, 0, 1, 0, 0, 0, 0, 0])

    def test_typed_run_file_and_dump(self):
        self.spec.update(types=[2, 1], potentials={"lennard_jones_mixture": {
            "coefficients": [[1, 1, 1., 1., 2.], [2, 2, .5, .9, 2.5], [1, 2, .3, .8, 2.8]],
            "mix": "sixthpower"}})
        self.input.write_text(json.dumps(self.spec))
        backends = ["python"]
        if importlib.util.find_spec("numpy"):
            backends.append("numpy")
        for backend in backends:
            path = self.directory / (backend + ".dump")
            result = self.cli("--backend", backend, "--input", self.input, "--dump", path)
            for sample in path.read_text().split("ITEM: TIMESTEP\n")[1:]:
                self.assertEqual([r.split()[:2] for r in sample.splitlines()[8:]],
                                 [["1", "2"], ["2", "1"]])
            q, qc = (.8/1.2)**6, (.8/2.8)**6
            expected = 4*.3*(q*(q-1) - qc*(qc-1))
            self.assertAlmostEqual(float(result.stdout.splitlines()[1].split(",")[1]), expected)

    def test_topology_only_edges_in_run_file(self):
        self.spec.update(special_bonds={"lj": [0, 0, .5], "bonds": [[0, 1]]},
                         potentials={"lennard_jones": {"cutoff": 2.5}})
        self.input.write_text(json.dumps(self.spec))
        args = ["--input", self.input, "--steps", 0]
        expected = "0,0,1.5,1.5"
        self.assertEqual(self.cli(*args).stdout.splitlines()[1], expected)
        if importlib.util.find_spec("numpy"):
            self.cli(*args, "--backend", "numpy", "--checkpoint", self.checkpoint)
            resumed = self.cli("--resume", self.checkpoint, "--steps", 1)
            self.assertEqual(resumed.stdout.splitlines()[1:], [expected, "1,0,1.5,1.5"])
        self.spec["special_bonds"]["bonds"] = [[0, 2]]
        self.input.write_text(json.dumps(self.spec))
        self.assertIn("unknown special bond particle", self.cli(*args, success=False).stderr)

    def test_minimize_then_run_and_restart(self):
        example = Path(__file__).resolve().parents[1]/"examples"/"relax-chain.json"
        base = self.cli("--input", example, "--steps", 0)
        self.assertIn("force tolerance", base.stderr)
        row, = csv.DictReader(io.StringIO(base.stdout))
        self.assertEqual(int(row["step"]), 0)
        self.assertAlmostEqual(float(row["potential"]), -.474206538651)
        self.assertAlmostEqual(float(row["kinetic"]), .02)
        if importlib.util.find_spec("numpy"):
            args = ("--input", example, "--backend", "numpy")
            full = self.cli(*args, "--steps", 8).stdout.splitlines()
            first = self.cli(*args, "--steps", 3, "--checkpoint", self.checkpoint)
            resumed = self.cli("--resume", self.checkpoint, "--steps", 5)
            self.assertNotIn("Minimization", resumed.stderr)
            self.assertEqual(full, first.stdout.splitlines()+resumed.stdout.splitlines()[2:])
        self.spec["minimize"] = {"maxeval": 0}
        self.input.write_text(json.dumps(self.spec))
        self.assertIn("maxeval", self.cli("--input", self.input, success=False).stderr)

    def test_pressure_columns_and_resume(self):
        args = ("--input", self.input, "--pressure", "--temperature")
        baseline = self.cli(*args)
        rows = list(csv.DictReader(io.StringIO(baseline.stdout)))
        self.assertEqual(tuple(rows[0])[-8:], ("temperature", "pressure", "pxx", "pyy", "pzz", "pxy", "pxz", "pyz"))
        for row in rows:
            self.assertAlmostEqual(float(row["pxx"]), 3/512)
            self.assertAlmostEqual(float(row["pressure"]), 1/512)
            self.assertEqual(float(row["pxy"]), 0.)
        if importlib.util.find_spec("numpy"):
            self.cli(*args, "--backend", "numpy", "--steps", 1, "--checkpoint", self.checkpoint)
            continuation = self.cli("--resume", self.checkpoint, "--pressure", "--temperature", "--steps", 2)
            self.assertEqual(continuation.stdout.splitlines()[1:], baseline.stdout.splitlines()[2:])
        self.assertIn("periodic cell", self.cli("chain", "--pressure", success=False).stderr)

    @skipUnless(importlib.util.find_spec("numpy"), "requires arrays extra")
    def test_npt_dump_thermo_and_restart(self):
        example = Path(__file__).resolve().parents[1]/"examples"/"npt-liquid.json"
        spec = json.loads(example.read_text())
        count = len(spec["positions"])
        spec["masses"] = [1+i%2 for i in range(count)]
        spec["npt"].update(final_temperature=1.5, final_pressure=2.5, ramp_steps=10)
        self.input.write_text(json.dumps(spec))
        thermo = ("--pressure", "--temperature")
        run = ("--input", self.input, *thermo)
        result = self.cli(*run, "--dump", self.dump, "--steps", 15)
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        self.assertNotEqual(rows[0]["volume"], rows[-1]["volume"])
        samples = self.dump.read_text().split("ITEM: TIMESTEP\n")[1:]
        for row, sample in zip(rows, samples, strict=True):
            volume = 1.
            for line in sample.splitlines()[4:7]:
                lo, hi = map(float, line.split())
                volume *= hi-lo
            self.assertAlmostEqual(float(row["volume"]), volume, places=8)
            self.assertAlmostEqual(float(row["density"])*volume, sum(spec["masses"]), places=8)
        self.cli(*run, "--steps", 6, "--checkpoint", self.checkpoint)
        path = self.directory/"continued.dump"
        resumed = self.cli("--resume", self.checkpoint, "--steps", 9, *thermo, "--dump", path)
        self.assertEqual(resumed.stdout.splitlines()[1:], result.stdout.splitlines()[7:])
        self.assertEqual(path.read_text().split("ITEM: TIMESTEP\n")[1:], samples[6:])
        self.assertIn("NumPy backend", self.cli(*run, "--backend", "python", success=False).stderr)

    def test_bond_and_default_velocities(self):
        self.input.write_text(json.dumps(dict(version=1, positions=[[0, 0, 0], [2, 0, 0]],
            potentials={"bonds": {"bonds": [[0, 1]], "stiffness": 3, "length": 1}})))
        result = self.cli("--input", self.input, "--steps", 0)
        self.assertEqual(result.stdout.splitlines()[1:], ["0,1.5,0,1.5"])
        self.cli("--input", self.input, "--dump", self.dump, success=False)
        self.assertFalse(self.dump.exists())

    def test_invalid_input_preserves_outputs(self):
        for update in ({"box": [1, 1, 1]}, {"dt": True}, {"timestep": .001},
                       {"potentials": {"lennard_jones": {"epslion": 1}}},
                       {"potentials": {"bonds": {"bonds": [[0, 2]], "stiffness": 1, "length": 1}}}):
            with self.subTest(update=update):
                self.input.write_text(json.dumps({**self.spec, **update}))
                result = self.cli("--input", self.input, "--dump", self.dump, success=False)
                self.assertFalse(result.stdout)
                self.assertFalse(self.dump.exists())
        self.input.write_text('{"version":1,"version":1}')
        result = self.cli("--input", self.input, success=False)
        self.assertIn("duplicate field", result.stderr)
        self.input.write_text(json.dumps(self.spec))
        self.dump.write_text("previous trajectory")
        self.cli("--input", self.input, "--dump", self.dump, success=False)
        self.assertEqual(self.dump.read_text(), "previous trajectory")
        self.cli("--input", self.input, "--backend", "numpy", "--checkpoint", self.input,
                 success=False)
        self.assertEqual(json.loads(self.input.read_text()), self.spec)

    @skipUnless(importlib.util.find_spec("numpy"), "requires arrays extra")
    def test_langevin_input_and_restart(self):
        self.spec.update(dt=.002, thermostat=dict(style="langevin", temperature=1.2, damp=.2, seed=14))
        self.input.write_text(json.dumps(self.spec))
        serial = self.cli("--input", self.input, "--temperature")
        array = self.cli("--input", self.input, "--backend", "numpy", "--temperature")
        self.assertEqual(array.stdout, serial.stdout)
        rows = list(csv.DictReader(io.StringIO(serial.stdout)))
        self.assertAlmostEqual(float(rows[-1]["temperature"]), float(rows[-1]["kinetic"])/3)
        self.assertNotEqual(float(serial.stdout.splitlines()[-1].split(",")[2]), 1.5)
        self.cli("--input", self.input, "--backend", "numpy", "--steps", 1, "--checkpoint", self.checkpoint)
        resumed = self.cli("--resume", self.checkpoint, "--steps", 2, "--temperature")
        self.assertEqual(resumed.stdout.splitlines()[1:], array.stdout.splitlines()[2:])

    @skipUnless(importlib.util.find_spec("numpy"), "requires arrays extra")
    def test_select_pair_law_or_run_bonds_alone(self):
        self.spec.update(positions=[[0, 0, 0], [1.5, 0, 0]], steps=0)
        bond = {"bonds": {"bonds": [[0, 1]], "stiffness": 4., "length": 1.}}
        table = {"tabulated_pair": {"radii": [1., 2.], "energies": [6., 0.], "forces": [2., 0.]}}
        for terms, energy in (({}, 0.), (bond, .5), (table, 3.5), ({**bond, **table}, 4.)):
            self.spec["potentials"] = terms
            self.input.write_text(json.dumps(self.spec))
            for backend in ("python", "numpy"):
                result = self.cli("--input", self.input, "--backend", backend)
                self.assertAlmostEqual(float(result.stdout.splitlines()[1].split(",")[1]), energy)

    @skipUnless(importlib.util.find_spec("numpy"), "requires arrays extra")
    def test_failed_step_preserves_last_completed_checkpoint(self):
        self.spec.update(positions=[[1, 0, 0], [5, 0, 0]], velocities=[[1, 0, 0], [-1, 0, 0]],
                         dt=1, steps=2)
        self.input.write_text(json.dumps(self.spec))
        result = self.cli("--input", self.input, "--backend", "numpy", "--checkpoint",
                          self.checkpoint, "--checkpoint-every", 1, "--dump", self.dump,
                          success=False)
        self.assertIn("overlap", result.stderr)
        self.assertIn("contains step 1", result.stderr)
        self.assertEqual(len(self.dump.read_text().split("ITEM: TIMESTEP\n")) - 1, 2)
        resumed = self.cli("--resume", self.checkpoint, "--steps", 0)
        self.assertEqual(resumed.stdout.splitlines()[-1], result.stdout.splitlines()[-1])

    @skipUnless(importlib.util.find_spec("numpy"), "requires arrays extra")
    def test_resume_preserves_trajectory_and_interactions(self):
        self.spec.update(steps=5, dt=.002, positions=[[0,1,0], [0,0,0], [1,0,0], [1,1,1]],
                         masses=[1, 2, 1, 2], velocities=[[.1, 0, 0]]*4, potentials={
                             "lennard_jones": {"epsilon": .5, "cutoff": 2},
                             "bonds": {"bonds": [[0,1]], "stiffness": 2, "length": 1.2},
                             "angles": {"angles": [[0,1,2]], "stiffness": 3, "theta0": 1.5},
                             "dihedrals": {"dihedrals": [[0,1,2,3]], "terms": [[1,2,.3]]}})
        self.input.write_text(json.dumps(self.spec))
        common = ("--input", self.input, "--backend", "numpy")
        full = self.cli(*common, "--dump", self.dump)
        reference = self.cli("--input", self.input)
        for row, expected in zip(full.stdout.splitlines()[1:], reference.stdout.splitlines()[1:],
                                 strict=True):
            for actual, target in zip(row.split(","), expected.split(",")):
                self.assertAlmostEqual(float(actual), float(target), places=10)
        self.cli(*common, "--steps", 2, "--checkpoint", self.checkpoint)
        other = self.directory / "resumed.dump"
        self.cli("--resume", self.checkpoint, "--steps", 3, "--dump", other)
        self.assertEqual(other.read_text().split("ITEM: TIMESTEP\n")[1:],
                         self.dump.read_text().split("ITEM: TIMESTEP\n")[3:])
