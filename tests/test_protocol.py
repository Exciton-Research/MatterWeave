import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave.runfile import _parse

try:
    import numpy as np
except ImportError:
    np = None


def spec():
    return dict(version=1, positions=[[0., 0., 0.], [1.4, 0., 0.]],
                velocities=[[.2, .3, .4], [-.2, -.3, -.4]], box=[8., 8., 8.],
                potentials={"bonds": {"bonds": [[0, 1]], "stiffness": 10., "length": 1.2}},
                stages=[dict(name="relax", minimize={"ftol": 1e-5}),
                        dict(name="heat", steps=12, nvt=dict(temperature=.2, tdamp=.1,
                                                          final_temperature=.4, ramp_steps=10)),
                        dict(name="equilibrate", steps=10, npt=dict(temperature=.4, pressure=.01,
                                                                   tdamp=.2, pdamp=1., tchain=3, pchain=3)),
                        dict(name="production", steps=8)])


class Settings(TestCase):
    def test_invalid_protocols(self):
        for change in ({"stages": []}, {"steps": 5}, {"stages": [dict(name="bad", positions=[])]},
                       {"stages": [dict(name="x", steps=2), dict(name="x", steps=3)]},
                       {"stages": [dict(name="x")]},
                       {"stages": [dict(name="x", minimize={}, steps=1)]}):
            with self.assertRaises(ValueError):
                _parse(dict(spec(), **change))


@skipUnless(np is not None, "requires arrays extra")
class Protocol(TestCase):
    def test_continuation_before_at_and_after_stage_boundaries(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import restart, save_checkpoint
        run = _parse(spec())
        full = list(run_protocol(run, pressure=True))
        self.assertEqual(full[-1].step, 30)
        self.assertEqual([f.step for f in full if json.loads(f.protocol_state)["stage_step"] == 0],
                         [0, 0, 12, 22])
        for i in (0, 1, 7, 13, 14, 20, 24, len(full)-1):
            frame = full[i]
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"run.npz"
                save_checkpoint(path, frame)
                actual = list(restart(path, steps=30-frame.step, pressure=True))
                self.assertEqual(len(actual), len(full[i:]))
                for a, b in zip(actual, full[i:], strict=True):
                    self.assertEqual(a.step, b.step)
                    self.assertEqual(a.protocol_state, b.protocol_state)
                    np.testing.assert_array_equal(a.positions, b.positions)
                    np.testing.assert_array_equal(a.velocities, b.velocities)
                    np.testing.assert_array_equal(a.settings.box, b.settings.box)
                    self.assertEqual(a.chain_state, b.chain_state)

    def test_cli_split_and_resume(self):
        with TemporaryDirectory() as tmp:
            path, checkpoint = Path(tmp)/"run.json", Path(tmp)/"run.npz"
            path.write_text(json.dumps(spec()))
            def cli(*args):
                result = subprocess.run([sys.executable, "-m", "matterweave", *map(str, args)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli("--input", path, "--temperature", "--pressure")
            first = cli("--input", path, "--steps", 17, "--checkpoint", checkpoint, "--temperature", "--pressure")
            rest = cli("--resume", checkpoint, "--steps", 13, "--temperature", "--pressure")
            self.assertEqual(full, first+rest[1:])

    def test_langevin_restart_and_stage_timestep(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint, restart
        data = spec()
        data["stages"] = [dict(name="bath", steps=12, dt=.001,
                               thermostat=dict(style="langevin", temperature=.4, damp=.2, seed=31,
                                               final_temperature=.8, ramp_steps=10)),
                          dict(name="hold", steps=5, dt=.003)]
        full = list(run_protocol(_parse(data)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"langevin.npz"
            for i in (0, 7, 12, 13):
                save_checkpoint(path, full[i])
                for a, b in zip(restart(path, steps=17-full[i].step), full[i:], strict=True):
                    np.testing.assert_array_equal(a.positions, b.positions)
                    np.testing.assert_array_equal(a.velocities, b.velocities)
                    np.testing.assert_array_equal(a.forces, b.forces)
                    self.assertEqual(a.settings.dt, b.settings.dt)

    def test_cooperative_stop_checkpoint_and_stage_columns(self):
        with TemporaryDirectory() as tmp:
            path, checkpoint, stop = (Path(tmp)/name for name in ("run.json", "state.npz", "stop"))
            data = spec()
            data["stages"][1]["name"] = 'heat, "carefully"'
            path.write_text(json.dumps(data))
            stop.touch()
            result = subprocess.run([sys.executable, "-m", "matterweave", "--input", str(path),
                                     "--stop-file", str(stop), "--checkpoint", str(checkpoint)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            row, = csv.DictReader(io.StringIO(result.stdout))
            self.assertEqual(row["stage"], "relax")
            self.assertEqual(row["stage_step"], "0")
            from matterweave.checkpoint import restart
            from contextlib import closing
            with closing(restart(checkpoint, steps=0)) as frames:
                self.assertEqual(next(frames).step, 0)
