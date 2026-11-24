"""Validate staged heating/equilibration/production against one LAMMPS run."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave.checkpoint import restart, save_checkpoint
from matterweave.protocol import run_protocol
from matterweave.runfile import _parse
from .lammps_compare import write_data
from .npt import DT, initial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    x, v, box, _, _ = initial("gas", 23)
    spec = dict(version=1, positions=x.tolist(), velocities=v.tolist(), box=box.tolist(),
                potentials={}, dt=DT, stages=[
                    dict(name="heat", steps=60, nvt=dict(temperature=1., final_temperature=1.3,
                                                         ramp_steps=60, tdamp=.071, tchain=3)),
                    dict(name="equilibrate", steps=60, npt=dict(temperature=1.3, pressure=.5,
                                                                tdamp=.071, pdamp=.39, tchain=3, pchain=3)),
                    dict(name="production", steps=60)])
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        write_data(directory/"system.data", x, v, box, None)
        lines = ["units lj", "atom_style atomic", "read_data system.data", "pair_style zero 1.0", "pair_coeff 1 1",
                 "compute full all temp", "compute_modify full extra/dof 0", "compute tensor all pressure full",
                 f"timestep {DT}", "thermo 1", "thermo_style custom step vol temp pe ke press",
                 "thermo_modify temp full press tensor norm no format float %.17g",
                 "fix bath all nvt temp 1.0 1.3 .071 tchain 3", "fix_modify bath temp full", "run 60", "unfix bath",
                 "fix bath all npt temp 1.3 1.3 .071 iso .5 .5 .39 tchain 3 pchain 3 mtk yes fixedpoint 0 0 0",
                 "fix_modify bath temp full press tensor", "run 60", "unfix bath", "fix motion all nve", "run 60"]
        (directory/"in.protocol").write_text("\n".join(lines)+"\n", encoding="ascii")
        result = subprocess.run([args.lmp, "-in", "in.protocol", "-log", "none"], cwd=directory,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout[-3000:])
        ref = np.array([list(map(float, line.split())) for line in result.stdout.splitlines()
                        if len(line.split()) == 6 and line.split()[0].isdigit()])
        start = perf_counter()
        frames = list(run_protocol(_parse(spec), pressure=True))
        seconds = perf_counter()-start
        rows = np.array([(f.step, np.prod(f.settings.box), 2*f.kinetic_energy/(3*len(x)),
                          f.potential_energy, f.kinetic_energy, f.pressure_tensor.scalar) for f in frames])
        np.testing.assert_allclose(rows, ref, atol=1e-8, rtol=0)
        checkpoint = directory/"state.npz"
        max_restart = 0.
        for i in (0, 37, 60, 61, 83, 121, len(frames)-1):
            save_checkpoint(checkpoint, frames[i])
            continued = list(restart(checkpoint, steps=180-frames[i].step))
            for a, b in zip(continued, frames[i:], strict=True):
                np.testing.assert_array_equal(a.positions, b.positions)
                np.testing.assert_array_equal(a.velocities, b.velocities)
                np.testing.assert_array_equal(a.settings.box, b.settings.box)
                max_restart = max(max_restart, float(np.max(abs(a.positions-b.positions))))
        with (args.out/"accuracy.csv").open("w") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow("frames steps max_volume max_temperature max_potential max_kinetic max_pressure max_restart_position seconds".split())
            writer.writerow([len(rows), 180, *np.max(abs(rows[:, 1:]-ref[:, 1:]), axis=0), max_restart, seconds])
    # Independent analytic check of a zero-step minimization stage.
    spec = dict(version=1, positions=[[0.,0.,0.],[1.4,0.,0.]], box=[8.,8.,8.],
                potentials={"bonds": dict(bonds=[[0,1]], stiffness=10., length=1.2)},
                stages=[dict(name="relax", minimize=dict(ftol=1e-9)), dict(name="hold", steps=5)])
    frame = list(run_protocol(_parse(spec)))[-1]
    error = abs(float(np.linalg.norm(frame.positions[0]-frame.positions[1]))-1.2)
    if error > 1e-9:
        raise AssertionError(error)
    (args.out/"analytic.json").write_text(json.dumps(dict(bond_length_error=error,
                                                          expected_length=1.2), indent=2)+"\n")
    print(f"Protocol LAMMPS, restart and analytic checks passed: {args.out}")


if __name__ == "__main__":
    main()
