"""Compare configurable NVT/NPT chains with LAMMPS and ideal-gas statistics."""

import argparse
import csv
import json
from dataclasses import replace
from math import factorial, log, sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import NoseHoover
from matterweave.array_md import periodic_md
from .npt import DT, SEEDS, initial, reference
from .lammps_compare import write_data


def nvt_reference(directory, lmp, x, v, box, model, config, steps):
    write_data(directory/"system.data", x, v, box, None)
    commands = ["units lj", "atom_style atomic", "read_data system.data"]
    if model:
        commands += [f"pair_style lj/cut {model.cutoff}", "pair_coeff 1 1 1 1", "pair_modify shift yes tail no"]
    else:
        commands += ["pair_style zero 1.0", "pair_coeff 1 1"]
    commands += ["compute full all temp", "compute_modify full extra/dof 0",
                 f"fix bath all nvt temp {config.temperature} {config.target(steps)} {config.tdamp} "
                 f"tchain {config.tchain} tloop {config.tloop}", "fix_modify bath temp full",
                 f"timestep {DT}", "thermo_style custom step temp pe ke", "thermo_modify temp full norm no format float %.17g",
                 "thermo 1", f"run {steps}"]
    (directory/"in.nvt").write_text("\n".join(commands)+"\n", encoding="ascii")
    result = subprocess.run([lmp, "-in", "in.nvt", "-log", "none"], cwd=directory,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(result.stdout[-3000:])
    rows = np.array([list(map(float, line.split())) for line in result.stdout.splitlines()
                     if len(line.split()) == 4 and line.split()[0].isdigit()])
    np.testing.assert_array_equal(rows[:, 0], np.arange(steps+1))
    return rows[:, 1:]


def accuracy(lmp, out):
    with TemporaryDirectory() as tmp, (out/"accuracy.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("ensemble case chain loops ramp max_abs_error".split())
        directory = Path(tmp)
        for case in ("gas", "liquid"):
            x, v, box, model, original = initial(case, 23)
            for chain, loops in ((1, 1), (3, 1), (4, 3)):
                for ramp in (False, True):
                    config = replace(original, tchain=chain, pchain=chain, tloop=loops, ploop=loops,
                                     final_temperature=1.4 if ramp else None, ramp_steps=100 if ramp else None)
                    ref = reference(directory, lmp, x, v, box, model, config, steps=100, every=1)
                    rows = []
                    for f in periodic_md(x, v, box, model=model, npt=config, dt=DT, steps=100, pressure=True):
                        volume = np.prod(f.settings.box)
                        rows.append((volume, len(x)/volume, 2*f.kinetic_energy/(3*len(x)), f.pressure_tensor.scalar, f.potential_energy))
                    error = np.max(abs(np.array(rows)-ref))
                    np.testing.assert_allclose(rows, ref, rtol=0, atol=1e-8)
                    writer.writerow(["npt", case, chain, loops, ramp, error])
                    nvt = NoseHoover(config.temperature, config.tdamp, chain, loops,
                                     config.final_temperature, config.ramp_steps)
                    ref = nvt_reference(directory, lmp, x, v, box, model, nvt, 100)
                    rows = [(2*f.kinetic_energy/(3*len(x)), f.potential_energy, f.kinetic_energy)
                            for f in periodic_md(x, v, box, model=model, nvt=nvt, dt=DT, steps=100)]
                    error = np.max(abs(np.array(rows)-ref))
                    np.testing.assert_allclose(rows, ref, rtol=0, atol=1e-8)
                    writer.writerow(["nvt", case, chain, loops, ramp, error])
                    stream.flush()


def sampling(out, steps):
    # Independent seeds; report the within-run fluctuations as well as replica
    # means. Chains do not guarantee ergodicity for every physical system.
    with (out/"sampling.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("chain seed samples mean_volume volume_variance expected_mean expected_variance mean_temperature".split())
        for chain in (1, 3):
            for seed in SEEDS:
                x, v, box, _, original = initial("gas", seed)
                config = replace(original, tchain=chain, pchain=chain)
                volumes, temperatures = [], []
                for f in periodic_md(x, v, box, npt=config, dt=DT, steps=steps):
                    if f.step >= steps//4 and f.step % 10 == 0:
                        volumes.append(np.prod(f.settings.box))
                        temperatures.append(2*f.kinetic_energy/(3*len(x)))
                writer.writerow([chain, seed, len(volumes), np.mean(volumes), np.var(volumes, ddof=1),
                                 18., 36., np.mean(temperatures)])
                stream.flush()


def stationarity(out):
    # Independent replicas sampled from the analytic full extended ensemble.
    # This tests preservation, separately from relaxation from arbitrary states.
    replicas, steps, count = 512, 500, 8
    rng = np.random.default_rng(20261124)
    results = []
    for mode in ("nvt", "npt"):
        values = []
        for _ in range(replicas):
            temperature, tdamp, pdamp = 1., .071, .39
            particle_mass = [3*count*temperature*tdamp**2] + [temperature*tdamp**2]*2
            particle_rates = rng.normal(size=3)/np.sqrt(particle_mass)
            def state(rates, masses):
                return dict(rates=list(rates), accelerations=[0.]+[
                    (masses[i-1]*rates[i-1]**2-temperature)/masses[i] for i in (1, 2)])
            extended = dict(particle=state(particle_rates, particle_mass))
            if mode == "npt":
                volume = rng.gamma(count+1, temperature/.5)
                box = np.full(3, volume**(1/3))
                piston_mass = [temperature*pdamp**2]*3
                piston_rates = rng.normal(size=3)/np.sqrt(piston_mass)
                extended["piston"] = state(piston_rates, piston_mass)
                piston = rng.normal()/sqrt(3*(count+1)*temperature*pdamp**2)
                _, _, _, _, config = initial("gas", 23)
                config = replace(config, tchain=3, pchain=3)
                options = dict(npt=config, _npt_rates=[particle_rates[0], piston, piston_rates[0]])
            else:
                box = np.full(3, 3.)
                options = dict(nvt=NoseHoover(temperature, tdamp))
            x = rng.random((count, 3))*box
            v = rng.normal(size=(count, 3))
            for frame in periodic_md(x, v, box, steps=steps, dt=DT,
                                     _chain_state=json.dumps(extended), **options):
                pass
            values.append(float(np.prod(frame.settings.box)) if mode == "npt" else frame.kinetic_energy)
        shape, scale = (count+1, 2.) if mode == "npt" else (3*count//2, 1.)
        z = np.sort(values)/scale
        cdf = 1-np.exp(-z)*sum(z**k/factorial(k) for k in range(shape))
        ranks = np.arange(replicas)/replicas
        ks = max(np.max(cdf-ranks), np.max(ranks+1/replicas-cdf))
        limit = sqrt(log(200)/(2*replicas))
        expected_var = shape*scale**2
        mean, variance = np.mean(values), np.var(values, ddof=1)
        mean_se = sqrt(expected_var/replicas)
        var_se = expected_var*sqrt((2+6/shape)/(replicas-1))
        if ks > limit or abs(mean-shape*scale) > 4*mean_se or abs(variance-expected_var) > 4*var_se:
            raise AssertionError((mode, mean, variance, ks))
        results.append([mode, replicas, steps, mean, variance, shape*scale, expected_var, ks, limit])
    with (out/"stationarity.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("ensemble replicas steps mean variance expected_mean expected_variance ks_distance dkw_99_limit".split())
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sampling-steps", type=int, default=48000)
    args = parser.parse_args()
    if args.sampling_steps < 100:
        parser.error("sampling needs at least 100 steps")
    args.out.mkdir(parents=True, exist_ok=True)
    accuracy(args.lmp, args.out)
    sampling(args.out, args.sampling_steps)
    stationarity(args.out)
    print(f"Wrote chain accuracy and ideal-gas sampling to {args.out}")


if __name__ == "__main__":
    main()
