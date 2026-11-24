"""Reproduce isotropic NPT trajectory and equilibrium checks in reduced units."""

import argparse
import csv
from math import factorial, log, sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import IsotropicNPT, LennardJones
from matterweave.array_md import periodic_md
from .lammps_compare import write_data


DT = .004
STEPS = 12000
BURN = 3000
STRIDE = 10
SEEDS = (23, 41, 71, 113)


def initial(case, seed):
    rng = np.random.default_rng(seed)
    if case == "gas":
        count = 8
        box = np.full(3, 2.8)
        x = rng.uniform(0, box, (count, 3))
        model, ensemble = None, IsotropicNPT(1., .5, .071, .39)
    else:
        x = np.indices((4, 4, 4)).reshape(3, -1).T * 1.2 + .1
        box = np.full(3, 4.8)
        x += rng.uniform(-.025, .025, x.shape)
        count = len(x)
        model, ensemble = LennardJones(cutoff=1.75, skin=.35), IsotropicNPT(1.3, 2., .12, .75)
    v = rng.normal(0, sqrt(ensemble.temperature), (count, 3))
    return x, v, box, model, ensemble


def reference(directory, lmp, x, v, box, model, ensemble, *, steps=STEPS, every=STRIDE):
    write_data(directory/"system.data", x, v, box, None)
    commands = ["units lj", "atom_style atomic", "read_data system.data"]
    if model:
        commands.extend([f"pair_style lj/cut {model.cutoff}", "pair_coeff 1 1 1 1", "pair_modify shift yes tail no"])
    else:
        commands.extend(["pair_style zero 1.0", "pair_coeff 1 1"])
    final_temperature, final_pressure = ensemble.targets(steps)
    commands += ["neighbor 0.35 bin", "neigh_modify every 1 delay 0 check yes",
                 "compute full all temp", "compute_modify full extra/dof 0",
                 "compute tensor all pressure full",
                 f"fix ensemble all npt temp {ensemble.temperature} {final_temperature} {ensemble.tdamp} "
                 f"iso {ensemble.pressure} {final_pressure} {ensemble.pdamp} tchain {ensemble.tchain} pchain {ensemble.pchain} tloop {ensemble.tloop} ploop {ensemble.ploop} mtk yes fixedpoint 0 0 0",
                 "fix_modify ensemble temp full press tensor", f"timestep {DT}",
                 "thermo_style custom step vol density temp press pe", "thermo_modify temp full press tensor norm no format float %.17g",
                 f"thermo {every}", f"run {steps}"]
    (directory/"in.npt").write_text("\n".join(commands)+"\n")
    proc = subprocess.run([lmp, "-in", "in.npt", "-log", "none"], cwd=directory,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-3000:])
    rows = [list(map(float, line.split())) for line in proc.stdout.splitlines()
            if len(line.split()) == 6 and line.split()[0].isdigit()]
    data = np.array(rows)
    np.testing.assert_array_equal(data[:, 0], np.arange(0, steps+1, every))
    return data[:, 1:]


def run(case, seed, directory, lmp):
    x, v, box, model, ensemble = initial(case, seed)
    ref = reference(directory, lmp, x, v, box, model, ensemble)
    rows = []
    for f in periodic_md(x, v, box, model=model, dt=DT, steps=STEPS, npt=ensemble, pressure=True):
        if f.step % STRIDE == 0:
            volume = np.prod(f.settings.box)
            rows.append((volume, len(x)/volume, 2*f.kinetic_energy/(3*len(x)), f.pressure_tensor.scalar, f.potential_energy))
    data = np.array(rows)
    early = np.max(abs(data[:11] - ref[:11]), axis=0)
    np.testing.assert_allclose(early, 0., rtol=0, atol=1e-8)
    moments = []
    for engine, table in (("MatterWeave", data), ("LAMMPS", ref)):
        sample = table[BURN//STRIDE:]
        moments.append((case, seed, engine, len(sample), *sample[:, :4].mean(axis=0), np.var(sample[:, 0], ddof=1)))
    return [case, seed, *early], moments


def ideal_distribution(out):
    # Test stationarity with independent samples in the full extended ensemble.
    # A deterministic free gas has no collisions to redistribute particle velocities.
    size, replicas, steps = 8, 512, 500
    shape, scale = size+1, 2.
    rng = np.random.default_rng(2026)
    ensemble = IsotropicNPT(1., .5, .071, .39)
    volumes = []
    for _ in range(replicas):
        volume = rng.gamma(shape, scale)
        box = np.full(3, volume**(1/3))
        x = rng.random((size, 3))*box
        v = rng.normal(size=(size, 3))
        # Each rate is Maxwell distributed with variance T / its extended mass.
        rates = rng.normal(size=3) / [sqrt(3*size)*ensemble.tdamp,
                                      sqrt(3*(size+1))*ensemble.pdamp, ensemble.pdamp]
        for frame in periodic_md(x, v, box, npt=ensemble, dt=DT, steps=steps, _npt_rates=rates):
            pass
        volumes.append(np.prod(frame.settings.box))
    z = np.sort(volumes)/scale
    cdf = 1 - np.exp(-z)*sum(z**k/factorial(k) for k in range(size+1))
    ranks = np.arange(replicas)/replicas
    ks = max(np.max(cdf-ranks), np.max(ranks+1/replicas-cdf))
    mean, variance = np.mean(volumes), np.var(volumes, ddof=1)
    expected_var = shape*scale**2
    mean_se = sqrt(expected_var/replicas)
    var_se = expected_var * sqrt((2+6/shape)/(replicas-1))
    limit = sqrt(log(200)/(2*replicas))  # 99% two-sided DKW bound
    if ks > limit or abs(mean-shape*scale) > 4*mean_se or abs(variance-expected_var) > 4*var_se:
        raise AssertionError((mean, variance, ks))
    with (out/"ideal-distribution.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("replicas steps mean_volume volume_variance expected_mean expected_variance ks_distance dkw_99_limit".split())
        writer.writerow([replicas, steps, mean, variance, shape*scale, expected_var, ks, limit])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", default="lmp")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, (args.out/"accuracy.csv").open("w") as a, (args.out/"equilibrium.csv").open("w") as e:
        accuracy, equilibrium = (csv.writer(f, lineterminator="\n") for f in (a, e))
        accuracy.writerow("case seed max_volume max_density max_temperature max_pressure max_energy".split())
        equilibrium.writerow("case seed engine samples mean_volume mean_density mean_temperature mean_pressure volume_variance".split())
        for case in ("gas", "liquid"):
            replicas = []
            for seed in SEEDS:
                errors, moments = run(case, seed, Path(tmp), args.lmp)
                accuracy.writerow(errors)
                equilibrium.writerows(moments)
                a.flush()
                e.flush()
                replicas.append([row[4:] for row in moments])
            replicas = np.array(replicas)
            means = replicas.mean(axis=0)
            se = replicas.std(axis=0, ddof=1)/sqrt(len(SEEDS))
            print(case, "means [V, rho, T, P, var(V)]", means, "replica standard errors", se, flush=True)
            if case == "liquid":
                for column in (1, 4):
                    if abs(means[0, column]-means[1, column]) > 5*np.hypot(*se[:, column]):
                        raise AssertionError(f"liquid observable {column} differs between engines")

    ideal_distribution(args.out)


if __name__ == "__main__":
    main()
