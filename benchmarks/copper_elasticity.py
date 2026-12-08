#!/usr/bin/env python3
"""Matched native/LAMMPS static copper equation of state and elastic response."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks.native_physics import reference
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import Cell, EAM, State, evaluate
from matterweave.pressure import pressure_tensor

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"benchmarks/protocols/copper-protocol.json"
GPA = 160.2176634
LAMMPS_PRESSURE = 1.6021765e6


def state_for(side, lattice, strain="base", amount=0., jitter=False):
    basis = np.array(((0., 0., 0.), (0., .5, .5), (.5, 0., .5), (.5, .5, 0.)))
    positions = np.array([b+c for c in np.ndindex((side,)*3) for b in basis])*lattice
    if jitter:
        positions += np.random.default_rng(321).uniform(-.01, .01, positions.shape)
    deformation = np.eye(3)
    if strain == "isotropic":
        deformation *= 1+amount
    elif strain == "uniaxial_x":
        deformation[0, 0] += amount
    elif strain == "simple_xy_shear":
        deformation[0, 1] += amount
    elif strain != "base":
        raise ValueError("unsupported strain")
    lengths = tuple(np.diag(deformation)*side*lattice)
    tilts = (deformation[0, 1]*side*lattice, 0., 0.)
    positions = positions@deformation.T
    return State(tuple(range(len(positions))), (63.55,)*len(positions), positions,
                 np.zeros_like(positions), Cell(lengths, tilts), types=(1,)*len(positions))


def native(state, model):
    result = evaluate(state, [model], virial=True)
    return result, np.array(pressure_tensor(state, result))


def elastic_constants(values, volume, amplitude):
    """Independent stress slopes and energy curvatures; pressure is compressive."""
    base = values["base"]
    iso_minus, iso_plus = values["isotropic", -1], values["isotropic", 1]
    x_minus, x_plus = values["uniaxial_x", -1], values["uniaxial_x", 1]
    shear_minus, shear_plus = values["simple_xy_shear", -1], values["simple_xy_shear", 1]
    stress = dict(C11=-(x_plus[1][0]-x_minus[1][0])/(2*amplitude),
                  C12=-(x_plus[1][1]-x_minus[1][1])/(2*amplitude),
                  C44=-(shear_plus[1][3]-shear_minus[1][3])/(2*amplitude),
                  B=-np.mean(iso_plus[1][:3]-iso_minus[1][:3])/(6*amplitude))
    def curvature(minus, plus, factor):
        return (plus[0]+minus[0]-2*base[0])/(factor*volume*amplitude**2)
    energy = dict(C11=curvature(x_minus, x_plus, 1), C44=curvature(shear_minus, shear_plus, 1),
                  B=curvature(iso_minus, iso_plus, 9))
    energy["C12"] = (3*energy["B"]-energy["C11"])/2
    return {label: {key: float(value*GPA) for key, value in row.items()} for label, row in (("stress_GPa", stress), ("energy_GPa", energy))}


def young_modulus(constants, direction):
    c11, c12, c44 = (constants[key] for key in ("C11", "C12", "C44"))
    denominator = (c11-c12)*(c11+2*c12)
    s11, s12, s44 = (c11+c12)/denominator, -c12/denominator, 1/c44
    n = np.asarray(direction, dtype=float)
    n /= np.linalg.norm(n)
    invariant = n[0]**2*n[1]**2+n[1]**2*n[2]**2+n[2]**2*n[0]**2
    return float(1/(s11-2*(s11-s12-s44/2)*invariant))


def collect(out, lmp, potential):
    settings = json.loads(PROTOCOL.read_text())
    for path in (PROTOCOL, Path(__file__)):
        name = str(path.resolve().relative_to(ROOT))
        if subprocess.check_output(["git", "show", "HEAD:"+name], cwd=ROOT) != path.read_bytes():
            raise ValueError("commit the copper protocol and program before collection")
    if digest(potential) != settings["potential_sha256"]:
        raise ValueError("potential digest differs from the frozen design")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"environment.json", dict(environment=provenance(), protocol_sha256=digest(PROTOCOL),
               program_sha256=digest(__file__), potential_sha256=digest(potential), lammps_sha256=digest(lmp),
               lammps_version=subprocess.check_output([lmp, "-h"], text=True).splitlines()[1], settings=settings))
    model = EAM.from_funcfl(potential, element="Cu")
    probes = []
    low, high = 3.55, 3.70
    def scalar_pressure(a):
        result, pressure = native(state_for(3, a), model)
        value = float(np.mean(pressure[:3]))
        probes.append(dict(lattice_A=a, pressure_eV_per_A3=value, energy_per_particle=result.energy/108))
        return value
    if scalar_pressure(low)*scalar_pressure(high) >= 0:
        raise ValueError("equilibrium root is not bracketed")
    while high-low >= 1e-9:
        midpoint = (low+high)/2
        if scalar_pressure(midpoint) > 0:
            low = midpoint
        else:
            high = midpoint
    lattice = (low+high)/2
    write_json(out/"equilibrium-probes.json", probes)
    records, elastic, gradients, eos_fits = [], [], [], []
    all_errors = []

    def matched(side, a, strain="base", amount=0., jitter=False):
        state = state_for(side, a, strain, amount, jitter)
        result, pressure = native(state, model)
        folder = out/"raw"/str(len(records))
        folder.mkdir(parents=True)
        thermo, snapshots = reference(folder, lmp, state, {}, ["pair_style eam", f'pair_coeff * * "{potential}"'], .001, 0, units="metal")
        source_pressure = thermo[0, 5:11]/LAMMPS_PRESSURE
        errors = dict(energy_per_particle=abs(result.energy-thermo[0, 1])/len(state.ids),
                      force=float(np.max(np.abs(np.array(result.forces)-snapshots[0][:, 7:10]))),
                      pressure=float(np.max(np.abs(pressure-source_pressure))))
        passed = errors["energy_per_particle"] <= 1e-8 and errors["force"] <= 1e-7 and errors["pressure"] <= 1e-8
        row = dict(index=len(records), particles=len(state.ids), lattice_A=a, strain=strain, amount=amount,
                   jitter=jitter, energy_eV=result.energy, pressure_eV_per_A3=pressure.tolist(),
                   lammps_energy_eV=float(thermo[0, 1]), lammps_pressure_eV_per_A3=source_pressure.tolist(),
                   maximum_force=float(np.max(np.abs(result.forces))), errors=errors, passed=passed)
        records.append(row)
        all_errors.append(errors)
        write_json(folder/"comparison.json", row)
        print(json.dumps(dict(case=row["index"], particles=len(state.ids), strain=strain, passed=passed)), flush=True)
        return (result.energy, pressure), (float(thermo[0, 1]), source_pressure)

    scan = settings["lattice_scan_A"]
    for side in settings["supercells"]:
        for a in np.linspace(scan["lower"], scan["upper"], scan["points"]):
            matched(side, float(a), "base")
        baseline, reference_baseline = matched(side, lattice)
        matched(side, lattice, jitter=True)
        displaced = state_for(side, lattice, jitter=True)
        force = np.array(native(displaced, model)[0].forces)
        checks = []
        for atom in (0, len(displaced.ids)//2):
            for axis in range(3):
                energies = []
                for sign in (-1, 1):
                    x = np.array(displaced.positions, copy=True)
                    x[atom, axis] += sign*1e-5
                    energies.append(native(replace(displaced, positions=x), model)[0].energy)
                numerical = -(energies[1]-energies[0])/2e-5
                checks.append(dict(atom=atom, axis=axis, force=float(force[atom, axis]),
                                   finite_difference=numerical, error=abs(numerical-force[atom, axis])))
        gradients.append(dict(particles=len(displaced.ids), coordinates=checks,
                              passed=all(row["error"] <= 1e-6 for row in checks)))
        local = [row for row in records if row["particles"] == 4*side**3 and row["strain"] == "base"
                 and not row["jitter"] and abs(row["lattice_A"]-lattice) <= .04]
        v0 = lattice**3/4
        volumes = np.array([row["lattice_A"]**3/4 for row in local])
        coefficients = np.polynomial.polynomial.polyfit(volumes-v0, [row["energy_eV"]/row["particles"] for row in local], 3)
        eos_fits.append(dict(particles=4*side**3, points=len(local), bulk_modulus_GPa=float(2*v0*coefficients[2]*GPA)))
        for amplitude in settings["strain_amplitudes"]:
            values, source_values = {"base": baseline}, {"base": reference_baseline}
            for strain in settings["strains"]:
                for sign in (-1, 1):
                    values[strain, sign], source_values[strain, sign] = matched(side, lattice, strain, sign*amplitude)
            volume = (side*lattice)**3
            elastic.append(dict(particles=4*side**3, amplitude=amplitude,
                                native=elastic_constants(values, volume, amplitude),
                                lammps=elastic_constants(source_values, volume, amplitude)))
    primary = next(row["native"]["stress_GPa"] for row in elastic if row["particles"] == 108 and row["amplitude"] == .0001)
    result = dict(protocol_sha256=digest(PROTOCOL), lattice_A=lattice, cases=records, elastic=elastic,
                  primary_GPa=primary, anisotropy=2*primary["C44"]/(primary["C11"]-primary["C12"]),
                  directional_young_GPa={name: young_modulus(primary, vector) for name, vector in (("100", (1,0,0)), ("110", (1,1,0)), ("111", (1,1,1)))},
                  maximum_errors={key: max(row[key] for row in all_errors) for key in all_errors[0]},
                  force_derivatives=gradients, local_eos_fits=eos_fits,
                  passed=all(row["passed"] for row in records) and all(row["passed"] for row in gradients),
                  experimental_context=settings["experiment"], limitations=settings["limitations"])
    write_json(out/"results.json", result)
    with (out/"equation-of-state.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("particles", "lattice_A", "volume_per_particle_A3", "energy_per_particle_eV", "pressure_GPa", "lammps_energy_per_particle_eV"))
        for row in records:
            if row["strain"] == "base" and not row["jitter"]:
                writer.writerow((row["particles"], row["lattice_A"], row["lattice_A"]**3/4, row["energy_eV"]/row["particles"],
                                 np.mean(row["pressure_eV_per_A3"][:3])*GPA, row["lammps_energy_eV"]/row["particles"]))
    if not result["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lmp", type=Path, required=True)
    parser.add_argument("--potential", type=Path, default=lammps_potentials()/"Cu_u3.eam")
    args = parser.parse_args()
    collect(args.out.resolve(), args.lmp.resolve(), args.potential.resolve())


if __name__ == "__main__":
    main()
