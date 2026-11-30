#!/usr/bin/env python3
"""Thermostat fictitious charges and nuclei with independent heat baths."""

import argparse
import json
from pathlib import Path

from matterweave import kinetic_temperature
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;p=run.potentials[0];frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,potentials=run.potentials,dt=run.dt,steps=run.steps,nvt=run.nvt,pressure=True));f=frames[-1];text=json.dumps(dict(step=f.step,charges=f.charges.tolist(),charge_velocities=f.charge_velocities.tolist(),charge_temperature=p.temperature(f),nuclear_temperature=kinetic_temperature(f),charge_kinetic_energy=f.charge_kinetic_energy,removed_power=p.damping_power(f),expected_bath_power=p.expected_bath_power(f),extended_energy=f.extended_energy),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
