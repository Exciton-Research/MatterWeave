#!/usr/bin/env python3
"""Balance electric forcing while retaining a prescribed initial mass flow."""

import argparse
from dataclasses import replace
import json
from math import fsum
from pathlib import Path

from matterweave import evaluate
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def momentum(masses,velocities):return tuple(fsum(m*v[k] for m,v in zip(masses,velocities)) for k in range(3))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;f=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True))[-1];snapshot=replace(s,positions=f.positions,velocities=f.velocities,step=f.step);before=evaluate(snapshot,run.potentials[:-1]);response=run.potentials[-1].apply(snapshot,before.forces);text=json.dumps(dict(step=f.step,initial_momentum=momentum(s.masses,s.velocities),final_momentum=momentum(s.masses,f.velocities),applied_acceleration=response.applied_acceleration,applied_force=response.applied_force,instantaneous_power=response.mechanical_power_change,positions=f.positions.tolist(),forces=f.forces.tolist()),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
