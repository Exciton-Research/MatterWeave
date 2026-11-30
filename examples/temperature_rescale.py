#!/usr/bin/env python3
"""Set a scheduled thermal ramp while preserving the mass-center drift."""

import argparse
import json
from pathlib import Path

from matterweave import State
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True));f=frames[-1];p=run.potentials[-1];r=p.response(State(range(len(s.ids)),s.masses,f.positions,f.velocities,s.cell,step=f.step));text=json.dumps(dict(step=f.step,every=p.every,target=p.target(f.step),temperature=r.before.temperature,remove_com=p.remove_com,center_velocity=r.before.center_velocity,kinetic_energy=f.kinetic_energy),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
