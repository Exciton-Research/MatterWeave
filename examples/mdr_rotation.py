#!/usr/bin/env python3
"""Rotate and translate MDR confinement with a reproducible surface clock."""

import argparse
import json
from pathlib import Path

from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;p=run.potentials[0];f=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True))[-1];text=json.dumps(dict(step=f.step,positions=f.positions.tolist(),forces=f.forces.tolist(),radii=f.radii.tolist(),wall_count=p.wall_count,particle_properties=p.particle_properties(f)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
