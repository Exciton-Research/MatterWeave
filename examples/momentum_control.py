#!/usr/bin/env python3
"""Remove collective momentum at scheduled completed steps."""

import argparse
import json
from pathlib import Path

from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True));f=frames[-1];p=run.potentials[-1];text=json.dumps(dict(step=f.step,every=p.every,linear=p.linear,angular=p.angular,rescale=p.rescale,initial_kinetic_energy=frames[0].kinetic_energy,final_kinetic_energy=f.kinetic_energy,final_velocities=f.velocities.tolist()),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
