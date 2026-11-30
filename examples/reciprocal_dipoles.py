#!/usr/bin/env python3
"""Write a body trajectory with explicitly partial reciprocal multipole forces."""

import argparse
from pathlib import Path
from matterweave import ExtendedXYZWriter
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();run=read_run(args.input);s=run.state
    with ExtendedXYZWriter(args.out) as writer:
        for frame in periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True):writer.write(frame)


if __name__=='__main__':main()
