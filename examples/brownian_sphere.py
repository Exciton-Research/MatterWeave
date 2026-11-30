#!/usr/bin/env python3
"""Write a Brownian spherical director full-precision extended XYZ trajectory from the supplied run."""

import argparse
from pathlib import Path

from matterweave import ExtendedXYZWriter
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();run=read_run(args.input);s=run.state
    frames=periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,charge_velocities=s.charge_velocities,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True,integrator=run.integrator)
    with ExtendedXYZWriter(args.out) as writer:
        for frame in frames:writer.write(frame)


if __name__=='__main__':main()
