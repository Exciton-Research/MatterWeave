#!/usr/bin/env python3
"""Write YAML trajectory documents from a point or body native run file."""

import argparse
from pathlib import Path
from matterweave import YAMLWriter
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_name('yaml_point.json'));parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();run=read_run(args.input);s=run.state;geometry={} if s.semiaxes is None else dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
    with YAMLWriter(args.out,units='lj') as writer:
        for frame in periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True,**geometry):writer.write(frame,time=frame.step*run.dt,potential_energy=frame.potential_energy,pressure=frame.pressure_tensor)


if __name__=='__main__':main()
