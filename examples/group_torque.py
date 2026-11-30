#!/usr/bin/env python3
"""Drive collective rotation through center forces and inspect its response."""

import argparse
import json
from pathlib import Path

from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;f=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True))[-1];response=run.potentials[0].response(f);text=json.dumps(dict(step=f.step,requested_torque=response.requested_torque,applied_torque=response.applied_torque,residual_torque=response.residual_torque,angular_velocity=response.angular_velocity,instantaneous_power=response.power,inertia_rank=response.rank,positions=f.positions.tolist(),forces=f.forces.tolist()),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
