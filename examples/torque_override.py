#!/usr/bin/env python3
"""Run mixed finite particles with partial torque replacement and a later drive."""

import argparse
import json
from pathlib import Path

from matterweave import velocity_verlet
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);state,result=list(velocity_verlet(run.state,run.potentials,run.dt,run.steps,virial=True))[-1];text=json.dumps(dict(step=state.step,positions=state.positions,angular_momenta=state.angular_momenta,quaternions=state.quaternions,integration_torques=result.torques),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
