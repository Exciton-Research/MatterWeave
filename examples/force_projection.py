#!/usr/bin/env python3
"""Run ordered plane-force projection and add a final unprojected drive."""

import argparse
import json
from pathlib import Path

from matterweave import velocity_verlet,evaluate
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);state,result=list(velocity_verlet(run.state,run.potentials,run.dt,run.steps,virial=True))[-1];response=run.potentials[2].apply(state,evaluate(state,run.potentials[:2]).forces);text=json.dumps(dict(step=state.step,positions=state.positions,velocities=state.velocities,integration_forces=result.forces,direction=response.direction,mode=response.mode,mechanical_power_change=response.mechanical_power_change),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
