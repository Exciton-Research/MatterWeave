#!/usr/bin/env python3
"""Run viscous spin drag and report its rotational energy and current power."""

import argparse
import json
from pathlib import Path

from matterweave import velocity_verlet
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path);args=parser.parse_args();run=read_run(args.input);state=list(velocity_verlet(run.state,run.potentials,run.dt,run.steps))[-1][0];model=run.potentials[0];text=json.dumps(dict(step=state.step,initial_rotational_energy=run.state.rotational_kinetic_energy,final_rotational_energy=state.rotational_kinetic_energy,angular_velocities=state.angular_velocities,torques=model.evaluate(state).torques,removed_power=model.dissipation_rate(state)),indent=2)+'\n'
    if args.out:args.out.write_text(text)
    else:print(text,end='')


if __name__=='__main__':main()
