#!/usr/bin/env python3
"""Inspect and rescale translational thermal motion in a prepared flow State."""

import argparse
import json
from pathlib import Path

from matterweave import CellFlow,flow_velocity_bias,flow_kinetics,flow_temperature_rescaling
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_suffix('.json'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--target',type=float,default=.03);parser.add_argument('--remove-com',action='store_true');args=parser.parse_args();run=read_run(args.input);models=[p for p in run.potentials if isinstance(p,CellFlow)]
    if len(models)!=1:raise ValueError('this example requires one cell_flow model')
    flow=models[0];before=flow_kinetics(run.state,flow,remove_com=args.remove_com);scaled=flow_temperature_rescaling(run.state,flow,args.target,remove_com=args.remove_com)
    result=dict(ids=before.ids,velocity_gradient=flow.velocity_gradient,bias_velocities=flow_velocity_bias(run.state,flow),before=dict(temperature=before.temperature,energy=before.energy,tensor=before.tensor,degrees_of_freedom=before.degrees_of_freedom),after=dict(temperature=scaled.after.temperature,energy=scaled.after.energy,tensor=scaled.after.tensor),factor=scaled.factor,rescaled_velocities=scaled.state.velocities);args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
