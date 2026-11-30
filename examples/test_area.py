#!/usr/bin/env python3
"""Evaluate finite test-area work for an exactly solvable harmonic pair."""

import argparse
import json
from pathlib import Path

from matterweave import State,Cell,HarmonicBonds,test_area_perturbation,test_area_tension


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();state=State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,Cell((8.,9.,10.)));pair=HarmonicBonds(((0,1),),2.,0.);scale=1.0005;observation=test_area_perturbation(state,[pair],.7,plane='yz',scale_factor=scale);result=dict(delta_energy=observation.delta_energy,analytic_delta_energy=1/scale**2-1,delta_area=observation.delta_area,log_factor=observation.log_factor,perturbed_positions=observation.state.positions,perturbed_cell=observation.state.cell.lengths,tension=test_area_tension((observation.delta_energy,)*3,.7,observation.delta_area),small_area_tension=-2/90);args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
