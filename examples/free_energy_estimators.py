#!/usr/bin/env python3
"""Evaluate an exactly enumerable two-state free-energy transformation."""

import argparse
import json
from math import log
from pathlib import Path

from matterweave import bennett_free_energy,free_energy_path,thermodynamic_integration,finite_difference_integration


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();temperature=.7;work=temperature*log(3.);grid=(0.,.1,.4,1.);h=.001;small_work=tuple((2*(value+h)**2+3*(value+h))-(2*value*value+3*value) for value in grid);result=dict(bennett=bennett_free_energy((0.,-work),(0.,work,work,work),temperature),analytic_bennett=-temperature*log(2.),path=free_energy_path(((1.,1.),(2.,2.)),temperature),integration=thermodynamic_integration(grid,tuple(4*value+3 for value in grid)),finite_difference=finite_difference_integration(grid,tuple((value,) for value in small_work),temperature,h));args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
