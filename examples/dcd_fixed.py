#!/usr/bin/env python3
"""Write compact fixed-atom coordinates and a runnable last-frame import."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from matterweave import State,Cell,write_dcd,read_dcd,read_dcd_header


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.parent.mkdir(parents=True,exist_ok=True);state=State((13,4,27),(1.,2.,3.),((1.,1.,1.),(2.,1.5,1.),(3.,2.,1.3)),((0.,)*3,)*3,Cell((8.,9.,10.),(.2,-.1,.3)));frames=tuple(replace(state,step=i,positions=(state.positions[0],(2.+.1*i,1.5,1.),state.positions[2])) for i in range(3));write_dcd(args.out,frames,fixed_ids=(13,27),dt=.001);header=read_dcd_header(args.out);snapshot=read_dcd(args.out,frame=2,template=state);run=args.out.with_suffix('.json');run.write_text(json.dumps(dict(version=1,system=dict(format='dcd',file=args.out.name,frame=2,masses=snapshot.state.masses,types=snapshot.state.types,periodic=state.cell.periodic),dt=.001,steps=4,potentials=[dict(style='lennard_jones',epsilon=.4,sigma=1.,cutoff=3.)]),indent=2)+'\n');print(json.dumps(dict(file=str(args.out),run_input=str(run),frames=header.frame_count,fixed_atom_count=header.fixed_atom_count,free_atom_indices=header.free_atom_indices,positions=snapshot.state.positions),indent=2))


if __name__=='__main__':main()
