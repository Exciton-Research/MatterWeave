#!/usr/bin/env python3
"""Write force-free/limited trajectories with actual force and event diagnostics."""

import argparse
import json
from pathlib import Path
from matterweave import ExtendedXYZWriter,DisplacementLimitedIntegrator,displacement_limit_events
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_name('displacement_limited.json'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--diagnostics',type=Path);args=parser.parse_args();run=read_run(args.input);s=run.state;rows=[]
    frames=periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,integrator=run.integrator,dt=run.dt,steps=run.steps,pressure=True)
    with ExtendedXYZWriter(args.out) as writer:
        for frame in frames:writer.write(frame);rows.append(dict(step=frame.step,kinetic_energy=frame.kinetic_energy,forces=frame.forces.tolist(),limit_events=displacement_limit_events(frame) if isinstance(run.integrator,DisplacementLimitedIntegrator) else None))
    if args.diagnostics:args.diagnostics.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
