"""Imported 1500-molecule rigid SPC/E water with native PPPM, RATTLE and NVT.

Write a complete, self-contained JSON run file, run it through the native
workflow, and verify distance/velocity constraints and exact continuation.
All physical-unit conversions are explicit, as in imported_water.py.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from math import pi,sin,sqrt
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from matterweave import (LennardJonesMixture,PPPM,Rattle,SpecialBonds,kinetic_temperature,read_lammps_data)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.native import potential_spec,split_potentials
from matterweave.runfile import read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=50)
    args = parser.parse_args()
    if args.steps < 4:
        parser.error('steps must be at least four')
    imported = read_lammps_data(args.data,atom_style='full')
    state = imported.state
    if len(state.ids) != 4500 or set(state.types) != {1,2}:
        raise ValueError('this benchmark requires LAMMPS examples/rdf-adf/data.spce')
    bonds,angles = imported.rows('Bonds'),imported.rows('Angles')
    edges = [row[:-1] for row in bonds]
    special = SpecialBonds(edges,[0,0,1],[0,0,1])
    lj = LennardJonesMixture([(1,1,.15535,3.166,12.),(2,2,0.,1.,12.)],mix='arithmetic',
                            special_bonds=special,skin=.5)
    mesh = PPPM(cutoff=12.,alpha=.35,mesh=[96]*3,order=8,special_bonds=special,skin=.5)
    lengths = [(i,j,1.) for i,j in edges]
    lengths.extend((i,k,2*sin(109.47*pi/360)) for i,_,k,_ in angles)
    constraints = Rattle(lengths)
    velocity = np.array(state.velocities)*48.88821291
    projected,_ = constraints.positions(state.positions,state.positions,velocity,state.masses,
                                        state.cell,1/48.88821291,range(len(state.ids)))
    velocity = np.array(constraints.velocities(projected,velocity,state.masses,state.cell,
                                              1/48.88821291,range(len(state.ids))))
    # Initialize at exactly 300 K after removing the constrained components.
    kinetic = .5*np.sum(np.array(state.masses)[:,None]*velocity**2)
    if kinetic == 0:
        velocity = np.random.default_rng(42).normal(size=velocity.shape)/np.sqrt(np.array(state.masses)[:,None])
        velocity -= np.sum(np.array(state.masses)[:,None]*velocity,axis=0)/sum(state.masses)
        velocity = np.array(constraints.velocities(projected,velocity,state.masses,state.cell,
                                                  1/48.88821291,range(len(state.ids))))
        kinetic = .5*np.sum(np.array(state.masses)[:,None]*velocity**2)
    velocity *= sqrt(.5*(3*len(state.ids)-len(lengths))*.0019872067*300/kinetic)
    spec = dict(version=1,**imported.run_fields())
    spec.update(positions=projected,velocities=velocity.tolist(),
        charges=(np.array(state.charges)*sqrt(332.06371)).tolist(),
        potentials=[potential_spec(lj),potential_spec(mesh)],constraints=asdict(constraints),
        nvt=dict(temperature=.0019872067*300,tdamp=100/48.88821291),dt=1/48.88821291,steps=args.steps)
    args.out.mkdir(parents=True,exist_ok=True)
    source = args.out/'rigid-water.json'
    source.write_text(json.dumps(spec,separators=(',',':'))+'\n')
    run = read_run(source)
    started = perf_counter()
    frames = []
    indices = np.array([(i,j) for i,j,_ in lengths])
    targets = np.array([length for _,_,length in lengths])
    max_distance = max_velocity = 0.
    checkpoint = args.out/'rigid-water.npz'
    split = args.steps//2
    for frame in periodic_md(run.state.positions,run.state.velocities,run.state.cell,
        masses=run.state.masses,types=run.state.types,charges=run.state.charges,nvt=run.nvt,
        constraints=run.constraints,dt=run.dt,steps=run.steps,pressure=True,**split_potentials(run.potentials)):
        delta = frame.positions[indices[:,0]]-frame.positions[indices[:,1]]
        delta -= frame.settings.box*np.rint(delta/frame.settings.box)
        relative = frame.velocities[indices[:,0]]-frame.velocities[indices[:,1]]
        max_distance = max(max_distance,float(np.max(abs(np.linalg.norm(delta,axis=1)-targets))))
        max_velocity = max(max_velocity,float(np.max(abs(np.einsum('ni,ni->n',delta,relative)))))
        if frame.step == split:
            save_checkpoint(checkpoint,frame)
        frames.append(frame)
        if frame.step % 10 == 0:
            print(f'Rigid water step {frame.step}: {kinetic_temperature(frame)/.0019872067:.6f} K',flush=True)
    elapsed = perf_counter()-started
    continued = list(restart(checkpoint,steps=args.steps-split,pressure=True))
    if len(frames) != args.steps+1 or len(continued) != len(frames[split:]):
        raise AssertionError('incomplete rigid-water trajectory')
    for actual,expected in zip(continued,frames[split:]):
        for name in ('positions','velocities','forces','constraint_forces'):
            np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name))
        if actual.pressure_tensor != expected.pressure_tensor or actual.extended_energy != expected.extended_energy:
            raise AssertionError('rigid-water diagnostics changed on restart')
    if max_distance > 2e-12 or max_velocity > 2e-10:
        raise AssertionError(f'constraint residual: {max_distance}, {max_velocity}')
    extended = [f.extended_energy for f in frames]
    result = dict(particles=4500,molecules=1500,constraints=len(lengths),
        removed_degrees_of_freedom=frames[0].removed_dof,
        active_degrees_of_freedom=3*4500-frames[0].removed_dof,
        frames=len(frames),timestep_fs=1.,elapsed_seconds=elapsed,checkpoint_continuation_exact=True,
        max_distance_error_A=max_distance,max_r_dot_v_native=max_velocity,
        initial_temperature_K=kinetic_temperature(frames[0])/.0019872067,
        final_temperature_K=kinetic_temperature(frames[-1])/.0019872067,
        max_extended_energy_drift_per_atom_kcal_per_mol=max(abs(v-extended[0]) for v in extended)/4500,
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
        notes='Native PPPM/RATTLE/NVT composition and restart validation. '
              'This short trajectory is not an equilibrium-property measurement. '
              'The saved run file is self-contained and uses kcal/mol, Angstrom, amu and the consistent native time unit.')
    (args.out/'rigid-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
