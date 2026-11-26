"""Native CHARMM forces and dynamics for LAMMPS's solvated 2004-atom peptide.

LAMMPS reads the unchanged source data file in real units. Native execution
uses imported coefficients, energy-switched LJ, Urey-Bradley angles,
weighted 1-4 LJ/Coulomb terms, harmonic impropers and FFT electrostatics.
This comparison uses flexible bonds/angles and NVE on both engines.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from math import atan2,sin,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import HarmonicImpropers,PPPM,State,evaluate,pressure_tensor,read_lammps_data
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.native import potential_spec,split_potentials
from matterweave.runfile import read_run
from matterweave.potentials import _cross,_dot
from benchmarks.imported_water import erfc_difference
from benchmarks.native_physics import reference


def improper_clamp_difference(state,model):
    """Native analytic force minus LAMMPS's harmonic-improper sine clamp.

    The fixture's equilibrium improper angles are zero. This independent
    diagnostic retains raw errors and does not change either simulation.
    """
    forces,virial,count = np.zeros((len(state.ids),3)),np.zeros(6),0
    params = {label:(k,chi0) for label,k,chi0 in model.coefficients}
    index = {pid:i for i,pid in enumerate(state.ids)}
    for *ids,label in model.impropers:
        k,chi0 = params[label]
        if chi0 != 0:
            raise ValueError('this reference clamp diagnostic requires zero equilibrium improper angles')
        i,j,m,n = (index[pid] for pid in ids)
        left,axis,right = state.displacement(i,j),state.displacement(m,j),state.displacement(n,m)
        first,last = _cross(axis,left),_cross(axis,right)
        phi = atan2(sqrt(_dot(axis,axis))*_dot(first,right),_dot(first,last))
        sine = abs(sin(phi))
        if sine >= .001:
            continue
        count += 1
        result = evaluate(state,[HarmonicImpropers([ids],k,chi0)],virial=True)
        fraction = 1-sine/.001
        forces += fraction*np.array(result.forces)
        virial += fraction*np.array(result.virial)
    return forces,virial,count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=10)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error('steps must be at least two')
    args.out.mkdir(parents=True,exist_ok=True)
    imported = read_lammps_data(args.data,atom_style='full')
    state = imported.state
    if len(state.ids) != 2004 or len(imported.topology['Dihedrals']) != 207:
        raise ValueError('this benchmark requires LAMMPS examples/peptide/data.peptide')
    spec = dict(version=1,system=dict(file=str(args.data.resolve()),atom_style='full'),
        potentials=[dict(style='charmm_lj',lammps_coefficients='lj/charmm',inner=8.,cutoff=10.),
                    dict(style='typed_bonds',topology='system',lammps_coefficients='harmonic'),
                    dict(style='urey_bradley_angles',topology='system',lammps_coefficients='charmm'),
                    dict(style='charmm_dihedrals',topology='system',lammps_coefficients='charmm'),
                    dict(style='typed_impropers',topology='system',lammps_coefficients='harmonic')],
        special_bonds=dict(lj=[0,0,0],coul=[0,0,0],bonds='system'))
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'import.json'
        path.write_text(json.dumps(spec))
        run = read_run(path)
    native = replace(run.state,charges=np.array(state.charges)*sqrt(332.06371),
                     velocities=np.array(state.velocities)*48.88821291)
    special = run.potentials[0].special_bonds
    terms = run.potentials+(PPPM(cutoff=10.,alpha=.4,mesh=[96]*3,order=8,special_bonds=special),)
    fields = imported.run_fields()
    fields.update(velocities=native.velocities,charges=native.charges)
    # Preserve only expanded native parameters: neither a future simulation nor
    # its checkpoints need access to the original data file.
    native_spec = dict(version=1,**fields,potentials=[potential_spec(p) for p in terms],
                       dt=.1/48.88821291,steps=args.steps)
    (args.out/'native-peptide.json').write_text(json.dumps(native_spec,separators=(',',':'))+'\n')
    styles = ['pair_style lj/charmm/coul/long 8.0 10.0 10.0','bond_style harmonic',
              'angle_style charmm','dihedral_style charmm','improper_style harmonic']
    commands = ['pair_modify mix arithmetic table 0','kspace_style ewald 1e-12',
                'kspace_modify gewald .4 kmax/ewald 32 32 32']
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),args.lmp,state,{},commands,.1,args.steps,units='real',
            data_file=args.data,special='special_bonds charmm',pre_commands=styles)
    maximum,corrected = np.zeros(5),None
    residual = np.zeros(3)
    clamped_frames = []
    frames = []
    checkpoint = args.out/'native-peptide.npz'
    started = perf_counter()
    for frame,row,particles in zip(periodic_md(native.positions,native.velocities,native.cell,
        masses=native.masses,types=native.types,charges=native.charges,dt=native_spec['dt'],steps=args.steps,
        pressure=True,**split_potentials(terms)),thermo,atoms):
        maximum = np.maximum(maximum,[np.max(abs(frame.positions+imported.origin-particles[:,1:4])),
            np.max(abs(frame.velocities/48.88821291-particles[:,4:7])),
            np.max(abs(frame.forces-particles[:,7:10])),abs(frame.potential_energy-row[1]),
            np.max(abs(np.array(frame.pressure_tensor)*68568.415-row[5:11]))])
        # Compare force laws at identical coordinates, separately from the
        # evolving trajectories. Legacy improper clipping changes trajectories.
        aligned = State(native.ids,native.masses,particles[:,1:4]-imported.origin,
            particles[:,4:7]*48.88821291,native.cell,types=native.types,charges=native.charges)
        same = evaluate(aligned,terms,virial=True)
        difference = erfc_difference(aligned,.4,10.)
        clamp_force,clamp_virial,count = improper_clamp_difference(aligned,run.potentials[-1])
        errors = [abs(same.energy-row[1]-difference[0]),
            float(np.max(abs(np.array(same.forces)-particles[:,7:10]-difference[1]-clamp_force))),
            float(np.max(abs(np.array(pressure_tensor(aligned,same))*68568.415-row[5:11]-
                            (difference[2]+clamp_virial)*68568.415/native.cell.volume)))]
        residual = np.maximum(residual,errors)
        if corrected is None:
            corrected = dict(zip(('energy','force','pressure'),errors))
        if count:
            clamped_frames.append(dict(step=frame.step,impropers=count))
        if frame.step == args.steps//2:
            save_checkpoint(checkpoint,frame)
        frames.append(frame)
    elapsed = perf_counter()-started
    if len(frames) != args.steps+1:
        raise AssertionError('incomplete native peptide trajectory')
    if maximum[0] > 5e-8 or maximum[3]/2004 > 1e-5 or maximum[4] > .05:
        raise AssertionError(f'peptide raw trajectory error: {maximum}; static residual: {corrected}')
    if residual[0] > 1e-5 or residual[1] > 3e-7 or residual[2] > 1e-4:
        raise AssertionError(f'peptide same-position residual after reference approximations: {residual}')
    continued = list(restart(checkpoint,steps=args.steps-args.steps//2,pressure=True))
    if len(continued) != len(frames[args.steps//2:]):
        raise AssertionError('incomplete resumed peptide trajectory')
    for actual,expected in zip(continued,frames[args.steps//2:]):
        np.testing.assert_array_equal(actual.positions,expected.positions)
        np.testing.assert_array_equal(actual.velocities,expected.velocities)
        np.testing.assert_array_equal(actual.forces,expected.forces)
        if actual.pressure_tensor != expected.pressure_tensor:
            raise AssertionError('peptide pressure changed on restart')
    result = dict(particles=2004,bonds=1365,angles=786,dihedrals=207,impropers=12,
        frames=len(frames),timestep_fs=.1,elapsed_seconds=elapsed,checkpoint_continuation_exact=True,
        max_position_A=maximum[0],max_velocity_A_per_fs=maximum[1],max_force_kcal_per_mol_A=maximum[2],
        max_energy_kcal_per_mol=maximum[3],max_pressure_atm=maximum[4],
        static_residual_after_erfc_difference=corrected,
        max_same_position_residual=dict(zip(('energy','force','pressure'),residual)),
        frames_with_lammps_improper_clamp=clamped_frames,
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
        notes='Flexible, fixed-cell NVE comparison. LAMMPS reads the unchanged real-unit data file. '
              'Raw errors include its erfc/Gaussian approximations and legacy improper sine clamp. '
              'All force laws are additionally compared at identical reference coordinates, with those effects diagnosed independently. '
              'Native force gradients, all six virials and restart behavior are checked separately. '
              'This short comparison does not establish equilibrium biomolecular properties.')
    (args.out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
