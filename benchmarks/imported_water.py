"""Import and simulate LAMMPS's 4500-atom water snapshot with native forces.

The reference reads the unchanged source file using LAMMPS real units.
Native inputs explicitly convert charge, velocity and time to consistent
units (kcal/mol, Angstrom, amu). Harmonic bonds/angles remain flexible here;
no SHAKE/RATTLE is applied to either side of this comparison.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from math import erfc,pi,sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import LennardJonesMixture,PPPM,SpecialBonds,TypedAngles,TypedBonds,read_lammps_data
from matterweave.array_md import periodic_md
from matterweave.array_md import _Bins
from benchmarks.native_physics import reference


def erfc_difference(state,alpha,cutoff):
    """Exact erfc minus LAMMPS ewald_const.h's polynomial approximation.

    This diagnoses the reference's known real-space approximation. It does
    not alter either engine's simulation or suppress raw comparison errors.
    """
    positions,box,q = np.array(state.positions),np.array(state.cell.lengths),np.array(state.charges)
    bins = _Bins(positions,box,cutoff)
    energy,forces,virial = 0.,np.zeros_like(positions),np.zeros((3,3))
    for start in range(0,len(positions),1024):
        owners = np.arange(start,min(start+1024,len(positions)))
        row,second = bins.neighbors(positions,owners,cutoff,half=True)
        first = owners[row]
        delta = positions[first]-positions[second]
        delta -= box*np.rint(delta/box)
        squared = np.einsum('ni,ni->n',delta,delta)
        radius = np.sqrt(squared)
        x = alpha*radius
        t = 1/(1+.3275911*x)
        approximate = t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*np.exp(-x*x)
        exact = np.fromiter((erfc(v) for v in x),float,count=len(x))
        value = q[first]*q[second]*(exact-approximate)/radius
        energy += float(np.sum(value))
        # LAMMPS also rounds 2/sqrt(pi) to EWALD_F=1.12837917.
        gaussian = q[first]*q[second]*(2/sqrt(pi)-1.12837917)*alpha*np.exp(-x*x)
        addition = delta*((value+gaussian)/squared)[:,None]
        np.add.at(forces,first,addition)
        np.add.at(forces,second,-addition)
        virial += np.einsum('ni,nj->ij',delta,addition)
    return energy,forces,np.array([virial[i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True,help='LAMMPS examples/rdf-adf/data.spce')
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    imported = read_lammps_data(args.data,atom_style='full')
    source = imported.state
    if len(source.ids) != 4500 or len(imported.topology['Bonds']) != 3000:
        raise ValueError('this benchmark requires the specified 4500-atom SPC/E snapshot')
    native = replace(source,charges=np.array(source.charges)*sqrt(332.06371),
                     velocities=np.array(source.velocities)*48.88821291)
    bonds = imported.rows('Bonds')
    angles = imported.rows('Angles')
    exclusions = SpecialBonds([row[:-1] for row in bonds],[0,0,1],[0,0,1])
    lj = LennardJonesMixture([(1,1,.15535,3.166,12.),(2,2,0.,1.,12.)],mix='arithmetic',
                            special_bonds=exclusions,skin=.5)
    mesh = PPPM(cutoff=12.,alpha=.35,mesh=[96]*3,order=8,special_bonds=exclusions,skin=.5)
    terms = [TypedBonds(bonds,[(1,2000.,1.)]),TypedAngles(angles,[(1,200.,109.47*pi/180)]),mesh]
    commands = ['pair_style lj/cut/coul/long 12.0 12.0','pair_coeff * * 0.0 1.0',
                'pair_coeff 1 1 .15535 3.166','pair_modify shift yes table 0',
                'bond_style harmonic','bond_coeff 1 1000.0 1.0',
                'angle_style harmonic','angle_coeff 1 100.0 109.47',
                'kspace_style ewald 1e-12','kspace_modify gewald .35 kmax/ewald 32 32 32']
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),args.lmp,source,{},commands,.1,5,units='real',
                                data_file=args.data,special='special_bonds lj/coul 0 0 1')
    maximum = np.zeros(5)
    corrected = None
    frames = 0
    started = perf_counter()
    for frame,row,particles in zip(periodic_md(native.positions,native.velocities,native.cell,
        masses=native.masses,types=native.types,charges=native.charges,model=lj,potentials=terms,
        dt=.1/48.88821291,steps=5,pressure=True),thermo,atoms):
        frames += 1
        maximum = np.maximum(maximum,[np.max(abs(frame.positions+imported.origin-particles[:,1:4])),
            np.max(abs(frame.velocities/48.88821291-particles[:,4:7])),
            np.max(abs(frame.forces-particles[:,7:10])),abs(frame.potential_energy-row[1]),
            np.max(abs(np.array(frame.pressure_tensor)*68568.415-row[5:11]))])
        if corrected is None:
            difference = erfc_difference(native,.35,12.)
            corrected = dict(energy=abs(frame.potential_energy-row[1]-difference[0]),
                force=float(np.max(abs(frame.forces-particles[:,7:10]-difference[1]))),
                pressure=float(np.max(abs(np.array(frame.pressure_tensor)*68568.415-row[5:11]-
                    difference[2]*68568.415/native.cell.volume))),
                erfc_energy_difference=difference[0])
    elapsed = perf_counter()-started
    if frames != 6:
        raise AssertionError(f'expected six water frames, received {frames}')
    if maximum[0] > 1e-7 or maximum[2] > 2e-4 or maximum[3]/4500 > 1e-5 or maximum[4] > .02:
        raise AssertionError(f'imported water trajectory: {maximum}')
    if corrected['energy'] > 2e-5 or corrected['force'] > 1e-6 or corrected['pressure'] > 1e-4:
        raise AssertionError(f'water residual after independently calculated erfc difference: {corrected}')
    args.out.mkdir(parents=True,exist_ok=True)
    output = dict(particles=4500,molecules=1500,bonds=len(bonds),angles=len(angles),frames=frames,
        timestep_fs=.1,max_position_A=maximum[0],max_velocity_A_per_fs=maximum[1],
        max_force_kcal_per_mol_A=maximum[2],max_energy_kcal_per_mol=maximum[3],max_pressure_atm=maximum[4],
        native_elapsed_seconds=elapsed,source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        static_residual_after_erfc_difference=corrected,
        source=str(args.data),mesh=[96]*3,order=8,alpha_per_A=.35,cutoff_A=12.,
        python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
        notes='Flexible harmonic water comparison; LAMMPS reads the unchanged source file in real units. '
              'Native charge, time and velocity conversion is explicit. '
              'Source coordinates include nonzero origin and image flags. LAMMPS is only a development reference. '
              'Raw errors include its erfc polynomial approximation, independently diagnosed at frame zero. '
              'LAMMPS Coulomb pair lookup tables are disabled to isolate that approximation.')
    (args.out/'water.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__ == '__main__':
    main()
