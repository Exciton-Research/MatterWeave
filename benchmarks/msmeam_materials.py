"""Native MS-MEAM hydrogen/gallium physics and trajectories versus LAMMPS."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import MSMEAM,Cell,State,evaluate,NoseHoover,IsotropicNPT
from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2
from benchmarks.meam_materials import FCC,compare,crystal
from benchmarks.native_physics import reference


def commands(library,elements,parameters=None):
    parameter = 'NULL' if parameters is None else '"'+str(parameters)+'"'
    return ['pair_style meam/ms',f'pair_coeff * * "{library}" '+' '.join(elements)+
            ' '+parameter+' '+' '.join(elements)]


def legacy_mixed_reference(lmp,state,rows):
    rows = [rows[0][:-1]+(1,),rows[1]]
    term = MSMEAM(rows,(('augt1',(),0),('mixture_ref_t',(),1)))
    actual = evaluate(state,[term])
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        library,parameters = directory/'library.msmeam',directory/'parameters.msmeam'
        library.write_text('\n'.join(' '.join(str(int(v)) if k in (3,24) else str(v)
            for k,v in enumerate(row)) for row in rows)+'\n')
        parameters.write_text('augt1=0\nmixture_ref_t=1\n')
        cmd = commands(library,('H','Ga4'),parameters)
        thermo,atoms = reference(directory,lmp,state,{},cmd,.0001,0,units='metal')
        energies,energy_error = [],abs(actual.energy-thermo[0,1])
        for sign in (-1,1):
            x = np.array(state.positions)
            x[0,0] += sign*1e-5
            shifted = replace(state,positions=x)
            row,_ = reference(directory,lmp,shifted,{},cmd,.0001,0,units='metal')
            energies.append(row[0,1])
            energy_error = max(energy_error,abs(evaluate(shifted,[term]).energy-row[0,1]))
        derivative = -(energies[1]-energies[0])/2e-5
        native_error = abs(actual.forces[0][0]-derivative)
        reference_error = abs(atoms[0][0,7]-derivative)
        if energy_error > 1e-11 or native_error > 1e-6 or reference_error < 1.:
            raise AssertionError('MS-MEAM legacy reference-normalization derivative diagnostic')
        return dict(max_energy_difference=energy_error,native_force_error=native_error,
            lammps_force_error=reference_error,native_force=actual.forces[0][0],
            lammps_force=float(atoms[0][0,7]),negative_lammps_energy_derivative=derivative,
            convention='For mixture_ref_t=1 and a noncubic positive-ibar element, native forces differentiate the raw density-weight sums in the reference normalization. The matched LAMMPS implementation omits those derivatives.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root = args.potentials.resolve()
    library,parameters = root/'library.msmeam',root/'HGa.msmeam'
    results = []
    hydrogen = MSMEAM.from_files(library,elements=('H',))
    positions = np.array([np.array([i,j,k])*6.+[2.,2.,2.]+[shift,0.,0.]
                         for i in range(2) for j in range(2) for k in range(2) for shift in (0.,.741)])
    velocity = np.random.default_rng(81).normal(0.,.1,positions.shape)
    state = State(range(16),[hydrogen.masses[0]*AMU_TO_EV_PS2_PER_A2]*16,positions,velocity,Cell([16.]*3))
    cmd = commands(library,('H',))+['mass 1 1.0079']
    results.append(compare('hydrogen-dimers',state,hydrogen,cmd,args.lmp,args.out,4))
    dimer = State([0,1],[1.,1.],[(0.,0.,0.),(.741,0.,0.)],[(0.,0.,0.)]*2)
    dimer_energy = evaluate(dimer,[hydrogen]).energy
    if abs(dimer_energy+4.47) > 2e-6:
        raise AssertionError('MS-MEAM hydrogen cohesive energy')

    gallium = MSMEAM.from_files(library,elements=('Ga4',))
    state = crystal(gallium,4.247)
    cmd = commands(library,('Ga4',))+['mass 1 69.723']
    results.append(compare('gallium',state,gallium,cmd,args.lmp,args.out,4))
    perfect = [(np.array([i,j,k])+b+.1)*4.247 for i in range(3) for j in range(3) for k in range(3) for b in FCC]
    gallium_energy = evaluate(replace(state,positions=perfect),[gallium]).energy/108.
    if abs(gallium_energy+2.897) > 3e-9:
        raise AssertionError('MS-MEAM gallium cohesive energy')
    results.append(compare('gallium-npt',state,gallium,cmd,args.lmp,args.out,4,npt=IsotropicNPT(.005,.0001,.1,1.)))

    mixed = MSMEAM.from_files(library,parameters,elements=('H','Ga4'))
    cmd = commands(library,('H','Ga4'),parameters)+['mass 1 1.0079','mass 2 69.723']
    for skew,name in ((False,'hydrogen-gallium'),(True,'hydrogen-gallium-triclinic')):
        state = crystal(mixed,4.247,skew=skew)
        results.append(compare(name,state,mixed,cmd,args.lmp,args.out,4))
    results.append(compare('hydrogen-gallium-nvt',state,mixed,cmd,args.lmp,args.out,4,nvt=NoseHoover(.005,.1)))

    rows = mixed.library
    state = State(range(4),np.array([1.0079,69.723,1.0079,69.723])*AMU_TO_EV_PS2_PER_A2,
        [(1.,1.,1.),(3.6,1.,1.),(2.3,2.94,1.1),(4.8,3.1,1.8)],np.zeros((4,3)),Cell([20.]*3),types=[1,2,1,2])
    variants = [('reference-'+lattice,[('lattce',(1,2),lattice)])
                for lattice in ('fcc','bcc','hcp','dia','dia3','dim','b1','b2','c11','l12','ch4','lin','zig','tri','sc')]
    variants += [('l12-2nn',[('lattce',(1,2),'l12'),('nn2',(1,2),1),('Cmin',(1,1,1),.4),
                ('Cmin',(1,1,2),.5),('Cmin',(2,2,1),.4)]),
        ('zig-theta',[('lattce',(1,2),'zig'),('theta',(1,2),110.)]),
        ('tri-theta',[('lattce',(1,2),'tri'),('theta',(1,2),110.)]),
        ('dynamic-background',[('bkgd_dyn',(),1)]),('negative-embedding',[('emb_lin_neg',(),1)])]
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'parameters.msmeam'
        for name,records in variants:
            records = [('augt1',(),0)]+records
            path.write_text('\n'.join(key+('('+','.join(map(str,indices))+')' if indices else '')+
                ' = '+(repr(value) if isinstance(value,str) else str(value)) for key,indices,value in records)+'\n')
            term = MSMEAM(rows,records)
            cmd = commands(library,('H','Ga4'),path)+['mass 1 1.0079','mass 2 69.723']
            results.append(compare(name,state,term,cmd,args.lmp,args.out))
    legacy = legacy_mixed_reference(args.lmp,state,rows)
    print(json.dumps(dict(legacy_mixed_reference=legacy)),flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='22 Jul 2025 Update 4',comparisons=results,
        analytic_hydrogen_dimer_energy=dimer_energy,expected_hydrogen_dimer_energy=-4.47,
        analytic_gallium_cohesive_energy_per_atom=gallium_energy,expected_gallium_cohesive_energy_per_atom=-2.897,
        legacy_mixed_reference=legacy,
        potential_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (library,parameters)},
        conventions='Native primary minus secondary angular invariants; ialloy=1; 25-column MS-MEAM library; conventional screened Rose pair construction and metal-unit conversions.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
