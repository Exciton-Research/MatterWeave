"""Imported PDB/XYZ dynamics with explicit parameters versus source LAMMPS."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,State
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.protocol import run_protocol
from matterweave.runfile import read_run
from benchmarks.native_physics import reference


def atom(serial,element,position,charge):
    prefix = f'HETATM{serial:5d} {element:<4} MOL A{1:4d}    '
    assert len(prefix) == 30
    return prefix+''.join(f'{v:8.3f}' for v in position)+f'{1.:6.2f}{0.:6.2f}'+10*' '+f'{element:>2}{charge:>2}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    xyz,pdb = args.out/'ions.xyz',args.out/'ions.pdb'
    xyz.write_text('2\nfirst ion geometry\nNa 1 2 3\nCl 2.1 2 3\n2\nsecond ion geometry\nNa 1 2 3\nCl 2.3 2 3\n')
    pdb.write_text('CRYST1    8.000    9.000   10.000  90.00  90.00  90.00 P 1           1\n'+
        'MODEL        1\n'+atom(7,'Na',(1.,2.,3.),'1+')+atom(9,'Cl',(2.1,2.,3.),'1-')+'ENDMDL\n'+
        'MODEL        2\n'+atom(7,'Na',(1.,2.,3.),'1+')+atom(9,'Cl',(2.3,2.,3.),'1-')+'ENDMDL\n'+
        'CONECT    7    9\nCONECT    9    7\n')
    records = []
    for kind,path in (('xyz',xyz),('pdb',pdb)):
        for frame in (0,1):
            system = dict(file=path.name,format=kind,mass_by_element=[['Na',23.],['Cl',35.45]],
                          type_by_element=[['Na',1],['Cl',2]])
            system['frame' if kind == 'xyz' else 'model'] = frame if kind == 'xyz' else frame+1
            bond = dict(style='typed_bonds',coefficients=[[1,2.,1.]])
            bond.update(topology='system') if kind == 'pdb' else bond.update(bonds=[[0,1,1]])
            data = dict(version=1,system=system,box=[8.,9.,10.],periodic=[True,True,True],
                charges=[1.,-1.],dt=.0001,potentials=[dict(style='coulomb',cutoff=3.5),bond],
                stages=[dict(name='production',steps=6)])
            name = f'{kind}-{frame}'
            source = args.out/(name+'.json')
            source.write_text(json.dumps(data,indent=2)+'\n')
            run = read_run(source)
            x = ((1.,2.,3.),(2.3 if frame else 2.1,2.,3.))
            expected = State((0,1),(23.,35.45),x,((0.,0.,0.),)*2,Cell((8.,9.,10.)),types=(1,2),charges=(1.,-1.))
            if run.state != expected:
                raise AssertionError(('coordinate import',name,run.state))
            commands = ['pair_style coul/cut 3.5','pair_coeff * *','bond_style harmonic','bond_coeff 1 1 1']
            with TemporaryDirectory() as tmp:
                thermo,atoms = reference(Path(tmp),args.lmp,expected,dict(bonds=[(0,1,1)]),commands,.0001,6)
            frames = list(run_protocol(run,pressure=True))
            maximum = np.zeros(4)
            for f,t,a in zip(frames,thermo,atoms):
                maximum = np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
                    abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
            if max(maximum) > 3e-13:
                raise AssertionError(('imported dynamics',name,maximum))
            checkpoint = args.out/(name+'.npz')
            save_checkpoint(checkpoint,frames[2])
            # Check the embedded protocol with source coordinates unavailable.
            moved = path.with_suffix(path.suffix+'.saved')
            path.rename(moved)
            try:
                actual = list(restart(checkpoint,steps=None,pressure=True))
            finally:
                moved.rename(path)
            if len(actual) != len(frames)-2:
                raise AssertionError('restart count')
            for a,b in zip(actual,frames[2:]):
                for key in ('positions','velocities','forces'):
                    np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            row = dict(case=name,exact_import=True,exact_restart=True,frames=len(frames),
                **dict(zip(('max_position','max_force','max_energy','max_pressure'),map(float,maximum))))
            print(json.dumps(row),flush=True)
            records.append(row)
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (xyz,pdb)},
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial base/MOLECULE',
        conventions='Masses, particle types, Coulomb charges and bond coefficients are explicit reduced-unit inputs. '
            'XYZ does not assign charges or infer bonds. PDB formal charges and CONECT are independently parsed; '
            'run-file explicit charges preserve the same model for both formats. No automatic force field, '
            'solvation, missing atom construction or element mass inference is performed.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
