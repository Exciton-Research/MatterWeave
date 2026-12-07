#!/usr/bin/env python3
"""PDB export versus the unchanged source converter and independent decimal fields."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from benchmarks.reference_paths import lammps_source
from matterweave import Cell,State,PDBWriter,write_pdb,read_pdb,iter_lammps_dump,ParticleSprings
from matterweave.array_md import periodic_md
from benchmarks.extxyz_import import compare as source_import,analytic
from benchmarks.extxyz_export import motion
from benchmarks.mdr import continuation
from tests.test_projected_minimization import system


def atom_lines(path):return [line for line in path.read_text().splitlines() if line.startswith(('ATOM  ','HETATM'))]


def decimal_coordinate(x):
    with localcontext() as ctx:
        ctx.prec=100
        return float(Decimal.from_float(float(x)).quantize(Decimal('.001'),rounding=ROUND_HALF_EVEN))


def source_controls(args):
    rows=[];converter=lammps_source()/'tools/python/dump2pdb.py';tools=converter.parent/'pizza'
    for name,cell in (('orthogonal',Cell((4.,5.,6.))),('triclinic',Cell((4.,5.,6.),(.6,-.4,.3))),('partial',Cell((4.,5.,6.),(.6,-.4,.3),(True,False,True))),('open',Cell((4.,5.,6.),periodic=(False,)*3))):
        source_import(args,name,cell,save_screen=True);root=args.out/name;raw=[replace(data,state=replace(data.state,cell=cell)) for data in iter_lammps_dump(root/'raw.dump')]
        for labels,preserve in product((False,True),repeat=2):
            tag=('chemical' if labels else 'anonymous')+('-preserved' if preserve else '-sequential');path=root/(tag+'.pdb');elements={1:'C',2:'H'} if labels else {};write_pdb(path,raw,type_elements=elements,preserve_ids=preserve)
            # The unchanged converter needs an ATOM template. These literal
            # columns are independent of the native writer. Only the record
            # kind differs: generic native particles use HETATM.
            template=root/(tag+'-template.pdb');symbols=('C','H','C') if labels else ('X',)*3
            text=[]
            for serial,symbol in enumerate(symbols,1):text.append('ATOM  '+str(serial).rjust(5)+'  '+symbol.ljust(3)+' UNK     1       0.000   0.000   0.000  1.00  0.00          '+symbol.rjust(2)+'  ')
            template.write_text('\n'.join(text)+'\n');converted=root/(tag+'-source.pdb');env=dict(__import__('os').environ,LAMMPS_PYTHON_TOOLS=str(tools))
            result=subprocess.run([sys.executable,str(converter),str(root/'raw.dump'),'1','2','4','5','6',str(converted),str(template)],capture_output=True,text=True,env=env,timeout=45)
            (root/(tag+'-converter-screen.txt')).write_text(result.stdout+result.stderr)
            if result.returncode:raise RuntimeError(result.stdout+result.stderr)
            native=atom_lines(path);reference=atom_lines(converted)
            if len(native)!=len(reference) or any(a[6:]!=b[6:] for a,b in zip(native,reference)):raise AssertionError(('source PDB fixed-column conversion',name,tag,native[:1],reference[:1]))
            maximum=0.;energy_error=0.
            for i,data in enumerate(raw,1):
                masses=(('C',12.),('H',1.)) if labels else (('X',1.),);decoded=read_pdb(path,mass_by_element=masses,model=i,periodic=cell.periodic)
                wanted=tuple(tuple(decimal_coordinate(x) for x in row) for row in data.state.positions)
                if decoded.state.positions!=wanted:raise AssertionError('100-digit independent decimal rounding')
                maximum=max(maximum,float(np.max(abs(np.asarray(wanted)-data.state.positions))));energy,_=analytic(data.state)
                from matterweave import Morse,evaluate
                energy_error=max(energy_error,abs(energy-evaluate(data.state,[Morse(depth=.4,alpha=1.3,length=1.1,cutoff=1.8)]).energy))
            record=dict(case=name+'-'+tag,frames=len(raw),source_converter_columns_exact=True,decimal_rounding_exact=True,max_coordinate_quantization=maximum,independent_morse_energy_error=energy_error);rows.append(record);print(json.dumps(record),flush=True)
    return rows


def native_controls(args):
    from matterweave import NoseHoover,Langevin,IsotropicNPT,AnisotropicNPT,AxisNPT,TriclinicNPT,StressNPT
    baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,23))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('axis',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('triclinic',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    records=[]
    for shape,(name,options) in product(('point','sphere','body','mixed'),baths):
        reference,state,spring=system(shape);frames=motion(state,[spring],options);root=args.out/(shape+'-'+name);root.mkdir(parents=True,exist_ok=True);maxerr=0.
        for i,frame in enumerate(frames):
            path=root/('frame-'+str(i)+'.pdb');write_pdb(path,[frame]);decoded=read_pdb(path,mass_by_element=(('X',1.),)).state
            wanted=tuple(tuple(decimal_coordinate(x) for x in row) for row in frame.positions)
            if decoded.positions!=wanted:raise AssertionError('native shape PDB center rounding')
            if decoded.radii is not None or decoded.semiaxes is not None or any(any(row) for row in decoded.velocities):raise AssertionError('PDB coordinate-only semantics')
            maxerr=max(maxerr,float(np.max(abs(np.asarray(wanted)-frame.positions))))
        continuation(root/'original-physical-checkpoint.npz',frames,mid=4)
        # PDB imports start a fresh point system with supplied masses and no
        # velocities/body state. Check its own dynamics and checkpoint phase.
        imported=read_pdb(root/'frame-0.pdb',mass_by_element=(('X',1.),)).state;imported=replace(imported,ids=tuple(range(len(imported.ids))));model=ParticleSprings.from_state(replace(imported,positions=tuple((x+.01,y-.02,z+.03) for x,y,z in imported.positions)),stiffness=.7);fresh=list(periodic_md(imported.positions,imported.velocities,imported.cell,masses=imported.masses,potentials=[model],dt=.001,steps=8,pressure=True));continuation(root/'fresh-point-import.npz',fresh,mid=4)
        row=dict(case=shape+'-'+name,frames=len(frames),decimal_rounding_exact=True,max_coordinate_quantization=maxerr,original_physical_checkpoint_exact=True,fresh_point_import_checkpoint_exact=True);records.append(row);print(json.dumps(row),flush=True)
    return records


def literal_checks(args):
    rows=[];rng=np.random.default_rng(9453)
    for index in range(24):
        count=2+index%7;positions=rng.uniform(-999.,9999.,size=(count,3));ids=tuple(map(int,rng.permutation(count)+17));state=State(ids,(1.,)*count,positions,((0.,)*3,)*count,charges=tuple(float(i%5-2) for i in range(count)));root=args.out/('literal-'+str(index));root.mkdir(parents=True,exist_ok=True);path=root/'literal.pdb';bonds=tuple((ids[0],pid) for pid in ids[1:]);write_pdb(path,[state],preserve_ids=True,formal_charges=True,bonds=bonds)
        decoded=read_pdb(path,mass_by_element=(('X',1.),));order=sorted(range(count),key=ids.__getitem__)
        if decoded.state.ids!=tuple(sorted(ids)) or decoded.state.positions!=tuple(tuple(decimal_coordinate(x) for x in positions[i]) for i in order) or decoded.state.charges!=tuple(state.charges[i] for i in order):raise AssertionError('independent PDB identity, charge and decimal fields')
        if decoded.topology['Bonds']!=tuple((*pair,1) for pair in sorted(tuple(sorted(pair)) for pair in bonds)):raise AssertionError('independent PDB connectivity')
        row=dict(case='literal-'+str(index),atoms=count,serials_charges_decimal_positions_and_bonds_exact=True);rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=source_controls(args);native=native_controls(args);checks=literal_checks(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_converter_controls=source,native_controls=native,independent_literal_controls=checks);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(r['frames'] for r in source),native_controls=len(native),native_frames=sum(r['frames'] for r in native),independent_literal_controls=len(checks),original_exact_checkpoints=len(native),fresh_point_exact_checkpoints=len(native))),flush=True)


if __name__=='__main__':main()
