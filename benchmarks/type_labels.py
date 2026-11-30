"""Named LAMMPS data types against source readers and molecular dynamics."""

import argparse
from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import NoseHoover,TriclinicNPT,read_lammps_data,evaluate
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run
from benchmarks.general_data import compare
from benchmarks.mixed_aspheres import continuation
from benchmarks.native_physics import reference
from tests.test_datafile import FULL,configuration
from tests.test_general_data import data_text,state_for
from tests.test_type_labels import labeled_text


def molecular(args,name,text):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    source=root/'labeled.data';native=root/'native-coefficient-labels.data'
    source.write_text(labeled_text(text,coefficient_labels=False));native.write_text(labeled_text(text))
    spec=configuration();spec['system']['file']=native.name
    spec['potentials']+=[dict(style='typed_impropers',topology='system',lammps_coefficients='harmonic')]
    spec['potentials'][0]['topology']=dict(types=['bond_1','bond_2'])
    spec['steps']=12;spec['dt']=.0001
    path=root/'run.json';path.write_text(json.dumps(spec,indent=2)+'\n');run=read_run(path)
    imported=read_lammps_data(native);s=imported.state
    commands=['pair_style coul/cut 3','pair_coeff * *']
    pre=['bond_style harmonic','angle_style harmonic','dihedral_style opls','improper_style harmonic']
    reference_root=root/'source';reference_root.mkdir(exist_ok=True)
    rows,atoms=reference(reference_root,args.lmp,s,{},commands,.0001,12,data_file=source,
        pre_commands=pre,charges=True,special='special_bonds lj/coul 0 0 .5')
    (reference_root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(run.state.positions,run.state.velocities,run.state.cell,masses=run.state.masses,
        types=run.state.types,charges=run.state.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True))
    errors=np.zeros(5)
    for f,row,atom in zip(frames,rows,atoms):
        errors=np.maximum(errors,[np.max(abs(f.positions-(atom[:,1:4]-np.asarray(imported.origin)))),np.max(abs(f.velocities-atom[:,4:7])),
            np.max(abs(f.forces-atom[:,7:10])),abs(f.potential_energy-row[1]),np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
    if max(errors)>3e-10:raise AssertionError(('source labeled molecule',name,errors))
    # Independent harmonic bond energy uses the original IDs and source
    # stiffness convention, without reading converted native coefficients.
    index={pid:i for i,pid in enumerate(s.ids)}
    analytic=sum(k*(sqrt(sum(v*v for v in s.displacement(index[i],index[j])))-length)**2
        for i,j,k,length in ((17,4,15.,.9),(4,61,30.,1.1),(61,3,15.,.9)))
    error=abs(evaluate(run.state,run.potentials[:1]).energy-analytic)
    if error>1e-13:raise AssertionError('independent imported spring energy')
    checkpoints=[]
    for variant in (source,native):
        spec['system']['file']=variant.name;path.write_text(json.dumps(spec)+'\n');current=read_run(path)
        for ensemble,bath in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=TriclinicNPT(.1,.001,.3,1.)))):
            series=list(periodic_md(current.state.positions,current.state.velocities,current.state.cell,
                masses=current.state.masses,types=current.state.types,charges=current.state.charges,
                potentials=current.potentials,dt=.0001,steps=8,pressure=True,**bath))
            continuation(root/(variant.stem+'-'+ensemble+'.npz'),series)
            checkpoints.append(dict(input=variant.name,ensemble=ensemble,exact_restart=True))
    # The pinned source does not resolve coefficient-section type labels;
    # retain that explicit native extension as a separate reader audit.
    audit=root/'source-coefficient-label-audit';audit.mkdir(exist_ok=True)
    (audit/'input.data').write_text(native.read_text())
    (audit/'in.run').write_text('\n'.join(['units lj','atom_style full',*pre,'read_data input.data'])+'\n')
    checked=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=audit,capture_output=True,text=True,timeout=30)
    if checked.returncode==0 or 'Expected integer' not in checked.stdout:raise AssertionError('source coefficient-label convention changed')
    (audit/'reader-output.txt').write_text(checked.stdout+checked.stderr)
    result=dict(case=name,frames=len(frames),analytic_bond_energy_error=error,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_pressure'),map(float,errors))),
        continuations=checkpoints,source_coefficient_label_returncode=checked.returncode,
        type_labels={kind:dict(table) for kind,table in read_lammps_data(source).type_labels.items()})
    print(json.dumps(result),flush=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    readers=[]
    for index,basis in enumerate(((.72,-.21,.43,.13),(.53,.22,.66,-.31)),1):
        for kind in ('atomic','charge','molecular','full','bond','angle','sphere','ellipsoid','mixed'):
            state=state_for(kind);style='ellipsoid' if kind=='mixed' else kind
            text=labeled_text(data_text(state,style,basis=basis),coefficient_labels=False,
                names={('atom',1):'C1\'"#',('atom',2):'[H+]'})
            readers.append(compare(args,'basis'+str(index)+'-'+kind,text,style,state))
    base=FULL+'\nImproper Coeffs # harmonic\n\n1 .2 0\n'
    molecules=[molecular(args,'molecule-'+name,text) for name,text in (
        ('orthogonal',base.replace('1 -.5 .6 xy xz yz\n','')),
        ('triclinic',base))]
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MOLECULE ASPHERE',
        reader_controls=readers,molecular_controls=molecules,conventions='Five independent complete numeric/name '
        'maps resolve data atom, mass and topology rows. Source-compatible inputs retain numeric coefficient '
        'indices; the native coefficient-label extension is compared against that same numeric source model '
        'and a raw source rejection is archived separately. All eight native atom styles and mixed point/body '
        'flags use two independently rotated general cells, including literal hash/quote/bracket labels. '
        'Source restricted write_data output supplies an independent reader comparison, and analytic rotated '
        'coordinates and harmonic spring energies provide separate checks. Eighteen general-cell and twelve '
        'molecular ensemble continuations retain exact numeric models and no source-file dependency.'),indent=2)+'\n')


if __name__=='__main__':main()
