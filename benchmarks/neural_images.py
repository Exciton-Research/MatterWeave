"""Neural periodic environments against unchanged HDNNP and analytic geometry."""

import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import NeuralNetworkPotential,PeriodicImages,State,Cell,NoseHoover,AxisNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_from_spec
from benchmarks.native_physics import reference
from benchmarks.n2p2_import import source_types
from benchmarks.charge_dynamics import continuation
from tests.test_neural_images import system,models,cubic_model,cubic_reference
from tests.test_neural_network import system as legacy_native
from tests.test_n2p2 import fixture,MAPPING,state as legacy_imported
from tests.test_compact_neural_network import compact_fixture
from tests.test_weighted_neural_network import weighted_fixture
from tests.test_covalent_images import replicate


def compare(args,name,folder,s,mapping,bath='nve',length=.8,energy=1.6):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    shutil.copytree(folder,root/'model',dirs_exist_ok=True)
    parent=NeuralNetworkPotential.from_n2p2(root/'model',type_elements=mapping,cflength=length,cfenergy=energy)
    p=PeriodicImages(parent);source,symbols=source_types(s,mapping)
    settings=f'{parent.cutoff*(1+1e-12):.17g} dir model showew no maxew 1000000 cflength {length:.17g} cfenergy {energy:.17g}'
    if 'NULL' in symbols:
        lines=['pair_style hybrid/overlay hdnnp '+settings+' zero '+str(parent.cutoff),
            'pair_coeff * * hdnnp '+' '.join(symbols),'pair_coeff * * zero']
    else:lines=['pair_style hdnnp '+settings,'pair_coeff * * '+' '.join(symbols)]
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 x .001 .001 1 y .001 .001 1 couple xy '+
            'mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    dt=.00001;steps=4
    rows,atoms,cells=reference(root,args.lmp,source,{},lines,dt,steps,fixes=fixes,
        record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-8:raise AssertionError(('source neural images',name,errors))
    continuation(root/'restart.npz',frames)
    row=dict(case=name,bath=bath,particles=len(s.ids),frames=len(frames),exact_restart=True,
        features=len(parent.symmetry_functions),native_types=s.types,canonical_source_types=source.types,
        cflength=length,cfenergy=energy,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(row),flush=True);return row


def independent():
    r=1.2;s=State((7,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((r,)*3))
    result=evaluate(s,[PeriodicImages(cubic_model())],virial=True);energy,diagonal=cubic_reference(r)
    error=max(abs(result.energy-energy),max(abs(v-diagonal) for v in result.virial[:3]))
    if error>8e-16 or result.forces!=((0.,)*3,):raise AssertionError('analytic neural star')
    analytic=dict(energy=result.energy,reference_energy=energy,virial=result.virial,
        reference_diagonal=diagonal,max_error=error,force_exact_zero=True)
    replicas=[]
    for index,parent in enumerate(models()):
        s=system();actual=evaluate(s,[PeriodicImages(parent)],virial=True)
        expanded=replicate(s,(3,3,3));expected=evaluate(expanded,[parent],virial=True)
        errors=[abs(actual.energy-expected.energy/27),max(abs(a-b/27) for a,b in zip(actual.virial,expected.virial)),
            max(abs(a-b) for i,row in enumerate(expected.forces) for a,b in zip(row,actual.forces[i%len(s.ids)]))]
        if max(errors)>3e-11:raise AssertionError('replicated neural environments')
        replicas.append(dict(model=index,particles=len(expanded.ids),energy_error=errors[0],virial_error=errors[1],force_error=errors[2]))
    return analytic,replicas


def ensembles(args):
    records=[];s=replace(system(),cell=Cell(system().cell.lengths))
    for index,parent in enumerate(models()[::2]):
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy'))),
                    ('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=[PeriodicImages(parent)],dt=.0001,steps=4,pressure=True,**geometry,**control))
                continuation(args.out/f'ensemble-{index}-{kind}-{bath}.npz',frames)
                records.append(dict(model=index,kind=kind,bath=bath,exact_restart=True))
    return records


def refinement():
    s=system();records=[]
    for index,parent in enumerate(models()[::2]):
        drifts=[]
        for dt in (.008,.004,.002):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[PeriodicImages(parent)],dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if any(not 3.6<v<4.4 for v in ratios):raise AssertionError(('neural energy refinement',index,drifts,ratios))
        records.append(dict(model=index,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--n2p2',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--legacy-baseline',type=Path,default=Path(__file__).parent/'results/neural-images/legacy-baseline.json')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);comparisons=[]
    variants=[('cutoff-'+str(i),fixture,dict(cutoff=i)) for i in range(9)]
    variants += [(name+'-'+shape,writer,dict(subtype=shape)) for name,writer in
        (('compact',compact_fixture),('weighted',weighted_fixture)) for shape in ('p1','p2','p3','p4','p1a','p2a','p3a','p4a','e')]
    for name,writer,options in variants:
        folder=args.out/'synthetic-models'/name;writer(folder,**options)
        comparisons.append(compare(args,name+'-triclinic',folder,system(),MAPPING))
        if name in ('cutoff-1','compact-p2a','weighted-p2a'):
            for label,cell in (('slab',Cell(system().cell.lengths,(.4,0.,0.),(True,True,False))),
                    ('wire',Cell(system().cell.lengths,periodic=(True,False,False)))):
                comparisons.append(compare(args,name+'-'+label,folder,replace(system(),cell=cell),MAPPING))
            for bath in ('nvt','npt'):
                s=replace(system(),cell=Cell(system().cell.lengths)) if bath=='npt' else system()
                comparisons.append(compare(args,name+'-'+bath,folder,s,MAPPING,bath=bath))
    provenance={}
    for name,mapping,length in (('H2O_RPBE-D3',MAPPING,9.),('Cu2S_PBE',((1,'S'),(2,'Cu'),(3,'S'),(4,None)),4.5)):
        folder=args.n2p2/'examples/potentials'/name
        provenance[name]={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.iterdir()
            if f.name in ('input.nn','scaling.data') or f.name.startswith('weights.')}
        s=replace(system(),cell=Cell((length,length+.4,length+.8),(.4,-.2,.3)))
        comparisons.append(compare(args,'published-'+name,folder,s,mapping,length=1.,energy=1.))
    baseline=json.loads(args.legacy_baseline.read_text())
    for row in baseline:
        s=legacy_native() if row['state']=='native' else legacy_imported()
        actual=json.loads(json.dumps(asdict(evaluate(s,[potential_from_spec(row['model'])],virial=True))))
        if actual!=row['evaluation']:raise AssertionError('ordinary neural result changed')
    shutil.copyfile(args.legacy_baseline,args.out/'legacy-baseline.json')
    analytic,replicas=independent()
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        analytic_star=analytic,replica_checks=replicas,energy_refinements=refinement(),
        ensemble_continuations=ensembles(args),legacy_exact_controls=len(baseline),published_sha256=provenance,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, ML-HDNNP, serial n2p2 v2.2.0',
        n2p2_archive_sha256='4acaa255632a7b9811d7530fd52ac7dd0bb3a8e3a3cf8512beadd29b62c1bfef',
        conventions='Each image entry is a distinct neural neighbor, including multiple images sharing a '
        'physical atom. Neighbor-neighbor sides are differences of vectors in the same central star. '
        'Networks and energy offsets are evaluated once per primary site. Reverse derivatives fold '
        'onto physical owners, with exact zero self-image translation force and complete cell work. '
        'All eleven pinned n2p2 descriptors are covered through resolved-species and weighted imports. '
        'Canonical source species preserve native aliases and NULL. Compact collinear omissions, '
        'normalization, unit conversions and trained weights retain their existing conventions. '
        'No molecular exclusions or weighted environment graphs. Published models verify numerical '
        'agreement only, not physical transferability of the primitive test geometry.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
