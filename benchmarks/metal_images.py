"""Primitive EAM/FS/ADP cells against source, analytic stars and replicas."""

import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import EAM,ADP,PeriodicImages,State,Cell,NoseHoover,AxisNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_from_spec
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from benchmarks.tersoff_zbl import MVV2E,BOLTZ,PRESSURE
from tests.test_adp import write_file,system as legacy_system
from tests.test_metal_images import models,analytic_models,analytic_reference
from tests.test_covalent_images import system,replicate


def write_eam(path,p):
    fs=len(p.density)>len(p.elements)
    with path.open('w',encoding='ascii') as stream:
        stream.write('Synthetic embedding image control\nNot a physical fit\nExplicit coefficients\n')
        stream.write(str(len(p.elements))+' '+' '.join(p.elements)+'\n')
        stream.write(f'{len(p.embedding[0])} {p.drho:.17g} {len(p.density[0])} {p.dr:.17g} {p.cutoff:.17g}\n')
        for k,mass in enumerate(p.masses):
            stream.write(f'{k+1} {mass:.17g} 1.0 FCC\n')
            densities=p.density[k*len(p.elements):(k+1)*len(p.elements)] if fs else (p.density[k],)
            for row in (p.embedding[k],)+densities:
                stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        for row in p.pair:stream.write(' '.join(format(v,'.17g') for v in row)+'\n')


def compare(args,name,s,parent,style,bath='nve',source_file=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    p=PeriodicImages(parent)
    if source_file is not None:shutil.copyfile(source_file,root/'params')
    elif type(parent) is ADP:write_file(root/'params',parent)
    else:write_eam(root/'params',parent)
    mapping=' '.join('NULL' if parent._labels[t] is None else parent.elements[parent._labels[t]]
        for t in range(1,max(s.types)+1))
    if style=='eam':lines=['pair_style eam','pair_coeff * * params']
    elif 'NULL' in mapping:
        lines=['pair_style hybrid/overlay '+style+' zero '+str(parent.cutoff),
            'pair_coeff * * '+style+' params '+mapping,'pair_coeff * * zero']
    else:lines=['pair_style '+style,'pair_coeff * * params '+mapping]
    # pair_coeff imports tabulated reference masses; restore the explicitly
    # supplied physical masses after it, including aliases and excluded types.
    lines += [f'mass {t} {s.masses[s.types.index(t)]/MVV2E:.17g}' for t in sorted(set(s.types))]
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate',f'fix bath all nvt temp {.1/BOLTZ:.17g} {.1/BOLTZ:.17g} .3 tchain 3',
            'fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate',f'fix bath all npt temp {.1/BOLTZ:.17g} {.1/BOLTZ:.17g} .3 x '+
            f'{.001*PRESSURE:.17g} {.001*PRESSURE:.17g} 1 y {.001*PRESSURE:.17g} {.001*PRESSURE:.17g} 1 '+
            'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    source=replace(s,masses=tuple(m/MVV2E for m in s.masses));dt=.0001;steps=8
    rows,atoms,cells=reference(root,args.lmp,source,{},lines,dt,steps,fixes=fixes,units='metal',
        record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]/PRESSURE)),
            np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-8:raise AssertionError(('source metal images',name,errors))
    continuation(root/'restart.npz',frames)
    row=dict(case=name,style=style,bath=bath,particles=len(s.ids),frames=len(frames),exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(row),flush=True);return row


def independent():
    analytic=[];replicas=[]
    for index,parent in enumerate(analytic_models()):
        r=1.2;s=State((7,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((r,)*3 if index==0 else (r,4.,4.)))
        actual=evaluate(s,[PeriodicImages(parent)],virial=True);energy,diagonal=analytic_reference(index,r)
        error=max(abs(actual.energy-energy),max(abs(a-b) for a,b in zip(actual.virial[:3],diagonal)))
        if error>7e-14 or actual.forces!=((0.,)*3,):raise AssertionError('analytic metal star')
        analytic.append(dict(model=type(parent).__name__,energy=actual.energy,virial=actual.virial,
            reference_energy=energy,reference_diagonal=diagonal,max_error=error,force_exact_zero=True))
    for index,parent in enumerate(models()):
        s=system();actual=evaluate(s,[PeriodicImages(parent)],virial=True)
        expanded=replicate(s,(3,3,3));expected=evaluate(expanded,[parent],virial=True)
        errors=[abs(actual.energy-expected.energy/27),max(abs(a-b/27) for a,b in zip(actual.virial,expected.virial)),
            max(abs(a-b) for i,row in enumerate(expected.forces) for a,b in zip(row,actual.forces[i%len(s.ids)]))]
        if max(errors)>3e-11:raise AssertionError('replicated metal image environments')
        replicas.append(dict(model=index,particles=len(expanded.ids),energy_error=errors[0],virial_error=errors[1],force_error=errors[2]))
    return analytic,replicas


def ensembles(args):
    records=[];s=replace(system(),ids=(0,1),cell=Cell(system().cell.lengths))
    for index,parent in enumerate(models()):
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,.3))),
                ('body',dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy'))),
                    ('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=[PeriodicImages(parent)],dt=.0001,steps=8,pressure=True,**geometry,**control))
                continuation(args.out/f'ensemble-{index}-{kind}-{bath}.npz',frames)
                records.append(dict(model=index,kind=kind,bath=bath,exact_restart=True))
    return records


def refinement():
    records=[];s=system()
    for index,parent in enumerate(models()):
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[PeriodicImages(parent)],dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if any(not 3.7<v<4.3 for v in ratios):raise AssertionError(('metal energy refinement',index,drifts,ratios))
        records.append(dict(model=index,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--legacy-baseline',type=Path,default=Path(__file__).parent/'results/metal-images/legacy-baseline.json')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);comparisons=[]
    styles=('eam/alloy','eam/fs','adp')
    for index,(parent,style) in enumerate(zip(models(),styles)):
        for name,cell in (('triclinic',system().cell),('slab',Cell(system().cell.lengths,(.4,0.,0.),(True,True,False))),
                ('wire',Cell(system().cell.lengths,periodic=(True,False,False)))):
            comparisons.append(compare(args,f'synthetic-{index}-{name}',replace(system(),cell=cell),parent,style))
    for index,parent in enumerate(analytic_models()):
        s=State((0,),(1.,),((.2,.3,.4),),((.01,-.02,.03),),Cell((1.2,)*3 if index==0 else (1.2,4.,4.)))
        for bath in ('nve','nvt','npt'):
            comparisons.append(compare(args,f'analytic-{index}-{bath}',s,parent,'adp' if index else 'eam/alloy',bath))
    provenance={}
    cases=(('Cu_u3.eam','eam',EAM.from_funcfl,('X','X','X',None)),
        ('CuNi.eam.alloy','eam/alloy',EAM.from_setfl,('Cu','Ni','Cu',None)),
        ('FeP_mm.eam.fs','eam/fs',EAM.from_fs,('Fe','P','Fe',None)),
        ('Ni.adp','adp',ADP.from_file,('Ni','Ni','Ni',None)),
        ('AlCu.adp','adp',ADP.from_file,('Al','Cu','Al',None)))
    for filename,style,reader,mapping in cases:
        path=args.potentials/filename;provenance[filename]=hashlib.sha256(path.read_bytes()).hexdigest()
        for excluded in (False,True):
            if style=='eam' and excluded:continue
            active_mapping=mapping if excluded else mapping[:3]
            p=reader(path,type_elements=tuple(enumerate(active_mapping,1)))
            positions=((.4,.5,.6),(2.4,1.4,1.2),(3.6,3.,2.4));velocities=((.01,-.02,.03),(-.02,.01,.01),(.03,-.01,.02))
            if excluded:positions+=(positions[1],);velocities+=((0.,)*3,)
            s=State(range(len(positions)),(1.,2.,1.,3.)[:len(positions)],positions,velocities,
                Cell((4.8,4.5,5.),(.4,-.2,.3)),types=tuple(range(1,len(positions)+1)))
            comparisons.append(compare(args,filename+('-null' if excluded else '-aliases'),s,p,style,source_file=path))
    baseline=json.loads(args.legacy_baseline.read_text())
    for row in baseline:
        actual=json.loads(json.dumps(asdict(evaluate(legacy_system(),[potential_from_spec(row['model'])],virial=True))))
        if actual!=row['evaluation']:raise AssertionError('ordinary metal result changed')
    shutil.copyfile(args.legacy_baseline,args.out/'legacy-baseline.json')
    analytic,replicas=independent()
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        analytic_stars=analytic,replica_checks=replicas,energy_refinements=refinement(),
        ensemble_continuations=ensembles(args),legacy_exact_controls=len(baseline),potential_sha256=provenance,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MANYBODY',
        conventions='Half image edges add both endpoint densities and quadrupoles, including twice for self images. '
        'Opposite self-image dipoles cancel exactly. Embedding and angular energies belong to primary sites. '
        'Self-image edges have zero translation force but retain full affine work. Excluded types contribute '
        'neither density nor angular moments and preserve image enumeration after filtering. No molecular '
        'exclusions or weighted environment graphs. Metal units use explicit mass, temperature and pressure '
        'conversion with full 3N temperature and selected-axis MTK-off pressure. Imported reference masses '
        'are reset after pair_coeff. Published force fields are unchanged and hashed. Nearest-image legacy '
        'controls remain exact. Native interpolation extrapolation remains unchanged.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
