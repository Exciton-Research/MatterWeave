"""Primitive SW/Tersoff image graphs against source, replicas and analytic stars."""

import argparse
from dataclasses import asdict,fields,replace
import hashlib
import json
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import (CovalentImages,StillingerWeber,StillingerWeberMixture,Tersoff,TersoffMixture,
    TersoffZBL,TersoffZBLMixture,TersoffModified,TersoffModifiedMixture,ShiftedTersoff,
    State,Cell,NoseHoover,AxisNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from matterweave.native import potential_from_spec
from benchmarks.charge_dynamics import continuation
from benchmarks.native_physics import reference
from benchmarks.tersoff_zbl import MVV2E,BOLTZ,PRESSURE
from tests.test_covalent_images import models,system,replicate,simple_cubic_models,cubic_reference


def parameter_file(parent,path,max_type):
    p=parent.pair if type(parent) is ShiftedTersoff else parent
    if type(p) in (StillingerWeber,StillingerWeberMixture):style='sw'
    elif type(p) in (TersoffZBL,TersoffZBLMixture):style='tersoff/zbl'
    elif type(p) in (TersoffModified,TersoffModifiedMixture):style='tersoff/mod/c'
    else:style='tersoff'
    if hasattr(p,'records'):
        rows=p.records;mapping=tuple(p._labels[i] for i in range(1,max_type+1))
    else:
        values=tuple(getattr(p,f.name) for f in fields(p) if f.name not in ('bohr_radius','coulomb_constant'))
        if type(p) is StillingerWeber:values+=(0.,)
        rows=(('X','X','X',*values),);mapping=('X',)*max_type
    path.write_text('# Explicit synthetic image-graph control parameters\n'+'\n'.join(' '.join(map(str,row)) for row in rows)+'\n')
    if type(parent) is ShiftedTersoff:style+=' shift '+format(parent.shift,'.17g')
    return style,mapping


def compare(args,name,s,parent,bath='nve',source_file=None,source_style=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    p=CovalentImages(parent)
    style,mapping=parameter_file(parent,root/'params',max(s.types))
    if source_file is not None:
        shutil.copyfile(source_file,root/'params');style=source_style
        base=parent.pair if type(parent) is ShiftedTersoff else parent
        mapping=tuple(base._labels[i] for i in range(1,max(s.types)+1))
        if type(parent) is ShiftedTersoff:style+=' shift '+format(parent.shift,'.17g')
    symbols=' '.join('NULL' if e is None else e for e in mapping)
    if None in mapping:
        lines=['pair_style hybrid/overlay '+style+' zero '+str(p.cutoff),
            'pair_coeff * * '+style.split()[0]+' params '+symbols,'pair_coeff * * zero']
    else:lines=['pair_style '+style,'pair_coeff * * params '+symbols]
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp '+str(.1/BOLTZ)+' '+str(.1/BOLTZ)+' .3 tchain 3',
            'fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp '+str(.1/BOLTZ)+' '+str(.1/BOLTZ)+' .3 x '+str(.001*PRESSURE)+' '+
            str(.001*PRESSURE)+' 1 y '+str(.001*PRESSURE)+' '+str(.001*PRESSURE)+
            ' 1 couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    dt=.0001;steps=8
    source=replace(s,masses=tuple(m/MVV2E for m in s.masses))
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
    if max(errors)>3e-8:raise AssertionError(('source covalent images',name,bath,errors))
    continuation(root/'restart.npz',frames)
    record=dict(case=name,style=style,bath=bath,particles=len(s.ids),frames=len(frames),exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent_checks(args):
    analytic=[]
    for index,parent in enumerate(simple_cubic_models()):
        s=State((7,),(1.,),((.2,.3,.4),),((.01,-.02,.03),),Cell((1.2,)*3))
        actual=evaluate(s,[CovalentImages(parent)],virial=True);energy,diagonal=cubic_reference(parent,1.2)
        error=max(abs(actual.energy-energy),max(abs(v-diagonal) for v in actual.virial[:3]))
        if error>2e-15 or actual.forces!=((0.,)*3,):raise AssertionError('analytic cubic image star')
        analytic.append(dict(model=type(parent).__name__,energy=actual.energy,virial=actual.virial,
            reference_energy=energy,reference_diagonal=diagonal,max_error=error,force_exact_zero=True))
    replicas=[]
    for index,parent in enumerate(models()):
        s=system();actual=evaluate(s,[CovalentImages(parent)],virial=True)
        expanded=replicate(s,(3,3,3));expected=evaluate(expanded,[parent],virial=True)
        errors=[abs(actual.energy-expected.energy/27),
            max(abs(a-b/27) for a,b in zip(actual.virial,expected.virial)),
            max(abs(a-b) for i,row in enumerate(expected.forces) for a,b in zip(row,actual.forces[i%len(s.ids)]))]
        if max(errors)>3e-9:raise AssertionError(('replicated covalent image graph',index,errors))
        replicas.append(dict(model=index,particles=len(expanded.ids),energy_error=errors[0],virial_error=errors[1],force_error=errors[2]))
    return analytic,replicas


def ensemble_checks(args):
    records=[];s=replace(system(),ids=(0,1),cell=Cell(system().cell.lengths))
    for index,parent in enumerate(models()[:8]+(models()[8],models()[-1])):
        p=CovalentImages(parent)
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,.3))),
                ('body',dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy'))),
                    ('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[p],
                    dt=.0001,steps=8,pressure=True,**geometry,**control))
                path=args.out/('ensemble-'+str(index)+'-'+kind+'-'+bath+'.npz');continuation(path,frames)
                records.append(dict(model=index,kind=kind,bath=bath,frames=len(frames),exact_restart=True))
    return records


def refinement():
    records=[];s=system()
    for index,parent in enumerate(models()[:4]):
        p=CovalentImages(parent);drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[p],
                dt=dt,steps=round(.04/dt),pressure=True))
            initial=frames[0].potential_energy+frames[0].kinetic_energy
            drifts.append(max(abs(f.potential_energy+f.kinetic_energy-initial) for f in frames))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.5<r<4.5 for r in ratios):raise AssertionError(('covalent image refinement',index,drifts,ratios))
        records.append(dict(model=index,dt=(.004,.002,.001),duration=.04,energy_drifts=drifts,refinement_ratios=ratios))
    return records


def legacy(args):
    records=json.loads(args.legacy_baseline.read_text())
    for row in records:
        data=dict(row['state']);data['cell']=Cell(**data['cell']);s=State(**data)
        actual=json.loads(json.dumps(asdict(evaluate(s,[potential_from_spec(row['potential'])],virial=True))))
        if actual!=row['evaluation']:raise AssertionError('ordinary covalent calculation changed')
    shutil.copyfile(args.legacy_baseline,args.out/'legacy-baseline.json')
    return len(records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--legacy-baseline',type=Path,default=Path(__file__).parent/'results/covalent-images/legacy-baseline.json')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    comparisons=[]
    for name,cell in (('triclinic',system().cell),('slab',Cell(system().cell.lengths,(.4,0.,0.),(True,True,False))),
            ('wire',Cell(system().cell.lengths,periodic=(True,False,False)))):
        for index,parent in enumerate(models()):comparisons.append(compare(args,name+'-synthetic-'+str(index),replace(system(),cell=cell),parent))
    for index,parent in enumerate(simple_cubic_models()):
        s=State((0,),(1.,),((.2,.3,.4),),((.01,-.02,.03),),Cell((1.2,)*3))
        for bath in ('nve','nvt','npt'):comparisons.append(compare(args,'one-atom-'+str(index)+'-'+bath,s,parent,bath))
    provenance={}
    material_cases=((StillingerWeberMixture,'Si.sw','sw',('Si','Si','Si',None),False),
        (StillingerWeberMixture,'GaN.sw','sw',('Ga','N','Ga',None),False),
        (TersoffMixture,'SiC.tersoff','tersoff',('Si','C','Si',None),False),
        (TersoffZBLMixture,'SiC.tersoff.zbl','tersoff/zbl',('Si','C','Si',None),False),
        (TersoffModifiedMixture,'Si.tersoff.mod','tersoff/mod',('Si','Si','Si',None),False),
        (TersoffModifiedMixture,'Si.tersoff.modc','tersoff/mod/c',('Si','Si','Si',None),True),
        (TersoffModifiedMixture,'GaN.streitz+tersoff.mod','tersoff/mod',('Ga','N','Ga',None),False))
    for cls,filename,style,mapping,constant in material_cases:
        path=args.potentials/filename;provenance[filename]=hashlib.sha256(path.read_bytes()).hexdigest()
        options=dict(constant_term=constant) if cls is TersoffModifiedMixture else {}
        parent=cls.from_file(path,type_elements=tuple(enumerate(mapping,1)),**options)
        s=State(range(4),(1.,2.,1.,3.),((.4,.5,.6),(2.4,1.4,1.2),(3.6,3.,2.4),(2.4,1.4,1.2)),
            ((.01,-.02,.03),(-.02,.01,.01),(.03,-.01,.02),(0.,0.,0.)),Cell((4.8,4.5,5.),(.4,-.2,.3)),types=(1,2,3,4))
        variants=(('base',parent),) if cls is StillingerWeberMixture else (('base',parent),
            ('shift-minus',ShiftedTersoff(parent,-.1)),('shift-plus',ShiftedTersoff(parent,.1)))
        for label,p in variants:
            comparisons.append(compare(args,filename+'-'+label,s,p,source_file=path,source_style=style))
    analytic,replicas=independent_checks(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        analytic_cubic_stars=analytic,replica_checks=replicas,energy_refinements=refinement(),
        ensemble_continuations=ensemble_checks(args),legacy_exact_controls=legacy(args),potential_sha256=provenance,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MANYBODY',
        conventions='Complete primary-center SW/Tersoff image stars. Distinct images retain separate angular '
        'identities, including different images of the same atom. Forces share physical owners and self-image '
        'edges retain cell work with exact zero translation force. SW pair energy uses half each directed '
        'edge; angular stars and directed Tersoff environments are primary-center terms. Source controls use '
        'metal units with explicit native mass/temperature/pressure conversions, full 3N temperature and '
        'selected-axis MTK-off pressure. Synthetic coefficients are explicit; published material files are '
        'unchanged and hashed. GaN MOD is the short-range component only. No molecular graph exclusions are '
        'implied. NULL species are absent from every star. Ordinary nearest-image controls retain exact '
        'pre-change energies, forces and cell work. Additional charge/reactive image families are outside this wrapper.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
