"""Contact and force fabric against source, literal moments and continuation."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import State,Cell,NMPair,GranularContact,LennardJones,evaluate,fabric_tensors,contact_fabric
from benchmarks.mass_rotation import write_data
from tests.test_fabric import ALL,BRANCHES,oracle,system


def provider(state,potential,tangential=False):
    def sample(contact):
        i,j=contact.indices
        pair=State((0,1),(state.masses[i],state.masses[j]),(contact.displacement,(0.,)*3),
            (state.velocities[i],state.velocities[j]),types=(state.types[i],state.types[j]),
            radii=(state.radii[i],state.radii[j]),angular_velocities=(state.angular_velocities[i],state.angular_velocities[j]))
        normal,tangent=contact.components(evaluate(pair,(potential,)).forces[0])
        return normal,tangent if tangential else 0.
    return sample


def compare(args,label,state,potential,commands,*,mode='type',cutoff=3.,type_cutoffs=None,ids=None,filters=None,images=False,newton=True,attributes=ALL[:3],audit=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',state)
    chosen=state.ids if ids is None else ids;group='group selected id '+' '.join(str(state.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty'
    include='' if filters is None else ''.join(' type/include '+' '.join(map(str,pair)) for pair in filters)
    fields=['c_fc']+[f'c_fc[{k}]' for k in range(1,6*len(attributes)+1)]
    deck=['units lj','atom_style sphere','newton '+('on' if newton else 'off'),'boundary p p p','read_data system.data',*commands,'neighbor .1 nsq','comm_modify vel yes cutoff '+str(max(cutoff,2*max(state.radii))+.1),group,'compute fc selected fabric '+mode+' '+' '.join(attributes)+include,'thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run 1']
    (root/'in.run').write_text('\n'.join(deck)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        parts=line.split()
        if parts and parts[0]=='Step':reading=True
        elif parts and parts[0]=='Loop':reading=False
        elif reading and len(parts)==len(fields)+1 and parts[0] in ('0','1'):rows.append(tuple(map(float,parts)))
    if len(rows)!=2:raise AssertionError('expected two source fabric frames')
    options=dict(ids=ids,type_pairs=filters,images=images,attributes=attributes,force_provider=provider(state,potential,'force/tangential' in attributes) if potential is not None else lambda c:0.)
    if mode=='type':options.update(type_cutoffs=type_cutoffs) if type_cutoffs is not None else options.update(cutoff=cutoff)
    record=dict(case=label,frames=len(rows))
    if audit:
        try:contact_fabric(state,**options)
        except ValueError as exc:record['native_error']=str(exc)
        else:raise AssertionError('expected undefined fabric normalization')
        record.update(source_values=[str(v) if not np.isfinite(v) else v for v in rows[0][1:]],reason=audit)
    else:
        result=contact_fabric(state,**options);expected=np.array((result.count,*result.vector));error=float(np.max(abs(np.array(rows)[:,1:]-expected)/np.maximum(1.,abs(expected))))
        if not np.isfinite(error) or error>3e-12:raise AssertionError((label,error,rows,expected))
        if any(row[1]!=result.count for row in rows):raise AssertionError('fabric contact count')
        record.update(contacts=result.count,max_scaled_error=error);(root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n')
    (root/'source.json').write_text(json.dumps([[str(v) if not np.isfinite(v) else v for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];normal=(1.,2.,3.,4.,2.5,1.5);tangent=(.1,.2,.4,.3,.5,.2);expected=np.array(oracle(BRANCHES,normal,tangent))
    for length,force in product((1e-200,1.,1e200),repeat=2):
        result=fabric_tensors(tuple(tuple(length*v for v in row) for row in BRANCHES),attributes=ALL,normal_forces=tuple(force*v for v in normal),tangential_forces=tuple(force*v for v in tangent));error=float(np.max(abs(np.array(result.tensors)-expected)))
        if error>4e-15:raise AssertionError('100-digit scale-independent fabric')
        records.append(dict(case='100-digit',length_scale=length,force_scale=force,max_absolute_error=error))
    for branches,normal,tangent,expected in ((((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),(2.,)*3,(1.,)*3,((0.,)*6,)*4),(((1.,0.,0.),(2.,0.,0.)),(2.,)*2,(1.,)*2,((5.,-2.5,-2.5,0.,0.,0.),)*3+((5/3,-5/6,-5/6,0.,0.,0.),))):
        result=fabric_tensors(branches,attributes=ALL,normal_forces=normal,tangential_forces=tangent);error=float(np.max(abs(np.array(result.tensors)-expected)))
        if error>1e-15:raise AssertionError('closed isotropic/uniaxial fabric')
        records.append(dict(case='closed-directions',contacts=len(branches),max_absolute_error=error))
    return records


def continuations(args):
    from matterweave import NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return asdict(contact_fabric(current,cutoff=2.8,attributes=ALL,force_provider=lambda contact:(p.radial(contact.distance)[1],.1)))
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('fabric samples after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[]
    s=replace(system(),masses=(1.,2.,3.,4.),radii=(1.1,)*4,angular_velocities=((.1,.2,.3),(-.2,.1,.3),(.3,-.1,.2),(.2,.3,-.1)))
    models=(('nm',NMPair(epsilon=.03,length=1.1,repulsive=12.,attractive=6.,cutoff=3.),['pair_style nm/cut 3','pair_coeff * * .03 1.1 12 6'],3.,ALL[:3]),('lj',LennardJones(epsilon=.03,cutoff=3.),['pair_style lj/cut 3','pair_coeff * * .03 1'],3.,ALL[:3]))
    for mu in (.4,.001):models+=((f'hooke-{mu}',GranularContact(normal_stiffness=100.,normal_damping=.1,tangential_damping=2.,friction=mu),[f'pair_style gran/hooke 100 0 .1 2 {mu} 1','pair_coeff * *'],2.2,ALL),)
    for (name,p,commands,cut,attrs),geometry,selection,mode in product(models,('orthogonal','skew','unwrapped'),('all','half','cross','union','empty'),('type','radius')):
        current=replace(s,cell=Cell(s.cell.lengths)) if geometry=='orthogonal' else s
        if geometry=='unwrapped':current=replace(current,positions=tuple(tuple(a+b for a,b in zip(row,current.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(current.positions)))
        ids=s.ids[::2] if selection=='half' else () if selection=='empty' else None;filters=((1,2),) if selection=='cross' else (('1,2','1*2'),) if selection=='union' else None
        records.append(compare(args,f'{name}-{geometry}-{selection}-{mode}',current,p,commands,mode=mode,cutoff=cut,ids=ids,filters=filters,attributes=attrs))
    for newton in (False,True):
        small=State((17,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1.,)*3),radii=(.51,),angular_velocities=((.1,.2,.3),));p=GranularContact(normal_stiffness=100.,normal_damping=.1,tangential_damping=2.,friction=.4)
        records.append(compare(args,'primitive-newton-'+str(newton),small,p,['pair_style gran/hooke 100 0 .1 2 .4 1','pair_coeff * *'],mode='radius',cutoff=1.02,images=True,newton=newton,attributes=ALL))
    table=((1,1,1.7),(1,2,2.1),(2,2,0.))
    for ids,filters,label in ((None,None,'all'),(s.ids[:3],None,'group'),(None,((1,2),),'cross')):
        records.append(compare(args,'typed-cutoffs-'+label,s,None,['pair_style zero 3','pair_coeff * *']+['pair_coeff '+' '.join(map(str,row)) for row in table],type_cutoffs=table,ids=ids,filters=filters,attributes=ALL[:2]))
    poly=replace(s,radii=(1.1,.95,1.2,1.05));table=((1,1,2.4),(1,2,2.25),(2,2,2.1));p=GranularContact(normal_stiffness=100.,normal_damping=.1,tangential_damping=2.,friction=.4)
    for mode in ('type','radius'):
        records.append(compare(args,'polydisperse-'+mode,poly,p,['pair_style gran/hooke 100 0 .1 2 .4 1','pair_coeff * *'],mode=mode,cutoff=2.4,type_cutoffs=table if mode=='type' else None,attributes=ALL))
    audits.append(compare(args,'audit-zero-force',s,None,['pair_style zero 3','pair_coeff * *'],attributes=ALL[:3],audit='zero weighted normal-force trace'))
    singular=State(range(6),(1.,)*6,((5.,5.,5.),(5.2,5.,5.),(5.4,5.,5.),(5.6,5.,5.),(5.,5.7,5.),(5.,5.,5.8)),((0.,)*3,)*6,Cell((12.,)*3),types=(1,2,2,2,2,2),radii=(1.,)*6)
    audits.append(compare(args,'audit-direction-singularity',singular,None,['pair_style zero 1','pair_coeff * *'],cutoff=1.,filters=((1,2),),attributes=ALL[:2],audit='exact zero directional denominator; source roundoff gives a spurious finite extension'))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
