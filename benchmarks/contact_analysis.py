"""Sphere contacts and rattler pruning against source and rebuilt graph oracles."""

import argparse
from dataclasses import asdict,replace
from itertools import combinations,product
import json
from math import hypot
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,contact_numbers,rattler_analysis
from benchmarks.mass_rotation import write_data
from tests.test_contact_analysis import chain,core_branch,oracle


TABLE=((1,1,.97),(1,2,1.07),(1,3,1.17),(2,2,1.11),(2,3,1.31),(3,3,1.03))


def boxed(s,poly=False):
    return replace(s,positions=tuple(tuple(v+3 for v in row) for row in s.positions),cell=Cell((20.,)*3),types=tuple(1+i%3 for i in range(len(s.ids))),radii=tuple((.43,.51,.62)[i%3] for i in range(len(s.ids))) if poly else s.radii)


def compare(args,label,s,mode='radius',minimum=2,tries=10,centers=None,targets=None,network=None,images=False,newton=True,audit=None,cutoff=1.41):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s);bound=2*max(s.radii);table=tuple(row for row in TABLE if row[0]<=max(s.types) and row[1]<=max(s.types));force_cut=bound if mode=='radius' else cutoff if mode=='uniform' else max(row[2] for row in table);skin=.1;commands=['units lj','atom_style sphere','newton '+('on' if newton else 'off'),'boundary p p p','read_data system.data',f'pair_style zero {force_cut}','pair_coeff * *',f'neighbor {skin} nsq',f'comm_modify cutoff {max(bound,force_cut)+skin}']
    if mode=='typed':commands += ['pair_coeff '+' '.join(map(str,row)) for row in table]
    def group(name,ids):return 'group '+name+(' union all' if ids is None else ' empty' if not ids else ' id '+' '.join(str(s.ids.index(pid)+1) for pid in ids))
    commands += [group('centers',centers),group('targets',targets),group('network',network),'compute cc centers contact/atom targets',f'compute rr network rattlers/atom '+('radius' if mode=='radius' else 'type')+f' {minimum} {tries}','thermo_style custom step c_rr','thermo_modify norm no format float %.17g','thermo 1','dump output all custom 1 dump id c_cc c_rr','dump_modify output sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    scalar=[];reading=False
    for line in completed.stdout.splitlines():
        fields=line.split()
        if fields and fields[0]=='Step':reading=True
        elif fields and fields[0]=='Loop':reading=False
        elif reading and len(fields)==2 and fields[0] in ('0','1'):scalar.append(float(fields[1]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[i+1:i+1+len(s.ids)]]))
    if len(frames)!=2 or len(scalar)!=2:raise AssertionError('expected two source contact frames')
    contacts=contact_numbers(s,ids=centers,neighbor_ids=targets,images=images);params=dict(ids=network,images=images,max_iterations=tries)
    if mode=='uniform':params['cutoff']=cutoff
    elif mode=='typed':params['type_cutoffs']=table
    native=rattler_analysis(s,minimum,**params);expected=native.flags
    if audit=='outside-group':expected=tuple(flag if pid in network else int(minimum>0) for pid,flag in zip(s.ids,native.flags))
    elif audit=='newton-off':
        if len(s.ids)!=1 or native.initial_counts!=(6,) or minimum!=4:raise AssertionError('Newton-off image audit setup')
        expected=(1,)
    for frame,total in zip(frames,scalar):
        if tuple(map(int,frame[:,1]))!=contacts or tuple(map(int,frame[:,2]))!=expected or int(total)!=sum(expected):raise AssertionError((label,frame,contacts,native,total,expected))
    warning='Rattler calculation failed to converge within max tries' in completed.stdout;record=dict(case=label,frames=len(frames),mode=mode,minimum_contacts=minimum,max_iterations=tries,exact_contacts=True,exact_rattler_flags=not bool(audit),native_removed=native.count,native_rounds=native.rounds,native_converged=native.converged,source_convergence_warning=warning)
    if audit:record.update(audit=audit,source_flags=expected,native_flags=native.flags,source_removed=sum(expected))
    (root/'native.json').write_text(json.dumps(dict(contacts=contacts,rattlers=asdict(native)),indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(61)
    for case in range(12):
        positions=tuple(tuple(rng.uniform(-1,1) for k in range(3)) for i in range(10));radii=tuple(rng.uniform(.2,.6) for i in range(10));s=State(range(10),(1.,)*10,positions,((0.,)*3,)*10,radii=radii)
        for ids in (None,s.ids[::2]):
            group=set(s.ids if ids is None else ids);counts=tuple(sum(i!=j and other in group and hypot(*s.displacement(i,j))<=s.radii[i]+s.radii[j] for j,other in enumerate(s.ids)) if pid in group else 0 for i,pid in enumerate(s.ids))
            if contact_numbers(s,ids=ids,neighbor_ids=ids)!=counts:raise AssertionError('independent polydisperse contacts')
            records.append(dict(case='direct-contact-count',sample=case,selected=ids,counts=counts))
            for limit,minimum in product((None,1,2),(1,2,3)):
                expected=oracle(s,minimum,lambda i,j:s.radii[i]+s.radii[j],ids,limit);r=rattler_analysis(s,minimum,ids=ids,max_iterations=limit)
                if (r.flags,r.initial_counts,r.remaining_counts,r.removal_rounds,r.rounds,r.converged)!=expected:raise AssertionError('independent synchronous graph pruning')
                records.append(dict(case='rebuilt-graph-pruning',sample=case,selected=ids,minimum_contacts=minimum,max_iterations=limit,count=r.count,rounds=r.rounds,converged=r.converged))
    for n in (3,9,21):
        r=rattler_analysis(chain(n),2);expected=tuple(min(i+1,n-i) for i in range(n))
        if r.removal_rounds!=expected or r.count!=n:raise AssertionError('closed chain removal waves')
        records.append(dict(case='closed-chain',atoms=n,rounds=r.rounds,removal_rounds=r.removal_rounds))
    s=core_branch()
    for scale in (1e-200,1e-160,1e200):
        t=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),radii=tuple(v*scale for v in s.radii),masses=tuple(m/scale for m in s.masses));a=rattler_analysis(t,2)
        if contact_numbers(t)!=contact_numbers(s) or a.flags!=rattler_analysis(s,2).flags:raise AssertionError('contact geometry length-unit covariance')
        records.append(dict(case='length-unit-covariance',scale=scale,flags=a.flags))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=boxed(core_branch());p=NMPair(epsilon=.003);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return dict(contacts=contact_numbers(current),rattlers=asdict(rattler_analysis(current,2)))
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.5,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('contact analysis after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),fixed_observation_radii=.5,exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);cube=State(range(8),(1.,)*8,tuple(tuple(.8*v for v in row) for row in product(range(2),repeat=3)),((0.,)*3,)*8,radii=(.5,)*8);profiles=(('core',boxed(core_branch())),('chain',boxed(chain(),True)),('cube',boxed(cube,True)));records=[]
    for (name,s),mode,minimum,tries in product(profiles,('radius','uniform','typed'),(1,2,3,4),(1,2,10)):records.append(compare(args,f'{name}-{mode}-minimum-{minimum}-tries-{tries}',s,mode,minimum,tries))
    for mode,restricted,neighbors in product(('radius','uniform','typed'),(False,True),('all','half','empty')):
        s=profiles[0][1];centers=s.ids[::2] if restricted else None;targets=None if neighbors=='all' else s.ids[1::2] if neighbors=='half' else ();records.append(compare(args,f'contact-groups-{mode}-{restricted}-{neighbors}',s,mode,centers=centers,targets=targets))
    for (name,s),geometry,mode in product(profiles[:2],('skew','unwrapped'),('radius','uniform','typed')):
        s=replace(s,cell=Cell(s.cell.lengths,(.2,.1,-.15)))
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'{name}-{geometry}-{mode}',s,mode))
    small=State((17,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1.,)*3),radii=(.51,));large=State(range(27),(1.,)*27,tuple(tuple(map(float,row)) for row in product(range(3),repeat=3)),((0.,)*3,)*27,Cell((3.,)*3),radii=(.51,)*27);mixed=State((17,23),(1.,)*2,((.2,.3,.4),(.9,.8,.7)),((0.,)*3,)*2,Cell((1.7,1.8,1.9),(.2,-.1,.15)),types=(1,2),radii=(.51,.51))
    for (name,s,images),mode,minimum in product((('primitive',small,True),('mixed-primitive',mixed,True),('supercell',large,False)),('radius','uniform','typed'),(4,7)):records.append(compare(args,f'{name}-{mode}-{minimum}',s,mode,minimum,images=images))
    for mode,minimum in product(('radius','uniform'),(1,2)):records.append(compare(args,f'exact-touching-{mode}-{minimum}',boxed(chain(3,1.)),mode,minimum,cutoff=1.))
    audits=[];s=profiles[0][1]
    for mode in ('radius','uniform','typed'):audits.append(compare(args,'audit-outside-group-'+mode,s,mode,network=s.ids[:3],audit='outside-group'))
    for mode in ('radius','uniform'):audits.append(compare(args,'audit-newton-off-'+mode,small,mode,4,images=True,newton=False,audit='newton-off',cutoff=1.03))
    s=boxed(chain(5));audits.append(compare(args,'audit-final-wave-warning',s,minimum=2,tries=3,audit='final-wave'))
    if not audits[-1]['native_converged'] or not audits[-1]['source_convergence_warning']:raise AssertionError('source final-wave convergence warning audit')
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
