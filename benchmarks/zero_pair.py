#!/usr/bin/env python3
"""Zero pair cutoff graphs, actual source neighbor observations and restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import combinations,product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import ZeroPair,ZeroBonds,State,Cell,SpecialBonds,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from benchmarks.brownian import continuation
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows


BONDS=((0,1,1),(1,2,1),(2,3,1))


def sample(skew=False):
    positions=((.1,2.,2.),(11.9,2.1,2.),(1.2,2.2,2.3),(2.1,3.,2.8),(3.2,3.4,2.4),(4.1,2.7,2.5),(5.1,3.,2.2),(6.2,3.5,2.))
    return State(range(8),(1.,2.,3.,4.)*2,positions,((.1,-.03,.02),)*8,Cell((12.,13.,14.),(.3,-.2,.1) if skew else (0.,)*3),types=(1,2,3,4)*2)


def local_rows(path):
    lines=iter(path.read_text().splitlines());frames=[]
    while True:
        try:line=next(lines)
        except StopIteration:break
        if line!='ITEM: TIMESTEP':raise AssertionError('source local header')
        step=int(next(lines));header=next(lines)
        if header!='ITEM: NUMBER OF ENTRIES':raise AssertionError('source local size header')
        count=int(next(lines));header=next(lines)
        if header.startswith('ITEM: BOX BOUNDS'):
            for _ in range(3):next(lines)
            header=next(lines)
        if not header.startswith('ITEM: ENTRIES'):raise AssertionError(('source local columns',header))
        records={}
        for _ in range(count):
            row=list(map(float,next(lines).split()));first,second=int(row[1])-1,int(row[2])-1;delta=np.asarray(row[4:7])
            if first>second:first,second=second,first;delta=-delta
            records[first,second]=(row[3],*map(float,delta),*row[7:])
        frames.append((step,records))
    return frames


def matched(args):
    records=[]
    for skew,mix,typed,full,exclusion in product((False,True),('geometric','arithmetic','sixthpower'),(False,True),(False,True),('all','both-zero','coul-keeps')):
        tag='-'.join(map(str,(int(skew),mix,int(typed),int(full),exclusion)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);coeff=((1,1,1.6),(2,2,2.2),(3,3,2.9),(4,4,3.2),(1,3,2.1)) if typed else ();lj=(1.,)*3 if exclusion=='all' else (0.,0.,.5);coul=(1.,)*3 if exclusion in ('all','coul-keeps') else (0.,0.,.5);graph=SpecialBonds(tuple(row[:-1] for row in BONDS),lj,coul);model=ZeroPair(3.5,coeff,mix=mix,full=full,special_bonds=graph);terms=(ZeroBonds(BONDS,((1,),)),model);write_data(root/'system.data',state,dict(bonds=BONDS));commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero 3.5'+(' full' if full else ''),'pair_modify mix '+mix]
        if typed:commands += ['pair_coeff '+str(a)+' '+str(b)+' '+str(radius) for a,b,radius in coeff]
        else:commands+=['pair_coeff * *']
        commands+=['bond_style zero','bond_coeff *','special_bonds lj '+' '.join(map(str,lj))+' coul '+' '.join(map(str,coul)),'neighbor .3 nsq','neigh_modify every 1 delay 0 check yes','fix evolve all nve','timestep .001','compute tags all property/local patom1 patom2','compute values all pair/local dist dx dy dz eng force fx fy fz','dump pairs all local 1 pairs.dump index c_tags[1] c_tags[2] c_values[*]','dump_modify pairs format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','thermo 1','thermo_style custom step pe ke','thermo_modify norm no format float %.17g','run 1'];run_source(args,root,commands,3);raw=local_rows(root/'pairs.dump');owners=dump_rows(root/'owners.dump',8);native=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,potentials=terms,dt=.001,steps=1,pressure=True));maximum=0.;counts=[]
        for (step,reference),owner,frame in zip(raw,owners,native):
            view=replace(state,positions=tuple(map(tuple,frame.positions)),velocities=tuple(map(tuple,frame.velocities)));observed=model.neighbors(view);half={};maximum=max(maximum,float(np.max(abs(frame.positions-owner[:,1:4]))),float(np.max(abs(frame.velocities-owner[:,4:7]))))
            for row in observed:
                if row.first<row.second:half[row.first,row.second]=(row.distance,*row.displacement)
            if set(half)!=set(reference) or len(observed)!=(2 if full else 1)*len(reference):raise AssertionError(('source zero cutoff graph',tag,step,set(half)^set(reference)))
            for key,value in half.items():
                maximum=max(maximum,float(np.max(abs(np.asarray(value)-np.asarray(reference[key][:4])))))
                if any(reference[key][4:]):raise AssertionError('source zero pair single must return exact zero energy and force')
            if np.any(frame.forces) or frame.potential_energy:raise AssertionError('zero pair physical output')
            counts.append(len(observed))
        if len(raw)!=2 or len(owners)!=2 or maximum>8e-13:raise AssertionError(('zero source precision',tag,maximum))
        continuation(root/'phase.npz',native,mid=0);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,potentials=[potential_spec(p) for p in terms],dt=.001,steps=1),indent=2)+'\n');record=dict(case=tag,neighbor_counts=counts,max_geometry_position_velocity=maximum,source_pair_local_requests_half_list=True,native_full_expands_both_directions=full,exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[]
    with localcontext() as context:
        context.prec=100;D=Decimal
        for a,b,mix in product((1e-300,.3,1e300),(2e-300,1.7,2e300),('geometric','arithmetic','sixthpower')):
            model=ZeroPair(1.,((1,1,a),(2,2,b)),mix=mix);wanted=(D(a)*D(b)).sqrt() if mix=='geometric' else (D(a)+D(b))/2 if mix=='arithmetic' else (((D(a)**6+D(b)**6)/2).ln()/6).exp();value=model.cutoff_for(1,2);error=float(abs(D(value)/wanted-1))
            if error>3e-15:raise AssertionError('100-digit cutoff mixing')
            records.append(dict(case='mix-'+str(a)+'-'+str(b)+'-'+mix,expected=float(wanted),actual=value,relative_error=error))
        for mix,full in product(('geometric','arithmetic','sixthpower'),(False,True)):
            positions=tuple((.4*i,.4*j,.4*k) for i in range(4) for j in range(3) for k in range(3));types=tuple(1+i%2 for i in range(len(positions)));state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),types=types);model=ZeroPair(.7,((1,1,.51),(2,2,.83)),mix=mix,full=full);expected=set()
            for i,j in combinations(range(len(positions)),2):
                a=D(.51 if types[i]==1 else .83);b=D(.51 if types[j]==1 else .83);cut=(a*b).sqrt() if mix=='geometric' else (a+b)/2 if mix=='arithmetic' else (((a**6+b**6)/2).ln()/6).exp();distance=sum((D(x)-D(y))**2 for x,y in zip(positions[i],positions[j])).sqrt()
                if distance<cut:expected.add((i,j))
            observed=model.neighbors(state)
            if {(row.first,row.second) for row in observed if row.first<row.second}!=expected or len(observed)!=(2 if full else 1)*len(expected):raise AssertionError('independent 100-digit type cutoff graph')
            records.append(dict(case='graph-'+mix+'-'+str(full),owners=len(positions),neighbors=len(observed),exact_pair_membership=True))
    for tag,positions,cutoff,wanted in [('tiny',((0.,0.,0.),(1e-200,0.,0.),(2e-200,0.,0.)),1.5e-200,2),('large',((0.,0.,0.),(1e200,0.,0.),(2e200,0.,0.)),1.5e200,2),('coincident',((0.,)*3,)*3,1.,3),('strict-boundary',((0.,0.,0.),(1.,0.,0.),(2.,0.,0.)),1.,0)]:
        state=State(range(3),(1.,)*3,positions,((0.,)*3,)*3);model=ZeroPair(cutoff);rows=model.neighbors(state)
        if len(rows)!=wanted or evaluate(state,(model,),virial=True).energy:raise AssertionError('scaled zero geometry range')
        records.append(dict(case=tag,neighbors=len(rows),expected_neighbors=wanted))
    return records


def imported(args):
    records=[]
    for section,nocoeff in product(('Pair Coeffs','PairIJ Coeffs'),(False,True)):
        root=args.out/('import-'+section.replace(' ','-')+'-'+str(nocoeff));root.mkdir(parents=True,exist_ok=True);state=sample(True);path=root/'system.data';write_data(path,state,dict(bonds=BONDS));text=path.read_text()+'\n'+section+'\n\n'
        labels=((i,) for i in range(1,5)) if section=='Pair Coeffs' else ((i,j) for i in range(1,5) for j in range(i,5))
        for row in labels:text+=' '.join(map(str,row))+(' arbitrary ignored text' if nocoeff else (' '+str(1.2+.3*row[0]) if row[0]%2 else ''))+'\n'
        path.write_text(text);payload=dict(version=1,system=dict(file='system.data'),potentials=[dict(style='zero_pair',cutoff=3.5,full=True,lammps_coefficients='zero/nocoeff' if nocoeff else 'zero')],special_bonds=dict(bonds='system',lj=[0.,0.,.5],coul=[0.,0.,.5]),dt=.001,steps=8);input_path=root/'input.json';input_path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(input_path);path.rename(root/'archived-system.data');input_path.rename(root/'archived-input.json');model=run.potentials[0];frames=list(periodic_md(run.state.positions,run.state.velocities,run.state.cell,masses=run.state.masses,types=run.state.types,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True));continuation(root/'phase.npz',frames,mid=3)
        if not model.full or len(model.special_bonds.bonds)!=3:raise AssertionError('imported zero pair metadata/exclusion graph')
        records.append(dict(case=root.name,deleted_original_inputs=True,neighbors=len(model.neighbors(run.state)),coefficients=model.coefficients,exact_checkpoint=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);imports=imported(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,imports=imports);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=2*len(source),independent_controls=len(analytic),deleted_input_controls=len(imports),exact_checkpoints=len(source)+len(imports))),flush=True)


if __name__=='__main__':main()
