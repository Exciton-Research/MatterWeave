"""Static force-subspace minimization against source and analytic constrained wells."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import dist,hypot
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import (Cell,State,ParticleSprings,ForceOverride,AverageForce,ForceProjection,
    LennardJones,MinimizationSettings,minimize,evaluate)
from benchmarks.mass_rotation import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from tests.test_intrinsic_torque import fixture
from tests.test_projected_minimization import MOVES


SETTINGS=MinimizationSettings(ftol=1e-10,maxiter=2000,maxeval=20000,dmax=.1)
MASKS=((0.,)*3,(0.,None,0.),(None,0.,None))
DIRECTIONS=((1.,0.,0.),(1.,2.,-3.),(-.2,.3,.4))


def projection(kind,variant,ids):
    if kind=='freeze':return ForceOverride(MASKS[variant],particles=ids)
    if kind=='average':return AverageForce(MASKS[variant],particles=ids)
    return ForceProjection(DIRECTIONS[variant],kind,particles=ids)


def analytic(reference,start,p,stiffnesses):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(start.ids if p.particles is None else p.particles);indices=tuple(i for i,pid in enumerate(start.ids) if pid in chosen);delta=tuple(tuple(D(x)-D(r) for x,r in zip(row,old)) for row,old in zip(start.positions,reference.positions));answer=[]
        for i,pid in enumerate(start.ids):
            if pid not in chosen:answer.append(reference.positions[i]);continue
            if type(p) is ForceOverride:change=tuple(D(0) if value==0. else -v for value,v in zip(p.force,delta[i]))
            elif type(p) is AverageForce:
                weight=sum(D(stiffnesses[j]) for j in indices);change=tuple(-sum(D(stiffnesses[j])*delta[j][k] for j in indices)/weight if value is not None else -delta[i][k] for k,value in enumerate(p.force))
            else:
                direction=tuple(map(D,p.direction));ratio=sum(a*b for a,b in zip(delta[i],direction))/sum(v*v for v in direction);along=tuple(ratio*v for v in direction);change=tuple(-a if p.mode=='line' else a-d for a,d in zip(along,delta[i]))
            answer.append(tuple(float(D(x)+v) for x,v in zip(start.positions[i],change)))
        return tuple(answer)


def compare(args,name,reference,kind,variant,ids,stiffness,heterogeneous=False,method='cg',norm='two',line_search=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);reference=replace(reference,types=tuple(range(1,len(reference.ids)+1)));style=write_data(root/'system.data',reference)
    if not any(reference.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','group selected id '+' '.join(str(pid+1) for pid in ids) if ids else 'group selected empty']
    if heterogeneous:
        terms=(ParticleSprings.from_state(reference,stiffness=.5,particles=(0,1)),ParticleSprings.from_state(reference,stiffness=2.,particles=(2,3)));stiffnesses=(.5,.5,2.,2.);commands += ['group soft id 1 2','group hard id 3 4','fix softspring soft spring/self .5','fix hardspring hard spring/self 2','fix_modify softspring energy yes','fix_modify hardspring energy yes']
    else:terms=(ParticleSprings.from_state(reference,stiffness=stiffness),);stiffnesses=(stiffness,)*len(reference.ids);commands += [f'fix spring all spring/self {stiffness:.17g}','fix_modify spring energy yes']
    start=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,move)) for row,move in zip(reference.positions,MOVES)),step=7);p=projection(kind,variant,ids);terms=(*terms,p)
    for i,move in enumerate(MOVES,1):commands += [f'group shifted id {i}','displace_atoms shifted move '+' '.join(format(v,'.17g') for v in move)+' units box','group shifted delete']
    if kind in ('freeze','average'):spec=' '.join('NULL' if v is None else '0' for v in MASKS[variant]);style='setforce' if kind=='freeze' else 'aveforce'
    else:spec=' '.join(format(v,'.17g') for v in DIRECTIONS[variant]);style=kind+'force'
    commands += ['fix project selected '+style+' '+spec,'reset_timestep 7','min_style '+method,'min_modify dmax .1 norm '+norm+(' line '+line_search if line_search is not None else ''),'thermo_style custom step pe fnorm fmax','thermo_modify norm no format float %.17g','thermo 1','minimize 0 1e-10 2000 20000','write_dump all custom final.dump id xu yu zu fx fy fz modify sort id format float %.17g'];rows=run_source(args,root,commands,4);owners=dump_rows(root/'final.dump',4)[0];native=minimize(start,terms,replace(SETTINGS,method=method,norm=norm,line_search=line_search or 'backtrack'));expected=analytic(reference,start,p,stiffnesses);analytic_error=float(np.max(abs(np.array(native.state.positions)-np.array(expected))));observed=np.array((rows[-1][1],*owners[:,1:4].ravel(),*owners[:,4:7].ravel()));values=np.array((native.evaluation.energy,*np.array(native.state.positions).ravel(),*np.array(native.evaluation.forces).ravel()));difference=float(np.max(abs(observed-values)/np.maximum(1.,abs(values))))
    source_analytic_error=float(np.max(abs(owners[:,1:4]-np.array(expected))));source_euclidean=rows[-1][2];source_forces=owners[:,4:7];source_norm=(hypot(*(hypot(*row) for row in source_forces)) if norm=='two' else max(hypot(*row) for row in source_forces) if norm=='max' else max(abs(v) for row in source_forces for v in row));native_euclidean=hypot(*(hypot(*row) for row in native.evaluation.forces));bound=max(2e-8,2*(source_euclidean+native_euclidean)*max(1.,1./min(stiffnesses)))
    if not native.converged or analytic_error>2e-9 or not np.isfinite(difference) or difference>bound or source_analytic_error>bound:raise AssertionError((name,native.reason,native.force_norm,analytic_error,difference,bound,rows[-1]))
    screen=(root/'screen.txt').read_text();criterion=next((line.split('=',1)[1].strip() for line in screen.splitlines() if 'Stopping criterion =' in line),'unreported')
    (root/'native.json').write_text(json.dumps(dict(positions=native.state.positions,velocities=native.state.velocities,forces=native.evaluation.forces,energy=native.evaluation.energy,force_norm=native.force_norm,iterations=native.iterations,evaluations=native.evaluations,reason=native.reason,analytic_positions=expected,max_analytic_position_error=analytic_error),indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');record=dict(case=name,method=method,norm=norm,line_search=line_search or 'backtrack',source_line_search=line_search or 'quadratic',frames=1,source_reported_states=len(rows),max_scaled_error=difference,max_analytic_position_error=analytic_error,source_analytic_position_error=source_analytic_error,source_force_norm=source_norm,source_euclidean_force_norm=source_euclidean,source_stopping_criterion=criterion,source_precision_limited=bool(source_norm>SETTINGS.ftol),residual_comparison_bound=bound,native_iterations=native.iterations,source_iterations=int(rows[-1][0])-7);print(json.dumps(record),flush=True);return record


def independent(method='cg',line_search='backtrack'):
    rng=Random(97);records=[]
    for index in range(36):
        reference=fixture();moves=tuple(tuple(rng.uniform(-.5,.5) for k in range(3)) for i in reference.ids);start=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,move)) for row,move in zip(reference.positions,moves)),step=7);stiffnesses=tuple(rng.uniform(.2,3.) for i in reference.ids);terms=tuple(ParticleSprings.from_state(reference,stiffness=k,particles=(pid,)) for pid,k in zip(reference.ids,stiffnesses));kind=('freeze','average','line','plane')[index%4];p=projection(kind,index%3,None if index%2 else (0,2));result=minimize(start,(*terms,p),replace(SETTINGS,method=method,line_search=line_search));expected=analytic(reference,start,p,stiffnesses);error=float(np.max(abs(np.array(result.state.positions)-np.array(expected))))
        if not result.converged or error>2e-9 or result.force_norm>SETTINGS.ftol:raise AssertionError(('100-digit projected quadratic',index,result.reason,error,result.force_norm))
        records.append(dict(case='100-digit-restricted-quadratic',index=index,kind=kind,max_absolute_error=error,force_norm=result.force_norm))
    s=State((0,1),(1.,2.),((2.,2.,2.),(2.9,2.1,2.)),((.1,.2,.3),)*2);result=minimize(s,(LennardJones(),ForceOverride((0.,)*3,particles=(0,))),MinimizationSettings(ftol=1e-9,method=method,line_search=line_search));error=abs(dist(*result.state.positions)-2**(1/6))
    if not result.converged or result.state.positions[0]!=s.positions[0] or error>1e-10:raise AssertionError('closed frozen-owner LJ minimum')
    records.append(dict(case='closed-frozen-owner-LJ',pair_distance=dist(*result.state.positions),max_absolute_error=error));reference=fixture();start=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,move)) for row,move in zip(reference.positions,MOVES)),step=7);spring=ParticleSprings.from_state(reference,stiffness=1.5);result=minimize(start,(spring,ForceOverride((0.,)*3)),replace(SETTINGS,method=method,line_search=line_search))
    if not result.converged or result.iterations or result.evaluation.energy<=0. or result.force_norm:raise AssertionError('closed constrained equilibrium retains reaction energy')
    records.append(dict(case='closed-reaction-energy',energy=result.evaluation.energy,restricted_force_norm=result.force_norm,iterations=result.iterations));result=minimize(start,(spring,ForceProjection((1.,2.,-3.))),MinimizationSettings(maxeval=1,method=method,line_search=line_search))
    if result.converged or result.state is not start or result.evaluations!=1:raise AssertionError('projected minimization honors initial evaluation budget')
    records.append(dict(case='closed-evaluation-budget',reason=result.reason,evaluations=result.evaluations));result=minimize(start,(spring,AverageForce((0.,None,0.),particles=(0,2))),replace(SETTINGS,method=method,line_search=line_search))
    if replace(result.state,positions=start.positions)!=start:raise AssertionError('projected minimization preserves velocity, step and metadata')
    records.append(dict(case='closed-state-metadata',step=result.state.step,velocities=result.state.velocities,unchanged_nonposition_fields=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    def reference(geometry):
        s=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        return s
    for geometry,group,kind,variant,stiffness in product(('orthogonal','skew','unwrapped'),('all','half','empty'),('freeze','average','line','plane'),range(3),(.2,1.5,5.)):
        ref=reference(geometry);ids=ref.ids if group=='all' else (ref.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-{geometry}-{group}-{kind}-{variant}-{stiffness}',ref,kind,variant,ids,stiffness))
    for geometry,group,variant in product(('orthogonal','skew','unwrapped'),('all','half','empty'),range(3)):
        ref=reference(geometry);ids=ref.ids if group=='all' else (ref.ids[::2] if group=='half' else ());records.append(compare(args,f'minimum-heterogeneous-{geometry}-{group}-{variant}',ref,'average',variant,ids,1.,True))
    checks=independent();result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=checks);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_final_frames=sum(r['frames'] for r in records),source_reported_states=sum(r['source_reported_states'] for r in records),independent=len(checks))),flush=True)


if __name__=='__main__':main()
