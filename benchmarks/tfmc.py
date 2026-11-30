#!/usr/bin/env python3
"""Force-biased MC density, source projections, mass law and portable RNG."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from fractions import Fraction
from itertools import product
import json
from math import exp,expm1,log,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import TFMCIntegrator,tfmc_attempts,State,Cell,Morse,ParticleSprings,UniformField
from matterweave.native import potential_spec
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample,source_setup,motion


def source_fix(delta,temperature,axes=(False,False,False),rotation=False,group='all'):
    return 'fix evolve '+group+' tfmc '+str(delta)+' '+str(temperature)+' 271828 com '+' '.join(str(int(v)) for v in axes)+(' rot' if rotation else '')


def moments(gamma):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;g=abs(D(gamma))
        if not g:return 0.,float(D(1)/6),float(D(1)/15)
        k=2*g;q=(-k).exp() if k<750 else D(0);den=1-q;integrals=[]
        for n in range(4):
            term=D(1);polynomial=term;factorial=1
            for j in range(1,n+1):term*=k/j;polynomial+=term;factorial*=j
            integrals.append(D(factorial)*(1-q*polynomial)/k**(n+1))
        mean=(1+q)/(2*den)-1/k;second=D(1)/3-mean/g;fourth=D(1)/5+(-integrals[0]+4*integrals[1]-6*integrals[2]+4*integrals[3])/den
        return float(mean if gamma>=0 else -mean),float(second),float(fourth)


def cdf(x,gamma):
    x=np.asarray(x,dtype=float);z=x if gamma>=0 else -x;g=abs(gamma)
    if not g:base=np.where(z<=0,.5*(z+1)**2,1-.5*(1-z)**2)
    else:
        k=2*g;q=exp(-k) if k<750 else 0.;den=-expm1(-k) if k<750 else 1.;base=np.empty_like(z);negative=z<0
        with np.errstate(under='ignore'):
            base[negative]=(np.exp(k*z[negative])-q*(1+k*(1+z[negative])))/(k*den);base[~negative]=-np.expm1(-k*(1-z[~negative]))/(k*den)+(z[~negative]-q)/den
    result=base if gamma>=0 else 1-base;return np.where(x<=-1,0.,np.where(x>=1,1.,result))


def law_check(values,gamma):
    values=np.asarray(values);n=len(values);mean,second,fourth=moments(gamma);mean_se=sqrt(max(0.,second-mean*mean)/n);second_se=sqrt(max(0.,fourth-second*second)/n);observed_mean=float(np.mean(values));observed_second=float(np.mean(values*values));ordered=np.sort(values);probability=cdf(ordered,gamma);distance=max(float(np.max(np.arange(1,n+1)/n-probability)),float(np.max(probability-np.arange(n)/n)));bound=sqrt(log(2/1e-6)/(2*n))
    if np.max(abs(values))>1+2e-12 or abs(observed_mean-mean)>6*mean_se+2e-12 or abs(observed_second-second)>6*second_se+2e-12 or distance>bound:raise AssertionError(('tfMC analytic density/moment bounds',gamma,observed_mean,observed_second,distance,bound))
    return dict(samples=n,gamma=gamma,mean=observed_mean,expected_mean=mean,second_moment=observed_second,expected_second_moment=second,mean_standard_error=mean_se,second_standard_error=second_se,predefined_standard_errors=6,cdf_distance=distance,predefined_dkw_bound=bound,dkw_failure_probability=1e-6)


def source_statistics(args):
    records=[];count=4096;masses=tuple((1.,2.,4.,16.)[i%4] for i in range(count));types=tuple(1+i%4 for i in range(count));positions=tuple((1.+(i%16)*.5,1.+((i//16)%16)*.5,1.+(i//256)*.5) for i in range(count));state=State(range(count),masses,positions,((0.,)*3,)*count,Cell((12.,)*3),types=types)
    for index,(delta,temperature,gammas) in enumerate(product((.03,.1),(.1,.3),((.2,1.,-3.),(.5,-2.,5.)))):
        root=args.out/('statistics-'+str(index));root.mkdir(parents=True,exist_ok=True);force=tuple(2*temperature*g/delta for g in gammas);commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix field all addforce '+' '.join(map(str,force)),'fix_modify field energy yes virial no',source_fix(delta,temperature),'thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',count);native=motion(state,TFMCIntegrator(delta,temperature,271828),[UniformField(force=force)],.001,1);checks=[]
        for mass in (1.,2.,4.,16.):
            selected=np.flatnonzero(np.asarray(masses)==mass);bound=delta*(1/mass)**.25
            for axis in range(3):
                gamma=force[axis]*bound/(2*temperature);source_values=(raw[-1][selected,1+axis]-np.asarray(positions)[selected,axis])/bound;native_values=(native[-1].positions[selected,axis]-np.asarray(positions)[selected,axis])/bound;checks.append(dict(mass=mass,axis=axis,source=law_check(source_values,gamma),native=law_check(native_values,gamma)))
        continuation(root/'phase.npz',native,mid=0);record=dict(case=root.name,owners=count,checks=checks,source_native_generators_differ=True,proposal_attempts=tfmc_attempts(native[-1]),exact_rng_attempt_checkpoint=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def project(positions,displacements,masses,axes,rotation):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;mass=list(map(D,masses));total=sum(mass);raw=[list(map(D,row)) for row in displacements];x=[list(map(D,row)) for row in positions]
        if any(axes):
            mean=[sum(m*row[a] for m,row in zip(mass,raw))/total for a in range(3)];x=[[value-(mean[a] if axes[a] else 0) for a,value in enumerate(row)] for row in x]
        if rotation:
            center=[sum(m*row[a] for m,row in zip(mass,x))/total for a in range(3)];arms=[[v-c for v,c in zip(row,center)] for row in x];inertia=[[sum(m*((sum(v*v for v in r) if a==b else 0)-r[a]*r[b]) for m,r in zip(mass,arms)) for b in range(3)] for a in range(3)];momentum=[sum(m*(r[1]*d[2]-r[2]*d[1]) for m,r,d in zip(mass,arms,raw)),sum(m*(r[2]*d[0]-r[0]*d[2]) for m,r,d in zip(mass,arms,raw)),sum(m*(r[0]*d[1]-r[1]*d[0]) for m,r,d in zip(mass,arms,raw))];matrix=[row+[value] for row,value in zip(inertia,momentum)]
            for a in range(3):
                pivot=max(range(a,3),key=lambda i:abs(matrix[i][a]));matrix[a],matrix[pivot]=matrix[pivot],matrix[a];scale=matrix[a][a]
                if not scale:raise ValueError('independent tfMC rotation control requires full-rank inertia')
                matrix[a]=[v/scale for v in matrix[a]]
                for b in range(3):
                    if a==b:continue
                    scale=matrix[b][a];matrix[b]=[u-scale*v for u,v in zip(matrix[b],matrix[a])]
            w=[row[3] for row in matrix];x=[[row[0]-(w[1]*r[2]-w[2]*r[1]),row[1]-(w[2]*r[0]-w[0]*r[2]),row[2]-(w[0]*r[1]-w[1]*r[0])] for row,r in zip(x,arms)]
        return np.asarray(x,dtype=float)


def projection_controls(args):
    records=[]
    for skew,subset in product((False,True),(False,True)):
        state=sample(skew);selected=(0,1,3) if subset else tuple(range(4));group='selected';base=args.out/('projection-'+str(skew)+'-'+str(subset));base.mkdir(parents=True,exist_ok=True);outputs={};native_outputs={};models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        for axes,rotation in product(((False,False,False),(True,False,True),(True,True,True)),(False,True)):
            tag=''.join(str(int(v)) for v in axes)+'-'+str(rotation);root=base/tag;root.mkdir(parents=True,exist_ok=True);commands=source_setup(state,root)+['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1','group selected id '+' '.join(str(i+1) for i in selected),source_fix(.03,.2,axes,rotation,group),'thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);outputs[tag]=dump_rows(root/'owners.dump',4)[-1][:,1:4];frames=motion(state,TFMCIntegrator(.03,.2,271828,particles=selected,com_axes=axes,remove_rotation=rotation),models,.001,1);native_outputs[tag]=frames[-1].positions;continuation(root/'phase.npz',frames,mid=0)
        raw_source=outputs['000-False'];raw_native=native_outputs['000-False'];maximum=np.zeros(2)
        for axes,rotation in product(((False,False,False),(True,False,True),(True,True,True)),(False,True)):
            tag=''.join(str(int(v)) for v in axes)+'-'+str(rotation)
            for index,(raw,collection) in enumerate(((raw_source,outputs),(raw_native,native_outputs))):
                selected_x=raw[list(selected)];displacement=selected_x-np.asarray(state.positions)[list(selected)];wanted=project(selected_x,displacement,[state.masses[i] for i in selected],axes,rotation);maximum[index]=max(maximum[index],float(np.max(abs(wanted-collection[tag][list(selected)]))))
        if max(maximum)>3e-12:raise AssertionError('100-digit source/native tfMC geometric projection')
        record=dict(case=base.name,source_max_projection_error=float(maximum[0]),native_max_projection_error=float(maximum[1]),source_native_streams_compared_separately=True,matched_correction_controls=6,exact_rng_attempt_checkpoints=6);records.append(record);print(json.dumps(record),flush=True)
    return records


def independent(args):
    records=[];axes_choices=((False,False,False),(True,False,True))
    for force_scale,axes,rotation,mass_scale in product((0.,1.,2000.),axes_choices,(False,True),(1.,3.)):
        state=sample();state=replace(state,masses=tuple(mass_scale*m for m in state.masses));delta=.03;temperature=.2;seed=731;force=tuple(force_scale*f for f in (.03,-.02,.01));model=TFMCIntegrator(delta,temperature,seed,com_axes=axes,remove_rotation=rotation);native=motion(state,model,[UniformField(force=force)],.001,8);rng=Random(seed);attempts=0;maximum=0.
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;m=list(map(D,state.masses));minimum=min(m);bounds=[D(delta)*(minimum/mass).sqrt().sqrt() for mass in m];x=[list(map(D,row)) for row in state.positions]
            for frame in native[1:]:
                displacement=[]
                for i in range(4):
                    row=[]
                    for axis in range(3):
                        gamma=D(force[axis])*bounds[i]/(2*D(temperature))
                        while True:
                            xi=D(2*rng.random()-1);u=D(rng.random());attempts+=1
                            if not gamma:probability=1-abs(xi)
                            elif xi<0:probability=((2*gamma*(1+xi)).exp()-1)/((2*gamma).exp()-1)
                            else:probability=(((-2*gamma*(1-xi)).exp())-1)/(((-2*gamma).exp())-1)
                            if probability>=u:break
                        row.append(bounds[i]*xi)
                    displacement.append(row)
                proposed=[[value+move for value,move in zip(row,moves)] for row,moves in zip(x,displacement)];corrected=project(proposed,displacement,state.masses,axes,rotation);x=[list(map(D,row)) for row in corrected];maximum=max(maximum,float(np.max(abs(corrected-frame.positions))))
                if tfmc_attempts(frame)!=attempts:raise AssertionError('independent tfMC accepted proposal sequence')
        if maximum>5e-12:raise AssertionError('100-digit tfMC rejection/mass/projection recurrence')
        records.append(dict(case='decimal-'+str(force_scale)+'-'+str(axes)+'-'+str(rotation)+'-'+str(mass_scale),proposal_attempts=attempts,max_position=maximum))
    return records


def uniform_check(values,positive=False):
    values=np.asarray(values);n=len(values);mean=.5 if positive else 0.;second=1/3;fourth=1/5;mean_se=sqrt((second-mean*mean)/n);second_se=sqrt((fourth-second*second)/n);ordered=np.sort(values);probability=np.clip(ordered if positive else (ordered+1)/2,0.,1.);distance=max(float(np.max(np.arange(1,n+1)/n-probability)),float(np.max(probability-np.arange(n)/n)));bound=sqrt(log(2/1e-6)/(2*n))
    if np.min(values)<(-2e-12 if positive else -1-2e-12) or np.max(values)>1+2e-12 or abs(float(np.mean(values))-mean)>6*mean_se+2e-12 or abs(float(np.mean(values*values))-second)>6*second_se+2e-12 or distance>bound:raise AssertionError('tfMC source uniform-law audit')
    return dict(samples=n,mean=float(np.mean(values)),second_moment=float(np.mean(values*values)),expected_mean=mean,expected_second_moment=second,mean_standard_error=mean_se,second_standard_error=second_se,predefined_standard_errors=6,cdf_distance=distance,predefined_dkw_bound=bound,dkw_failure_probability=1e-6)


def source_audits(args):
    records=[];count=4096;delta=.1;positions=tuple((1.+(i%16)*.5,1.+((i//16)%16)*.5,1.+(i//256)*.5) for i in range(count));state=State(range(count),(1.,)*count,positions,((0.,)*3,)*count,Cell((12.,)*3))
    for tag,temperature,force in (('source-zero-bias',.2,0.),('source-tiny-bias',1.,1e-300),('source-overflowing-exponential',1e-300,1.)):
        root=args.out/tag;root.mkdir(parents=True,exist_ok=True);commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix field all addforce '+' '.join([str(force)]*3),'fix_modify field energy yes virial no',source_fix(delta,temperature),'thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',count);source_values=((raw[-1][:,1:4]-np.asarray(positions))/delta).reshape(-1);native=motion(state,TFMCIntegrator(delta,temperature,271828),[UniformField(force=(force,)*3)],.001,1);native_values=((native[-1].positions-np.asarray(positions))/delta).reshape(-1);source_check=uniform_check(source_values);native_check=uniform_check(native_values,True) if force==1. else law_check(native_values,0.);continuation(root/'phase.npz',native,mid=0);reason='source exp(gamma) overflows, acceptance becomes NaN and the first uniform proposal is used; native retains the one-sided high-bias limit' if force==1. else 'source divides two zero exponential differences at zero/tiny bias and accepts the first uniform proposal; native uses the triangular zero-force limit';record=dict(case=tag,owners=count,source_uniform_law=source_check,native_correct_law=native_check,reason=reason,exact_rng_attempt_checkpoint=True);records.append(record);print(json.dumps(record),flush=True)
    root=args.out/'source-mass-ratio-underflow';root.mkdir(parents=True,exist_ok=True);state=State((0,1),(1e-300,1e300),((0.,)*3,)*2,((0.,)*3,)*2,Cell((8.,)*3),types=(1,2));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *',source_fix(.1,.2),'thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',2);native=motion(state,TFMCIntegrator(.1,.2,271828),[],.001,1)
    if np.any(raw[-1][1,1:4]) or not np.any(native[-1].positions[1]):raise AssertionError('actual source mass-ratio underflow')
    continuation(root/'phase.npz',native,mid=0);records.append(dict(case=root.name,source_heavy_position=raw[-1][1,1:4].tolist(),native_heavy_position=native[-1].positions[1].tolist(),reason='source mass_min/mass underflows before its fourth root; native scales the exponent before taking roots',exact_rng_attempt_checkpoint=True));return records


def range_controls(args):
    records=[]
    for tag,masses,temperature,force in (('zero-bias',(1.,2.,3.),.2,0.),('tiny-bias',(1.,2.,3.),.2,1e-300),('huge-bias',(1.,2.,3.),1e-308,1e308),('mass-quarter-root',(1e-300,1e300),.2,0.)):
        count=len(masses);state=State(range(count),masses,((0.,)*3,)*count,((0.,)*3,)*count,Cell((8.,)*3));native=motion(state,TFMCIntegrator(.1,temperature,71),[UniformField(force=(force,)*3)],.001,1);rng=Random(71);attempts=0;wanted=[]
        with localcontext() as ctx:
            ctx.prec=500;D=Decimal;minimum=min(map(D,masses))
            for mass in masses:
                bound=D(.1)*(minimum/D(mass)).sqrt().sqrt();gamma=D(force)*bound/(2*D(temperature));row=[]
                for axis in range(3):
                    while True:
                        xi=D(2*rng.random()-1);u=D(rng.random());attempts+=1
                        if not gamma:probability=1-abs(xi)
                        elif abs(gamma)>D('1e6'):probability=D(1) if xi*gamma>=0 else D(0)
                        elif xi<0:probability=((2*gamma*(1+xi)).exp()-1)/((2*gamma).exp()-1)
                        else:probability=((-2*gamma*(1-xi)).exp()-1)/((-2*gamma).exp()-1)
                        if probability>=u:break
                    row.append(float(bound*xi))
                wanted.append(row)
        expected=np.asarray(wanted);relative=float(np.max(abs(native[-1].positions-expected)/np.maximum(abs(expected),1e-310)))
        if relative>3e-14 or tfmc_attempts(native[-1])!=attempts:raise AssertionError(('500-digit tfMC range',tag,relative))
        continuation(args.out/(tag+'.npz'),native,mid=0);records.append(dict(case=tag,max_scaled_position=relative,proposal_attempts=attempts,exact_rng_attempt_checkpoint=True))
    return records


def native_controls(args):
    from matterweave import SelfPropulsion,ChargeEquilibration,Recenter
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    records=[]
    for projected,kind in product((False,True),('spring','morse','active','charge')):
        state=sample(True);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7)]
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        elif kind=='charge':state=replace(state,charges=(.2,-.2,.1,-.1));models.extend((ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),Recenter((2.5,None,None))))
        model=TFMCIntegrator(.03,.2,71,com_axes=(projected,)*3,remove_rotation=projected);native=motion(state,model,models,.001,12);root=args.out/('native-'+str(projected)+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',native,mid=3);records.append(dict(case=root.name,frames=len(native),proposal_attempts=tfmc_attempts(native[-1]),exact_rng_attempt_checkpoint=True))
    for reseed in (False,True):
        state=sample();root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);first=TFMCIntegrator(.03,.2,71);second=replace(first,seed=72 if reseed else 71,delta=.01,temperature=.3,com_axes=(True,True,True),remove_rotation=True);payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=1.,integrator=second.to_dict())]),indent=2)+'\n';path=root/'input.json';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(native),deleted_input=True,reseed=reseed,exact_rng_attempt_checkpoint=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);statistics=source_statistics(args);projections=projection_controls(args);checks=independent(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_statistics=statistics,source_projection_controls=projections,independent=checks,native_controls=native,source_audits=audits,range_controls=ranges);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_statistics=len(statistics),matched_source_projection_controls=sum(c['matched_correction_controls'] for c in projections),independent=len(checks),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(statistics)+sum(c['exact_rng_attempt_checkpoints'] for c in projections)+len(native)+len(audits)+len(ranges))),flush=True)


if __name__=='__main__':main()
