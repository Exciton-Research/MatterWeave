"""Time-origin correlations, source windows, integration and Green-Kubo scaling."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import ceil,sin
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import time_correlations,correlation_integral,green_kubo_conductivity,heat_flux,Cell
from benchmarks.chunk_springs import run_source
from benchmarks.heat_flux import particle_fields,potentials
from tests.test_time_correlations import literal,integral_literal
from tests.test_heat_flux import fixture


def signal(kind,width):
    if kind=='constant':return [str(i+1) for i in range(width)],lambda step:tuple(float(i+1) for i in range(width))
    if kind=='ramp':return [f'{i+1}*step+{(i-1)*.25:.17g}' for i in range(width)],lambda step:tuple((i+1)*step+(i-1)*.25 for i in range(width))
    return [f'sin(.1*step+{.3*i:.17g})+{.2*(i+1):.17g}' for i in range(width)],lambda step:tuple(sin(.1*step+.3*i)+.2*(i+1) for i in range(width))


def deck(expressions,kind,every,repeat,frequency,ave,start,prefactor,group,temperature,volume,boltzmann,extensive,conversion,integrals=True):
    pairs=time_correlations((tuple(0. for _ in expressions),),pairs=kind,max_lag=0).pairs;commands=['units lj','atom_style atomic','region box block 0 2 0 2 0 2','create_box 1 box','create_atoms 1 single .5 .5 .5','mass * 1','pair_style zero .1','pair_coeff * *','group empty empty']+[f'variable s{i} equal "{expression}"' for i,expression in enumerate(expressions)];commands += [f'fix samples {group} ave/correlate {every} {repeat} {frequency} '+' '.join(f'v_s{i}' for i in range(len(expressions)))+f' type {kind} ave {ave} start {start} prefactor {prefactor:.17g} file samples.correlate'];fields=[f'f_samples[{row}][{column}]' for row in range(1,repeat+1) for column in range(1,len(pairs)+3)]
    if integrals:
        for i in range(len(pairs)):commands += [f'variable i{i} equal trap(f_samples[{i+3}])*{every}'];fields += [f'v_i{i}']
    transport=integrals and len(expressions) in (2,3)
    if transport:
        for i in range(len(pairs)):
            formula=f'v_i{i}*{conversion:.17g}/({boltzmann:.17g}*{temperature:.17g}*{temperature:.17g}*{volume:.17g})' if extensive else f'v_i{i}*{conversion:.17g}*{volume:.17g}/({boltzmann:.17g}*{temperature:.17g}*{temperature:.17g})';commands += [f'variable k{i} equal "{formula}"'];fields += [f'v_k{i}']
    commands += ['thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g',f'thermo {frequency}'];return commands,pairs,len(fields)+1


def compare(args,name,kind,width,signal_kind,every,repeat,frequency,ave,start,prefactor,*,group='all',expressions=None,value_fn=None,audit=None,temperature=.4,volume=8.,boltzmann=.5,extensive=True,conversion=1.5):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    if expressions is None:expressions,value_fn=signal(signal_kind,width)
    commands,pairs,output_width=deck(expressions,kind,every,repeat,frequency,ave,start,prefactor,group,temperature,volume,boltzmann,extensive,conversion,integrals=audit is None or audit=='temperature-square');end=(ceil(start/frequency)+3)*frequency;commands += [f'run {end}'];source=run_source(args,root,commands,output_width);first=ceil(start/every)*every;native=[];error=0.;matched=0;different=False
    for row in source:
        step=int(row[0]);begin=first if ave=='running' else max(first,step-frequency);times=tuple(range(begin,step+1,every))
        if not times:continue
        samples=tuple(value_fn(t) for t in times);correlation=time_correlations(samples,max_lag=repeat-1,pairs=kind,sample_interval=float(every),prefactor=prefactor);values=tuple(v for lag,count,data in zip(correlation.times,correlation.counts,correlation.values) for v in (lag,count,*data));observed=np.array(row[1:1+len(values)]);expected=np.array(values)
        if audit:different=different or not np.all(np.isfinite(observed)) or not np.allclose(observed,expected,rtol=1e-10,atol=0.)
        else:error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))))
        entry=dict(step=step,samples=samples,correlation=asdict(correlation));matched+=1
        if all(correlation.counts) and audit is None or all(correlation.counts) and audit=='temperature-square':
            integral=correlation_integral(correlation);observed_integral=np.array(row[1+len(values):1+len(values)+len(pairs)]);expected_integral=np.array(integral.values[-1]);error=max(error,float(np.max(abs(observed_integral-expected_integral)/np.maximum(1.,abs(expected_integral)))) if pairs else 0.);entry['integral']=asdict(integral)
            if width in (2,3):
                conductivity=green_kubo_conductivity(correlation,temperature,volume,boltzmann=boltzmann,extensive=extensive,conversion=conversion,dimension=width);observed_transport=np.array(row[1+len(values)+len(pairs):]);expected_transport=np.array(conductivity.values[-1]);entry['conductivity']=asdict(conductivity)
                if audit=='temperature-square':different=different or not np.allclose(observed_transport,expected_transport,rtol=1e-10,atol=0.)
                else:error=max(error,float(np.max(abs(observed_transport-expected_transport)/np.maximum(1.,abs(expected_transport)))) if pairs else 0.)
        native.append(entry)
    if not matched:raise AssertionError('source correlation outputs must contain sampled values')
    if audit:
        if not different:raise AssertionError(('source correlation range audit must differ',name))
    elif not np.isfinite(error) or error>8e-13:raise AssertionError((name,error,source,native))
    header=(root/'samples.correlate').read_text().splitlines()[2].split()[4:];expected_header=[f'v_s{i}*v_s{j}' for i,j in pairs]
    if header!=expected_header:raise AssertionError(('source correlation file pair order',header,expected_header))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in source],indent=2)+'\n');record=dict(case=name,frames=matched,raw_outputs=len(source),max_scaled_error=None if audit else error,audit=audit);print(json.dumps(record),flush=True);return record


def rejected_frequency(args):
    root=args.out/'audit-frequency-bound';root.mkdir(parents=True,exist_ok=True);commands,pairs,width=deck(['step'],'auto',1,3,2,'one',0,1.,'all',.4,8.,.5,True,1.);commands += ['run 4'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if not completed.returncode or 'Inconsistent fix ave/correlate' not in completed.stdout:raise AssertionError('source requires frequency >= repeat*every')
    actual=time_correlations((0.,1.,2.),max_lag=2);(root/'native.json').write_text(json.dumps(asdict(actual),indent=2)+'\n');return dict(case=root.name,source_rejected=True,native_batch_valid=True)


def independent():
    rng=Random(79);records=[];modes=('auto','upper','lower','auto/upper','auto/lower','full','first')
    for i in range(36):
        width=1+i%4;rows=tuple(tuple(rng.uniform(-2.,2.) for k in range(width)) for t in range(7));mode=modes[i%7];demean=bool(i%2);prefactor=.4 if i%3 else -.4;correlation=time_correlations(rows,max_lag=5,pairs=mode,demean=demean,prefactor=prefactor,sample_interval=.2);expected=literal(rows,correlation.pairs,5,demean=demean,prefactor=prefactor);error=max((abs(a-b) for row,target in zip(correlation.values,expected) for a,b in zip(row,target)),default=0.);integral=correlation_integral(correlation,prefactor=.4);expected_integral=integral_literal(correlation,prefactor=.4);integration_error=max((abs(a-b) for row,target in zip(integral.values,expected_integral) for a,b in zip(row,target)),default=0.)
        if max(error,integration_error)>8e-15:raise AssertionError('100-digit time correlations and trapezoidal integrals')
        records.append(dict(case='100-digit-random',index=i,max_absolute_error=error,integration_error=integration_error))
    correlation=time_correlations(((1.,2.,3.),)*9,max_lag=4,sample_interval=.25);conductivity=green_kubo_conductivity(correlation,2.,4.,boltzmann=.5)
    if conductivity.values[-1]!=(.125,.5,1.125) or conductivity.isotropic[-1]!=7/12:raise AssertionError('closed constant-current transport slope')
    records.append(dict(case='closed-constant-current',last_diagonal=conductivity.values[-1],isotropic=conductivity.isotropic[-1]))
    rows=tuple(float(i) for i in range(101));actual=time_correlations(rows,max_lag=100);error=0.
    for lag,row in zip(actual.lags,actual.values):
        n=101-lag;expected=((n-1)*n*(2*n-1)/6+lag*(n-1)*n/2)/n;error=max(error,abs(row[0]-expected)/max(1.,abs(expected)))
    if error>4e-16:raise AssertionError('closed finite-ramp time-origin sum')
    records.append(dict(case='closed-ramp-correlation',max_scaled_error=error))
    correlation=time_correlations(((1e154,)*3,)*3,max_lag=1,sample_interval=1e308);actual=green_kubo_conductivity(correlation,1e200,1e200);expected=integral_literal(correlation,denominator=(1.,1e200,1e200,1e200));error=max(abs(a/b-1.) for a,b in zip(actual.values[-1],expected[-1]))
    if error>7e-16:raise AssertionError('transport scaling before unrepresentable integral and temperature square')
    records.append(dict(case='closed-transport-range',relative_error=error))
    correlation=time_correlations(((1.,2.),)*9,max_lag=4,sample_interval=.25);plane=green_kubo_conductivity(correlation,2.,4.,boltzmann=.5,dimension=2)
    if plane.isotropic[-1]!=.3125:raise AssertionError('closed two-dimensional isotropic scaling')
    records.append(dict(case='closed-planar-conductivity',isotropic=plane.isotropic[-1]));return records


def continuations(args):
    from matterweave import NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));kinetic,potential,stress=particle_fields(current,'angles',True,False);return heat_flux(current,potential,stress).total
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=potentials('angles'),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);series=tuple(map(observe,frames));after=series[:4]+tuple(observe(f) for f in restart(path,steps=4,pressure=True));a=time_correlations(series,max_lag=4,pairs='full',sample_interval=.0001,demean=True);b=time_correlations(after,max_lag=4,pairs='full',sample_interval=.0001,demean=True)
            if series!=after or a!=b or correlation_integral(a)!=correlation_integral(b) or green_kubo_conductivity(a,.1,512.)!=green_kubo_conductivity(b,.1,512.):raise AssertionError('retained prefix plus restored heat-current tail must preserve correlations and transport')
            (args.out/(name+'.json')).write_text(json.dumps(dict(samples=series,correlation=asdict(a),integral=asdict(correlation_integral(a)),conductivity=asdict(green_kubo_conductivity(a,.1,512.))),indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True,retained_prefix=4))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];audits=[];modes=('auto','upper','lower','auto/upper','auto/lower','full','first')
    for kind,width,signal_kind,every,repeat,ave,start in product(modes,(1,2,3),('constant','ramp','wave'),(1,2),(1,4),('one','running'),(0,3)):
        prefactor=dict(constant=.4,ramp=1.,wave=-.4)[signal_kind];frequency=repeat*every;records.append(compare(args,f'{kind}-{width}-{signal_kind}-{every}-{repeat}-{ave}-{start}',kind,width,signal_kind,every,repeat,frequency,ave,start,prefactor,extensive=signal_kind!='wave'))
    for kind,signal_kind,ave in product(modes,('constant','ramp','wave'),('one','running')):records.append(compare(args,f'four-columns-{kind}-{signal_kind}-{ave}',kind,4,signal_kind,1,4,4,ave,0,1.5))
    for width,ave,every in product((2,3,4),('one','running'),(1,2)):records.append(compare(args,f'empty-fix-group-{width}-{ave}-{every}','full',width,'ramp',every,3,3*every,ave,0,.4,group='empty'))
    for name,value,prefactor in (('product-overflow',1e200,1e-200),('product-underflow',1e-200,1e200),('sum-overflow',1e154,1.),('prefactor-overflow',1.,1e308)):
        audits.append(compare(args,'audit-'+name,'auto',1,'custom',1,4,4,'running',0,prefactor,expressions=[format(value,'.17g')],value_fn=lambda step,value=value:(value,),audit=name))
    audits.append(compare(args,'audit-signed-products','upper',2,'custom',1,4,4,'running',0,.25,expressions=['1e308','2*(1-2*(step%2))'],value_fn=lambda step:(1e308,2. if step%2==0 else -2.),audit='signed-products'))
    audits.append(compare(args,'audit-temperature-square','auto',3,'custom',1,4,4,'running',0,1.,expressions=['1e150']*3,value_fn=lambda step:(1e150,)*3,audit='temperature-square',temperature=1e200,volume=1.,boltzmann=1.,conversion=1.));audits.append(rejected_frequency(args));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
