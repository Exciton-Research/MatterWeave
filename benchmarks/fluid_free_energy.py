#!/usr/bin/env python3
"""Sample the excess Helmholtz free energy of a periodic 32-particle LJ fluid."""

import argparse
import csv
import hashlib
import json
from math import ceil,sqrt
from pathlib import Path
from statistics import mean,stdev

from benchmarks.reference_throughput import provenance


def interval(values):
    critical={2:12.706204736,3:4.302652730,4:3.182446305,5:2.776445105,
              6:2.570581836,7:2.446911851,8:2.364624252}
    center=mean(values);half=critical[len(values)]*stdev(values)/sqrt(len(values))
    return dict(mean=center,lower=center-half,upper=center+half,replicas=list(values))


def inefficiency(values):
    """Initial positive autocorrelation sum; a finite-sample diagnostic."""
    import numpy as np
    x=np.asarray(values,dtype=float);n=len(x)
    if n<4 or not np.isfinite(x).all():raise ValueError('correlation analysis needs at least four finite samples')
    centered=x-x.mean();variance=float(np.dot(centered,centered)/n)
    if not variance:return dict(g=1.,effective_samples=float(n),constant=True)
    total=0.;last=0
    for lag in range(1,n//2+1):
        correlation=float(np.dot(centered[:-lag],centered[lag:])/((n-lag)*variance))
        if correlation<=0:break
        total+=(1-lag/n)*correlation;last=lag
    g=max(1.,1+2*total)
    return dict(g=g,effective_samples=n/g,constant=False,last_positive_lag=last)


def overlap(reduced,counts,free_energies):
    """O_ij = N_j sum_n W_ni W_nj, with logarithmic MBAR normalization."""
    import numpy as np
    reduced=np.asarray(reduced,dtype=float);counts=np.asarray(counts,dtype=float)
    f=np.asarray(free_energies,dtype=float)
    z=f[:,None]-reduced+np.log(counts)[:,None]
    largest=z.max(axis=0);denominator=largest+np.log(np.exp(z-largest).sum(axis=0))
    weights=np.exp(f[:,None]-reduced-denominator)
    matrix=(weights@weights.T)*counts[None,:]
    if not np.allclose(matrix.sum(axis=1),1.,rtol=0,atol=2e-7):raise AssertionError('MBAR overlap rows do not normalize')
    eigenvalues=np.linalg.eigvals(matrix)
    if np.max(abs(eigenvalues.imag))>1e-7:raise AssertionError('MBAR overlap eigenvalues are not real')
    ordered=np.sort(eigenvalues.real)[::-1]
    return dict(matrix=matrix.tolist(),eigenvalues=ordered.tolist(),spectral_gap=float(1-ordered[1]),
                adjacent=[float((matrix[i,i+1]+matrix[i+1,i])/2) for i in range(len(counts)-1)])


def initial(seed,temperature,density):
    import numpy as np
    rng=np.random.default_rng(seed);box=(32/density)**(1/3)
    basis=np.asarray(((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.)))
    positions=np.concatenate([(basis+cell)*box/2 for cell in np.ndindex((2,)*3)])
    positions+=rng.uniform(-.02,.02,positions.shape)
    return positions,rng.normal(0,sqrt(temperature),positions.shape),(box,)*3


def sample(settings,out):
    import numpy as np
    from matterweave import Cell,Langevin,LennardJones,NumpySoftCoreLennardJones,State,evaluate
    from matterweave.array_md import periodic_md
    grid=settings['activations'];temperature=settings['temperature'];n=32
    models=[NumpySoftCoreLennardJones(activation=value,cutoff_mode='force_shift') for value in grid]
    columns=['timestep_index','replica','window','step','kinetic','pressure','structure']+['energy_'+str(i) for i in range(len(grid))]
    controls=[]
    with (out/'samples.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n');writer.writeheader()
        for index,dt in enumerate(settings['timesteps']):
            burn=round(settings['burn_time']/dt);stride=round(settings['sample_interval']/dt)
            total=round((settings['burn_time']+settings['production_time'])/dt)
            if stride<1:raise ValueError('sample interval must be at least the timestep')
            for replica in range(settings['replicas']):
                for window,model in enumerate(models):
                    seed=310001+10000*index+100*replica+window
                    positions,velocities,box=initial(seed,temperature,settings['density']);cell=Cell(box)
                    frames=periodic_md(positions,velocities,box,potentials=[model],dt=dt,steps=total,
                                       thermostat=Langevin(temperature,.5,seed+1000000),pressure=True)
                    count=0
                    for frame in frames:
                        if frame.step<=burn or (frame.step-burn)%stride:continue
                        state=State(range(n),(1.,)*n,frame.positions,frame.velocities,cell)
                        energies=[evaluate(state,[target]).energy for target in models]
                        if abs(energies[window]-frame.potential_energy)>1e-10*max(1.,abs(frame.potential_energy)):
                            raise AssertionError('sampled and cross-state energies disagree')
                        if not window:
                            assert energies[0]==0.
                            assert abs(frame.pressure_tensor.scalar-2*frame.kinetic_energy/(3*cell.volume))<1e-12
                        if window==len(grid)-1 and not count:
                            ordinary=evaluate(state,[LennardJones(1.,1.,2.5,cutoff_mode='force_shift')],virial=True)
                            accelerated=evaluate(state,[model],virial=True)
                            error=max(abs(ordinary.energy-accelerated.energy),float(np.max(abs(np.asarray(ordinary.forces)-accelerated.forces))),float(np.max(abs(np.asarray(ordinary.virial)-accelerated.virial))))
                            if error>2e-10:raise AssertionError(('ordinary LJ endpoint',error))
                            controls.append(dict(timestep_index=index,replica=replica,maximum_absolute_error=error))
                        phase=2*np.pi*frame.positions/box[0]
                        structure=float(np.mean(np.abs(np.exp(1j*phase).sum(axis=0))**2)/n)
                        row=dict(timestep_index=index,replica=replica,window=window,step=frame.step,
                                 kinetic=frame.kinetic_energy,pressure=frame.pressure_tensor.scalar,structure=structure)
                        row.update({'energy_'+str(i):value for i,value in enumerate(energies)})
                        writer.writerow(row);count+=1
                    assert count==round(settings['production_time']/settings['sample_interval'])
                    stream.flush();print(json.dumps(dict(dt=dt,replica=replica,activation=grid[window],samples=count)),flush=True)
    return controls


def analyze_windows(windows,settings,*,mbar=True):
    import numpy as np
    from matterweave import bennett_free_energy,multistate_free_energy
    temperature=settings['temperature'];energy=[np.asarray(w['energy']) for w in windows]
    diagnostics=[];indices=[]
    for i,(window,values) in enumerate(zip(windows,energy)):
        neighbor=i+1 if i<len(windows)-1 else i-1
        work=(values[:,neighbor]-values[:,i])/temperature
        acceptance=np.exp(-np.logaddexp(0.,work))
        diagnostics.append(dict(energy=inefficiency(values[:,i]),kinetic=inefficiency(window['kinetic']),
                                acceptance=inefficiency(acceptance),structure=inefficiency(window['structure'])))
        g=max(diagnostics[-1][name]['g'] for name in ('energy','kinetic','acceptance'))
        indices.append(np.arange(0,len(values),ceil(g)))
    selected=[values[index] for values,index in zip(energy,indices)];counts=[len(v) for v in selected]
    increments=[bennett_free_energy(selected[i][:,i+1]-selected[i][:,i],selected[i+1][:,i]-selected[i+1][:,i+1],temperature) for i in range(len(windows)-1)]
    result=dict(bar_per_particle=sum(increments)/32,bar_increments=increments,selected_counts=counts,correlation=diagnostics)
    if mbar:
        reduced=np.concatenate(selected,axis=0).T/temperature
        estimate=multistate_free_energy(reduced,counts,temperature=temperature)
        result.update(mbar_per_particle=estimate.free_energies[-1]/32,mbar_iterations=estimate.iterations,
                      mbar_solver_residual=estimate.residual,overlap=overlap(reduced,counts,estimate.reduced_free_energies))
    return result


def analyze(out):
    import numpy as np
    environment=json.loads((out/'environment.json').read_text());settings=environment['settings'];k=len(settings['activations'])
    data={}
    with (out/'samples.csv').open() as stream:
        for row in csv.DictReader(stream):
            key=tuple(int(row[name]) for name in ('timestep_index','replica','window'))
            values=data.setdefault(key,dict(energy=[],kinetic=[],pressure=[],structure=[]))
            values['energy'].append([float(row['energy_'+str(i)]) for i in range(k)])
            for field in ('kinetic','pressure','structure'):values[field].append(float(row[field]))
    cases=[]
    for index,dt in enumerate(settings['timesteps']):
        replicas=[]
        for replica in range(settings['replicas']):
            windows=[data[index,replica,window] for window in range(k)]
            expected=round(settings['production_time']/settings['sample_interval'])
            if any(len(w['energy'])!=expected for w in windows):raise ValueError('sample file is incomplete for the declared production duration')
            result=analyze_windows(windows,settings)
            result['replica']=replica
            result['ideal_pressure']=mean(windows[0]['pressure'])
            result['temperature_by_window']=[2*mean(w['kinetic'])/(3*32) for w in windows]
            result['energy_half_means']=[[mean(np.asarray(w['energy'])[:len(w['energy'])//2,j]),mean(np.asarray(w['energy'])[len(w['energy'])//2:,j])] for j,w in enumerate(windows)]
            result['prefixes']=[]
            count=len(windows[0]['energy'])
            for prefix in sorted(set((count//4,count//2,count))):
                if prefix<4:continue
                estimate=analyze_windows([{field:values[:prefix] for field,values in w.items()} for w in windows],settings,mbar=False)
                result['prefixes'].append(dict(observations_per_window=prefix,physical_time=prefix*settings['sample_interval'],bar_per_particle=estimate['bar_per_particle']))
            replicas.append(result);print(json.dumps(dict(dt=dt,replica=replica,bar=result['bar_per_particle'],mbar=result['mbar_per_particle'],overlap_gap=result['overlap']['spectral_gap'])),flush=True)
        cases.append(dict(dt=dt,bar_per_particle=interval([r['bar_per_particle'] for r in replicas]),
                          mbar_per_particle=interval([r['mbar_per_particle'] for r in replicas]),
                          ideal_pressure=interval([r['ideal_pressure'] for r in replicas]),replicas=replicas))
    report=dict(environment=environment,settings=settings,cases=cases,samples_sha256=hashlib.sha256((out/'samples.csv').read_bytes()).hexdigest(),
                analysis_program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),analysis_environment=provenance(),
                uncertainty='Approximate pointwise Student intervals across independent replica estimates. Frames are thinned using estimated energy, kinetic and adjacent acceptance autocorrelations; slow structural modes are separately reported. Prefixes are correlated. These diagnostics do not prove equilibration or calibrated interval coverage.',
                thermodynamic_quantity='[F(fully activated force-shifted LJ)-F(ideal gas)]/N at fixed N,V,T; reduced energy units with k_B=1. No infinite-system or material-specific claim.')
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n');return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--analyze-only',action='store_true')
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if not args.analyze_only:
        settings=dict(particles=32,density=.2,temperature=1.5,activations=[0.,.2,.4,.6,.8,.9,1.],
                      timesteps=[.004,.002],replicas=8,burn_time=4.,production_time=16.,sample_interval=.1,
                      thermostat='Langevin(T=1.5, damp=0.5); all 3N degrees; no COM removal',
                      potential='NumpySoftCoreLennardJones(epsilon=1,sigma=1,exponent=2,softness=0.5,cutoff=2.5,cutoff_mode=force_shift)',
                      seed_rule='310001 + 10000*timestep_index + 100*replica + window',smoke=args.smoke)
        if args.smoke:settings.update(timesteps=[.004],replicas=2,burn_time=.2,production_time=.4,sample_interval=.02)
        environment=dict(environment=provenance(),settings=settings,program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (args.out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
        controls=sample(settings,args.out);environment['ordinary_endpoint_controls']=controls
        (args.out/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    analyze(args.out)


if __name__=='__main__':main()
