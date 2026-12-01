#!/usr/bin/env python3
"""Generate physical results, tables and figure data for the fluid manuscript."""

import argparse
import csv
import hashlib
import json
from math import log10,sqrt
from pathlib import Path
from statistics import mean,stdev
import sys

if __package__:
    from .provenance import verify_runtime
else:
    from provenance import verify_runtime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DATA=ROOT/'benchmarks/results/fluid-free-energy'
GENERATED=ROOT/'paper/generated'


def center(values):
    assert len(values)==8
    return mean(values),2.364624252*stdev(values)/sqrt(8)


def table(path,rows):
    with path.open('w',newline='') as stream:
        # Plot data need fewer digits than the raw evidence. A fixed format
        # avoids last-bit statistics.sqrt differences between Python versions.
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader()
        writer.writerows({key:format(value,'.12g') if isinstance(value,float) else value for key,value in row.items()} for row in rows)


def uncertainty(record):return (record['upper']-record['lower'])/2


def sci(value):
    if not value:return '0'
    mantissa,exponent=f'{value:.1e}'.split('e')
    return mantissa+r'\times10^{'+str(int(exponent))+'}'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--historical-snapshot',action='store_true');args=parser.parse_args()
    report=json.loads((DATA/'results.json').read_text());settings=report['settings']
    assert settings['refined'] and not settings['smoke'] and settings['replicas']==8 and settings['particles']==32
    assert settings['activations']==[0.,.2,.3,.4,.6,.8,.9,1.] and settings['timesteps']==[.004,.002]
    for name in ('samples','structure'):
        assert hashlib.sha256((DATA/(name+'.csv')).read_bytes()).hexdigest()==report[name+'_sha256']
    validation=json.loads((ROOT/'benchmarks/results/softcore-numpy/validation.json').read_text())
    runtime=report['environment']['environment']['module_sha256']
    verify_runtime(runtime,historical=args.historical_snapshot,commit=validation['runtime_commit'])
    assert report['analysis_environment']['module_sha256']==runtime
    assert report['environment']['matched_pilot']['recorded_values_identical']
    GENERATED.mkdir(exist_ok=True)
    summary=[];endpoint=[r'\begin{tabular}{rrrr}',r'\toprule',r'$\Delta t^*$ & Seven windows & Eight windows & Paired change \\',r'\midrule']
    efficiency=[r'\begin{tabular}{rrrr}',r'\toprule',r'$\Delta t^*$ & Call ratio & Cost--variance ratio & Bootstrap interval \\',r'\midrule']
    for case in report['cases']:
        coarse=case['paired_coarse_mbar'];refined=case['mbar_per_particle'];difference=case['paired_endpoint_change'];cost=case['cost_normalized_variance']
        endpoint.append(f"{case['dt']:.3f} & ${coarse['mean']:.4f} \\pm {uncertainty(coarse):.4f}$ & ${refined['mean']:.4f} \\pm {uncertainty(refined):.4f}$ & ${difference['mean']:.4f} \\pm {uncertainty(difference):.4f}$ \\\\")
        lower,upper=cost['paired_bootstrap_interval'];ratio=cost['refined_evaluator_calls']/cost['coarse_evaluator_calls']
        efficiency.append(f"{case['dt']:.3f} & {ratio:.3f} & {cost['ratio']:.3f} & $[{lower:.3f}, {upper:.3f}]$ \\\\")
        summary.append(dict(dt=case['dt'],coarse=coarse,refined=refined,paired_change=difference,cost_normalized_variance=cost))
    for name,lines in (('research-endpoints.tex',endpoint),('research-efficiency.tex',efficiency)):
        lines.extend((r'\bottomrule',r'\end{tabular}'));(GENERATED/name).write_text('\n'.join(lines)+'\n')
    fine=report['cases'][1];coarse_case=report['cases'][0];replicas=fine['replicas'];grid=settings['activations'];keep=[i for i,value in enumerate(grid) if value!=.3]
    profiles=[]
    for i,activation in enumerate(grid):
        f,fe=center([r['mbar_profile_per_particle'][i] for r in replicas])
        u,ue=center([r['mean_energy_per_particle'][i] for r in replicas])
        coordination,ce=center([r['mean_coordination_by_window'][i] for r in replicas])
        profiles.append(dict(activation=activation,free_energy=f,free_energy_error=fe,energy=u,energy_error=ue,coordination=coordination,coordination_error=ce))
    table(GENERATED/'research-profile.csv',profiles)
    old=[]
    for j,i in enumerate(keep):
        f,fe=center([r['paired_coarse']['mbar_profile_per_particle'][j] for r in replicas]);old.append(dict(activation=grid[i],free_energy=f,free_energy_error=fe))
    table(GENERATED/'research-coarse-profile.csv',old)
    for name,n in (('coarse',7),('refined',8)):
        matrices=[r['paired_coarse']['overlap']['matrix'] if name=='coarse' else r['overlap']['matrix'] for r in replicas]
        rows=[dict(i=i,j=j,overlap=mean(m[i][j] for m in matrices),log_overlap=log10(max(1e-6,mean(m[i][j] for m in matrices)))) for i in range(n) for j in range(n)]
        table(GENERATED/('research-overlap-'+name+'.csv'),rows)
    distributions={}
    with (DATA/'structure.csv').open() as stream:
        for row in csv.DictReader(stream):
            if int(row['timestep_index'])!=1:continue
            key=(int(row['window']),float(row['radius_lower']),float(row['radius_upper']))
            distributions.setdefault(key,[]).append(float(row['g']))
    rdf=[]
    for low,high in sorted({(a,b) for i,a,b in distributions}):
        row=dict(radius=(low+high)/2)
        for label,activation in (('ideal',0.),('low',.2),('mid',.3),('high',.4),('full',1.)):
            value,error=center(distributions[grid.index(activation),low,high]);row[label]=value;row[label+'_error']=error
        rdf.append(row)
    table(GENERATED/'research-rdf.csv',rdf)
    prefixes=[]
    for i,prefix in enumerate(replicas[0]['prefixes']):
        value,error=center([r['prefixes'][i]['bar_per_particle'] for r in replicas]);prefixes.append(dict(time=prefix['physical_time'],free_energy=value,error=error))
    table(GENERATED/'research-length.csv',prefixes)
    from matterweave import SoftCoreLennardJones
    cores={}
    for label,activation in (('Low',.2),('Middle',.3),('High',.4)):
        model=SoftCoreLennardJones(activation=activation,cutoff_mode='force_shift');raw,_=model.radial(0.);edge,force=model.radial(model.cutoff)
        cores['FluidCore'+label]=f'{(raw-edge-model.cutoff*force)/settings["temperature"]:.2f}'
    fine_cost=fine['cost_normalized_variance'];gap=fine['paired_endpoint_change'];step=fine['mbar_per_particle']['mean']-coarse_case['mbar_per_particle']['mean']
    step_error=2.364624252*sqrt(stdev(fine['mbar_per_particle']['replicas'])**2/8+stdev(coarse_case['mbar_per_particle']['replicas'])**2/8)
    low=grid.index(.2);high=grid.index(.4);mid=grid.index(.3)
    macros=dict(FluidFineF=f"{fine['mbar_per_particle']['mean']:.4f}",FluidFineError=f"{uncertainty(fine['mbar_per_particle']):.4f}",
                FluidCoarseF=f"{coarse_case['mbar_per_particle']['mean']:.4f}",FluidCoarseError=f"{uncertainty(coarse_case['mbar_per_particle']):.4f}",
                FluidPairedChange=f"{gap['mean']:.4f}",FluidPairedChangeError=f"{uncertainty(gap):.4f}",
                FluidCostRatio=f"{fine_cost['ratio']:.3f}",FluidCostLower=f"{fine_cost['paired_bootstrap_interval'][0]:.3f}",FluidCostUpper=f"{fine_cost['paired_bootstrap_interval'][1]:.3f}",
                FluidStepChange=f'{step:.4f}',FluidStepError=f'{step_error:.4f}',FluidContactLow=f"{profiles[low]['coordination']:.3f}",FluidContactMiddle=f"{profiles[mid]['coordination']:.3f}",FluidContactHigh=f"{profiles[high]['coordination']:.3f}",
                FluidOverlapOriginal=f"{mean(r['paired_coarse']['overlap']['adjacent'][1] for r in replicas):.3f}",
                FluidOverlapLeft=f"{mean(r['overlap']['adjacent'][1] for r in replicas):.3f}",FluidOverlapRight=f"{mean(r['overlap']['adjacent'][2] for r in replicas):.3f}",
                FluidSelectedMin=str(min(n for r in replicas for n in r['selected_counts'])),FluidSelectedMax=str(max(n for r in replicas for n in r['selected_counts'])),
                FluidNullDifference=sci(max(case['replicas'][0]['unsampled_midpoint_endpoint_difference'] for case in report['cases'])),
                FluidIdealPressure=f"{fine['ideal_pressure']['mean']:.4f}",FluidIdealPressureError=f"{uncertainty(fine['ideal_pressure']):.4f}")
    macros.update(cores)
    (GENERATED/'research-numbers.tex').write_text(''.join('\\newcommand{\\'+name+'}{'+value+'}\n' for name,value in macros.items()))
    conclusion=('The point estimate favors the added window, while the bootstrap interval includes equal cost-normalized variance.' if fine_cost['ratio']<1<=fine_cost['paired_bootstrap_interval'][1] else
                'The paired bootstrap interval lies below unity for this exploratory comparison.' if fine_cost['paired_bootstrap_interval'][1]<1 else
                'The added window does not lower the point estimate of cost-normalized variance in this data set.')
    (GENERATED/'research-interpretation.tex').write_text(conclusion+'\n')
    inputs=[DATA/'results.json',DATA/'environment.json',DATA/'samples.csv',DATA/'structure.csv',ROOT/'benchmarks/results/fluid-pilot/results.json',ROOT/'benchmarks/results/softcore-numpy/validation.json']
    evidence=dict(runtime_commit=validation['runtime_commit'],runtime_modules_sha256=runtime,
                  inputs={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
                  settings=settings,matched_pilot=report['environment']['matched_pilot'],summary=summary,macros=macros,
                  limits='Exploratory finite-system study of one density and temperature. The midpoint was chosen after a pilot. Intervals are pointwise and approximate. Cost uses evaluator calls, not wall time. Precision does not establish absolute free-energy accuracy or bulk-material behavior.')
    (ROOT/'paper/research-evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('Generated physical profiles, pair distributions, overlap matrices and paired uncertainty tables')


if __name__=='__main__':main()
