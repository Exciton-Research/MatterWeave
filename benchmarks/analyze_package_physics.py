"""Summarize every fixed physics case and generate measured-data figures."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
T3=3.182446305284263


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def interval(values):
    values=np.asarray(values,dtype=float)
    if len(values)!=4:raise ValueError('All four predeclared seeded runs required')
    center=float(values.mean());half=float(T3*values.std(ddof=1)/2)
    return dict(mean=center,low=center-half,high=center+half,replicates=values.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--figures',type=Path,required=True)
    args=parser.parse_args();data=args.data.resolve();out=args.out.resolve();figures=args.figures.resolve()
    record=json.loads((data/'results.json').read_text())
    if record['failed'] or record['completed']!=68 or not record['sources_unchanged']:
        raise ValueError('All 68 unchanged finite-valued runs required')
    if {r['case']['name'] for r in record['cases']}!={c['name'] for c in record['planned_cases']}:
        raise ValueError('Case inventory differs')
    out.mkdir(parents=True,exist_ok=False);figures.mkdir(parents=True,exist_ok=False)
    all_rows=[];traces={}
    for result in record['cases']:
        folder=data/result['case']['name'];source=folder/'observations.csv'
        if digest(source)!=result['observations_sha256'] or digest(folder/'final.npz')!=result['checkpoint_sha256']:
            raise ValueError('Raw observation/checkpoint changed')
        with source.open() as stream:rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)]
        traces[result['case']['name']]=rows
        all_rows.extend(dict(name=result['case']['name'],family=result['case']['family'],**row) for row in rows)
    groups=[]
    for family in ('fluid','polymer','dipolar'):
        family_cases=[r for r in record['cases'] if r['case']['family']==family]
        for state in sorted({r['case']['state'] for r in family_cases}):
            selected=sorted([r for r in family_cases if r['case']['state']==state],key=lambda r:r['case']['replica'])
            if [r['case']['replica'] for r in selected]!=list(range(4)):raise ValueError('Replica grid differs')
            keys=selected[0]['summary'].keys()
            summary={key:interval([r['summary'][key] for r in selected]) for key in keys}
            groups.append(dict(family=family,state=state,temperature=selected[0]['case'].get('temperature'),
                density=selected[0]['case'].get('density'),field=selected[0]['case'].get('field'),summary=summary,
                names=[r['case']['name'] for r in selected]))
    with (out/'traces.csv').open('w',newline='') as stream:
        fields=['family','name','time']+sorted({k for row in all_rows for k in row}-{'family','name','time'})
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(all_rows)
    with (out/'cases.csv').open('w',newline='') as stream:
        fields=['name','family']+sorted({k for r in record['cases'] for k in r['summary']})
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for r in record['cases']:writer.writerow(dict(name=r['case']['name'],family=r['case']['family'],**r['summary']))
    collisions=[r for r in record['cases'] if r['case']['family']=='granular']
    fluid=[r for r in record['cases'] if r['case']['family']=='fluid']
    nve=[dict(name=r['case']['name'],**v) for r in fluid for v in r['extra']['nve']]
    ratios=[r['extra']['nve'][0]['maximum_energy_change_per_particle']/r['extra']['nve'][1]['maximum_energy_change_per_particle'] for r in fluid]
    report=dict(protocol=record['protocol'],protocol_sha256=record['protocol_sha256'],
        driver_sha256=record['driver_sha256'],analysis_sha256=digest(__file__),
        runtime_sha256=record['runtime_sha256'],engine_commit_at_execution=record['engine_commit'],
        python_at_execution=record['python'],numpy_at_execution=record['numpy'],platform=record['platform'],
        completed_cases=record['completed'],groups=groups,cases=record['cases'],nve_branches=nve,
        nve_error_reduction_range=[min(ratios),max(ratios)],
        maximum_head_on_restitution_error=max(abs(r['summary'].get('restitution_error',0)) for r in collisions),
        maximum_collision_angular_momentum_change=max(r['summary']['maximum_total_angular_momentum_change'] for r in collisions),
        uncertainty=record['protocol']['intervals'],scope=record['protocol']['scope'],
        original_result_sha256=digest(data/'results.json'))
    plots(report,traces,figures)
    report['published_artifacts']={p.name:digest(p) for p in out.iterdir() if p.is_file()}
    report['figures']={p.name:digest(p) for p in figures.iterdir() if p.is_file()}
    write(out/'results.json',report)
    print(json.dumps(dict(completed=68,groups=len(groups),nve_branches=len(nve),
        nve_error_reduction_range=report['nve_error_reduction_range'])))


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def plots(report,traces,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'legend.fontsize':8})
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.8),layout='constrained')
    for rho,color in ((.4,'C0'),(.8,'C1')):
        rows=[g for g in report['groups'] if g['family']=='fluid' and g['density']==rho]
        values=[g['summary']['pressure'] for g in rows]
        axes[0,0].errorbar([g['temperature'] for g in rows],[v['mean'] for v in values],
            yerr=[[v['mean']-v['low'] for v in values],[v['high']-v['mean'] for v in values]],
            marker='o',capsize=3,color=color,label=f'density {rho}')
    axes[0,0].set(title='A. Interacting-fluid response',xlabel='Target reduced temperature',ylabel='Reduced pressure')
    axes[0,0].legend()
    for g in [g for g in report['groups'] if g['family']=='polymer']:
        series=np.array([[r['end_to_end_memory'] for r in traces[name]] for name in g['names']])
        time=[r['time'] for r in traces[g['names'][0]]]
        center=series.mean(axis=0);half=T3*series.std(axis=0,ddof=1)/2
        line,=axes[0,1].plot(time,center,label=f"T={g['temperature']}")
        axes[0,1].fill_between(time,center-half,center+half,color=line.get_color(),alpha=.12)
    axes[0,1].axhline(0,color='gray',lw=.8)
    axes[0,1].set(title='B. Eight-bead conformational memory',xlabel='Time after warm-up',ylabel='End-to-end memory')
    axes[0,1].legend()
    granular=[r for r in report['cases'] if r['case']['family']=='granular' and r['case']['tangential_ratio']==0 and r['case']['friction']==0]
    for speed,marker in ((.4,'o'),(1.,'s')):
        for dt,style in ((.0005,'--'),(.00025,'-')):
            rows=[r for r in granular if r['case']['speed']==speed and r['case']['dt']==dt]
            rows.sort(key=lambda r:r['case']['damping'])
            axes[1,0].plot([r['case']['damping'] for r in rows],
                [r['summary']['normal_separation_speed_ratio'] for r in rows],marker=marker,linestyle='none',
                markerfacecolor='none' if dt==.0005 else None,
                label=f'v={speed}, dt={dt:g}',markersize=5)
    gamma=np.linspace(0,4,80);exact=np.exp(-gamma*np.pi/(2*np.sqrt(200-gamma**2/4)))
    axes[1,0].plot(gamma,exact,':',color='black',label='Damped-contact solution')
    axes[1,0].set(title='C. Granular restitution',xlabel='Normal damping',ylabel='Restitution coefficient')
    axes[1,0].legend(fontsize=6.5)
    dipolar=[g for g in report['groups'] if g['family']=='dipolar']
    values=[g['summary']['mean_alignment'] for g in dipolar];alpha=[2.5*g['field'] for g in dipolar]
    axes[1,1].errorbar(alpha,[v['mean'] for v in values],yerr=[[v['mean']-v['low'] for v in values],
        [v['high']-v['mean'] for v in values]],marker='o',linestyle='none',capsize=3,label='Eight-rotor runs')
    a=np.linspace(.001,2.5,100);axes[1,1].plot(a,1/np.tanh(a)-1/a,label='Canonical orientational response')
    axes[1,1].set(title='D. Nonlinear dipole alignment',xlabel='Field coupling mu E / kBT',ylabel='Mean cos(theta)')
    axes[1,1].legend()
    for ax in axes.flat:ax.grid(alpha=.15)
    save(fig,folder,'physics-overview',plt)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained')
    for g in [g for g in report['groups'] if g['family']=='fluid']:
        rows=[r for r in report['cases'] if r['case']['name'] in g['names']]
        rdf=np.array([r['extra']['rdf'] for r in rows]);radius=rows[0]['extra']['rdf_radius']
        center=rdf.mean(axis=0);half=T3*rdf.std(axis=0,ddof=1)/2
        line,=axes[0].plot(radius,center,label=f"rho={g['density']}, T={g['temperature']}")
        axes[0].fill_between(radius,center-half,center+half,color=line.get_color(),alpha=.1)
    axes[0].set(title='A. Interacting-fluid pair structure',xlabel='Pair distance',ylabel='g(r)')
    axes[0].legend(fontsize=7)
    for name in sorted({r['name'] for r in report['nve_branches']}):
        rows=[r for r in report['nve_branches'] if r['name']==name]
        axes[1].loglog([r['dt'] for r in rows],[r['maximum_energy_change_per_particle'] for r in rows],'-o',lw=.8,markersize=3,alpha=.65)
    axes[1].set(title='B. Conservative timestep control',xlabel='NVE timestep',ylabel='Max |E(t)-E(0)| / N')
    for ax in axes:ax.grid(alpha=.15)
    save(fig,folder,'structure-conservation',plt)


def save(fig,folder,name,plt):
    fig.savefig(folder/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(folder/(name+'.png'),dpi=200)
    plt.close(fig)


if __name__=='__main__':main()
