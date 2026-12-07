#!/usr/bin/env python3
"""Publish complete fixed follow-up cohorts, figures and evidence identities."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks.analyze_materials_followup import analyze_native,analyze_source
from benchmarks.materials_followup import PRECISION,SALT
from benchmarks.system_studies import ROOT,digest,write_json

SELECTED=('argon-s3-T89.85-r202612081-base','polymer-s8-T0.8-r202612081-base',
          'silicon-s3-T295.65-r202612081-base','salt-s4-T1300-r202612071-fine')


def copy_cohorts(native,source,parents,controls,out,si_potential):
    if len(list(native.glob('*/summary.json')))!=96 or len(list(source.glob('*/summary.json')))!=32:
        raise ValueError('Publish only the full fixed native and source cohorts')
    if list(native.glob('*.failed.json')) or list(source.glob('*.failed.json')):
        raise ValueError('Retained failed cases require a separate explicit failure report')
    if not (controls/'results.json').exists():raise ValueError('Complete endpoint guards before publication')
    for cohort in (native,source):
        for stem in ('queue','queue-backfill','queue-fluid'):
            if (cohort/(stem+'-scheduling.json')).exists() and not (cohort/(stem+'-completion.json')).exists():
                raise ValueError('Finish scheduled cases and full replays before publication')
        if (cohort/'queue-backfill-completion.json').exists() and not (cohort/'queue-replay-verification.json').exists():
            raise ValueError('Account for full duplicate replays before publication')
        if (cohort/'queue-fluid-completion.json').exists() and not (cohort/'queue-fluid-replay-verification.json').exists():
            raise ValueError('Account for full fluid replays before publication')
    if digest(si_potential)!=json.loads(PRECISION.read_text())['silicon']['potential_sha256']:
        raise ValueError('Pinned silicon potential changed')
    out.mkdir(parents=True,exist_ok=False)
    (out/'inputs').mkdir();shutil.copyfile(si_potential,out/'inputs/Si.sw')
    (out/'reference-build').mkdir()
    for name in ('materials-followup-reference-build.json','materials-followup-reference-wall.patch'):
        shutil.copyfile(ROOT/'benchmarks'/name,out/'reference-build'/name)
    for kind,data in (('native',native),('source',source)):
        destination=out/kind;destination.mkdir()
        shutil.copyfile(data/'environment.json',destination/'environment.json')
        for name in ('queue-scheduling.json','queue-completion.json',
                     'queue-backfill-scheduling.json','queue-backfill-completion.json','queue-replay-verification.json',
                     'queue-fluid-scheduling.json','queue-fluid-completion.json','queue-fluid-replay-verification.json'):
            if (data/name).exists():shutil.copyfile(data/name,destination/name)
        for summary in sorted(data.glob('*/summary.json')):
            folder=summary.parent;target=destination/folder.name;target.mkdir()
            files=['summary.json','scalars.csv','rdf.csv']
            if kind=='native':
                files+=['final-checkpoint.npz']
                if folder.name in SELECTED:
                    files+=['configurations.dump.gz' if 'configurations.dump.gz' in json.loads(summary.read_text())['artifacts'] else 'configurations.npz']
            else:files+=['structure.csv','in.run','system.data','screen.txt','hot.dump']
            if (folder/'preparation.csv').exists():files+=['preparation.csv']
            for name in files:shutil.copyfile(folder/name,target/name)
            if kind=='source':
                # Deterministic compression preserves the original uncompressed dump identity.
                with (folder/'configurations.dump').open('rb') as src,(target/'configurations.dump.gz').open('wb') as dst:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=dst,compresslevel=6,mtime=0) as zipped:
                        shutil.copyfileobj(src,zipped)
    initial=out/'initial-native-parents';initial.mkdir()
    env=json.loads((native/'environment.json').read_text())
    for name,sha in env['parent_checkpoints'].items():
        folder=initial/name;folder.mkdir()
        checkpoint=parents/name/'final-checkpoint.npz'
        if digest(checkpoint)!=sha:raise ValueError('Original restart parent changed')
        for filename in ('summary.json','final-checkpoint.npz'):
            shutil.copyfile(parents/name/filename,folder/filename)
    shutil.copytree(controls,out/'controls',ignore=shutil.ignore_patterns('dump'))
    for path,name in ((PRECISION,'precision-protocol.json'),(SALT,'salt-thermal-protocol.json'),
        (ROOT/'benchmarks/materials-campaign-references.json','reference.json'),
        (ROOT/'benchmarks/materials-followup-literature.json','literature.json')):
        shutil.copyfile(path,out/name)
    shutil.copyfile(ROOT/'benchmarks/materials-followup-data.md',out/'README.md')


def verify_inputs(data):
    env=json.loads((data/'native/environment.json').read_text())
    if digest(data/'inputs/Si.sw')!=json.loads(PRECISION.read_text())['silicon']['potential_sha256']:
        raise ValueError('Archived silicon parameters changed')
    for relative,sha in dict(env['programs'],**env['native_modules']).items():
        if digest(ROOT/relative)!=sha:raise ValueError('Native producer changed: '+relative)
    source_env=json.loads((data/'source/environment.json').read_text())
    reference=ROOT/'benchmarks/materials-followup-reference-build.json'
    if digest(reference)!=digest(data/'reference-build'/reference.name):raise ValueError('Reference build record changed')
    reference_note=json.loads(reference.read_text())
    if source_env['lammps_sha256']!=reference_note['binary_sha256']:raise ValueError('Reference executable identity differs')
    patch=data/'reference-build'/reference_note['preexisting_unrelated_wall_audit']['patch_file']
    if digest(patch)!=reference_note['preexisting_unrelated_wall_audit']['patch_sha256']:raise ValueError('Reference patch changed')
    if source_env['program_sha256']!=digest(ROOT/'benchmarks/materials_source_followup.py'):
        raise ValueError('Source producer changed')
    for relative,sha in source_env['programs'].items():
        if digest(ROOT/relative)!=sha:raise ValueError('Source helper changed: '+relative)
    for name,sha in env['parent_checkpoints'].items():
        folder=data/'initial-native-parents'/name
        if digest(folder/'final-checkpoint.npz')!=sha:raise ValueError('Original checkpoint changed')
        old=ROOT/'benchmarks/results/materials-campaign'/name/'summary.json'
        if digest(folder/'summary.json')!=digest(old):raise ValueError('Original observations changed')
    for summary in data.glob('source/*/summary.json'):
        note=json.loads(summary.read_text());sha=hashlib.sha256()
        with gzip.open(summary.parent/'configurations.dump.gz','rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):sha.update(block)
        if sha.hexdigest()!=note['artifacts']['configurations.dump']:
            raise ValueError('Compressed source history changed')
    control=json.loads((data/'controls/results.json').read_text())
    if control['lammps_sha256']!=reference_note['binary_sha256']:raise ValueError('Endpoint reference executable differs')
    for key,path in (('program_sha256',ROOT/'benchmarks/materials_followup_controls.py'),
                     ('controls_program_sha256',ROOT/'benchmarks/materials_controls.py')):
        if control[key]!=digest(path):raise ValueError('Endpoint-control producer changed')
    if len(control['parents'])!=7:raise ValueError('Missing selected endpoint guard')
    for record in control['parents']:
        path=data/'native'/record['case']/'final-checkpoint.npz'
        if digest(path)!=record['source_sha256']:raise ValueError('Control endpoint changed')
    for relative,sha in control['artifacts'].items():
        if digest(data/'controls'/relative)!=sha:raise ValueError('Control observations changed')
    for path,name in ((PRECISION,'precision-protocol.json'),(SALT,'salt-thermal-protocol.json'),
        (ROOT/'benchmarks/materials-campaign-references.json','reference.json'),
        (ROOT/'benchmarks/materials-followup-literature.json','literature.json')):
        if digest(path)!=digest(data/name):raise ValueError('Published protocol or reference changed')
    return env,source_env,control


def errorbar(axis,x,values,**kwargs):
    axis.errorbar(x,[v['mean'] for v in values],yerr=[
        [v['mean']-v['low'] for v in values],[v['high']-v['mean'] for v in values]],capsize=3,**kwargs)


def figures(data,reports,source,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=('#237a95','#d27730');refs=json.loads((data/'reference.json').read_text())
    def save(fig,name):
        for ext in ('png','pdf'):
            # Calendar metadata must not obscure identical regenerated figures.
            metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None
            fig.savefig(out/(name+'.'+ext),dpi=150,metadata=metadata)
        plt.close(fig)
    primary=[dict(family=f,**d) for f,r in reports.items() for d in r['decisions'] if d['primary']]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout='constrained')
    for ax,rows,margin,title in ((axes[0],primary[:2],.08,'Fluid reference pressure'),
                               (axes[1],primary[2:],None,'Polymer shape: window and size')):
        ax.axvline(0,color='gray',lw=1)
        if margin:ax.axvspan(-margin,margin,color='#80ad8f',alpha=.2)
        for i,r in enumerate(rows):
            v=r['contrast'];scale=1 if margin else r['margin']
            ax.errorbar(v['mean']/scale,i,xerr=[[max(0,(v['mean']-v['low'])/scale)],[(v['high']-v['mean'])/scale]],fmt='o',capsize=4,color=colors[i%2])
        if margin is None:ax.axvspan(-1,1,color='#80ad8f',alpha=.2)
        ax.set(yticks=range(len(rows)),yticklabels=[f'T={r["target"]:g}' if margin else r['comparison'] for r in rows],
               title=title,xlabel='Simulation minus NIST (reduced)' if margin else 'Contrast / fixed practical margin')
        ax.grid(axis='x',alpha=.15);ax.margins(y=.4)
    fig.suptitle('Four original inconclusive comparisons: fixed fresh follow-up\n16 seed groups; pointwise 95% intervals')
    save(fig,'precision')
    for family,keys,labels in (
        ('argon',('pressure_reduced','energy_reduced'),('Reduced pressure','Potential energy / epsilon')),
        ('polymer',('rg2','bond_length'),('Mean Rg^2 (sigma^2)','Mean bond length (sigma)')),
        ('silicon',('lattice_A','tetrahedral_order'),('Lattice constant (A)','Tetrahedral order')),
        ('salt',('density_g_cm3','unlike_coordination'),('Density (g/cm^3)','Opposite-charge neighbors within 3.8 A'))):
        report=reports[family];fig,axes=plt.subplots(2,2,figsize=(10.5,7.5),layout='constrained')
        sides=sorted(set(s['side'] for s in report['states']))
        for i,side in enumerate(sides):
            rows=[s for s in report['states'] if s['side']==side]
            x=[s['target'] if family!='polymer' else s['particles'] for s in rows]
            for ax,key,label in zip(axes[0],keys,labels):
                errorbar(ax,x,[s['observations'][key] for s in rows],fmt='o-' if i==0 else 's--',color=colors[i],label=f'N={rows[0]["particles"]}')
                ax.set(xlabel='Beads (T*=0.8)' if family=='polymer' else 'Target temperature (K)',ylabel=label)
        if family=='argon':
            for ax,key in zip(axes[0],keys):
                ax.plot([r['temperature_reduced']*119.8 for r in refs['lj_reference']['points']],
                    [r[key] for r in refs['lj_reference']['points']],'D',color='#555555',label='NIST, N=10000')
        if family=='silicon':axes[0,0].plot(295.65,refs['silicon_experiment']['lattice_A'],'D',color='#555555',label='CODATA')
        if family=='salt':
            t=np.linspace(1080,1300,100);rho=2.1389-.0005426*t
            axes[0,0].plot(t,rho,'--',color='#555555',label='Janz correlation')
            axes[0,0].fill_between(t,.99*rho,1.01*rho,color='gray',alpha=.12)
        p=json.loads((SALT if family=='salt' else PRECISION).read_text());q=p[family]
        seeds=p['seeds'] if family=='salt' else p['seeds'][:p['design'][family]['seed_count']]
        side=max(sides);variant='fine' if family=='salt' else 'base'
        tracekey=dict(argon='pressure_reduced',polymer='rg2',silicon='temperature',salt='density_g_cm3')[family]
        from benchmarks.analyze_materials_followup import T95
        for i,target in enumerate(q['temperatures']):
            folders=[data/'native'/f'{family}-s{side}-T{target:g}-r{seed}-{variant}' for seed in seeds]
            rows=[np.genfromtxt(f/'scalars.csv',delimiter=',',names=True) for f in folders]
            values=np.array([r[tracekey] for r in rows]);average=values.mean(axis=0);half=T95[len(seeds)]*values.std(axis=0,ddof=1)/np.sqrt(len(seeds))
            axes[1,0].plot(rows[0]['time'],average,color=colors[i],label=f'T={target:g}')
            axes[1,0].fill_between(rows[0]['time'],average-half,average+half,color=colors[i],alpha=.12)
            curves=[np.loadtxt(f/'rdf.csv',delimiter=',',skiprows=1) for f in folders]
            y=np.array([c[:,2 if family=='salt' else 1] for c in curves]);mean=y.mean(axis=0);h=T95[len(seeds)]*y.std(axis=0,ddof=1)/np.sqrt(len(seeds))
            axes[1,1].plot(curves[0][:,0],mean,color=colors[i],label=f'T={target:g}')
            axes[1,1].fill_between(curves[0][:,0],np.maximum(0,mean-h),mean+h,color=colors[i],alpha=.12)
        axes[1,0].axvspan(0,q['warm'],color='gray',alpha=.1)
        axes[1,0].set(xlabel='Time after refined restart (ps)' if family=='salt' else 'Time (tau)' if family=='polymer' else 'Time (ps)',ylabel=tracekey.replace('_',' '))
        axes[1,1].set(xlabel='Distance (sigma)' if family=='polymer' else 'Distance (A)',ylabel='g_NaCl(r)' if family=='salt' else 'g(r)')
        for ax in axes.flat:ax.legend(frameon=False);ax.grid(alpha=.15)
        fig.suptitle(f'{family.capitalize()}: fixed follow-up; '+('four' if family in ('silicon','salt') else '16')+' seed groups per state\nPointwise 95% intervals; gray trace region excluded from primary means')
        save(fig,family)
    fig,axes=plt.subplots(2,2,figsize=(10.5,7.7),layout='constrained')
    for i,side in enumerate((3,4)):
        ax=axes[0,i];rows=[s for s in reports['salt']['states'] if s['side']==side]
        errorbar(ax,[s['target'] for s in rows],[s['observations']['density_g_cm3'] for s in rows],fmt='o-',label='Native fine, continuation [4,12) ps')
        for j,grid in enumerate(('original','doubled')):
            rows=[s for s in source['states'] if s['side']==side and s['grid']==grid]
            errorbar(ax,[s['target'] for s in rows],[s['observations']['density_g_cm3'] for s in rows],fmt='s--' if j==0 else 'D:',label=f'Source {grid}, [10,40) ps')
        t=np.array([1080,1300]);rho=2.1389-.0005426*t
        ax.plot(t,rho,'--',color='gray',label='Janz correlation');ax.fill_between(t,.99*rho,1.01*rho,color='gray',alpha=.1)
        ax.set(title=f'{8*side**3} ions',xlabel='Target temperature (K)',ylabel='Density (g/cm^3)');ax.legend(frameon=False,fontsize=8)
    rows=source['mesh_response'];ax=axes[1,0]
    errorbar(ax,range(4),[r['contrast'] for r in rows],fmt='o',color=colors[0])
    ax.axhspan(-.02,.02,color='#80ad8f',alpha=.2);ax.axhline(0,color='gray',lw=1)
    ax.set(xticks=range(4),xticklabels=[f'{8*r["side"]**3}\n{r["target"]:g} K' for r in rows],ylabel='Fine minus original source density (g/cm^3)',title='Paired source grid branches; margin +/-0.02')
    ax=axes[1,1]
    for i,side in enumerate((3,4)):
        for grid,marker in (('original','o-'),('doubled','s--')):
            rows=[s for s in source['states'] if s['side']==side and s['grid']==grid]
            errorbar(ax,[r['target'] for r in rows],[r['structure']['crystal_order'] for r in rows],fmt=marker,color=colors[i],label=f'N={8*side**3}, {grid}')
    ax.set(xlabel='Target temperature (K)',ylabel='Number-density Bragg order',title='Source structure: 30 primary frames / trajectory');ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat:ax.grid(alpha=.15)
    fig.suptitle('Molten NaCl: spatial resolution, finite sampling and physical density\nNative and source use different seed groups and preparations')
    save(fig,'salt-source')


def complete(data,out):
    out.mkdir(parents=True,exist_ok=True)
    env,source_env,controls=verify_inputs(data)
    reports=analyze_native(data/'native',out)
    native=[json.loads(p.read_text()) for p in (data/'native').glob('salt-s*/summary.json')]
    source=analyze_source(data/'source',out,native)
    decisions=[dict(family=f,**d) for f,r in reports.items() for d in r['decisions']]
    decisions += [dict(family='salt-source',**d) for d in source['decisions']]
    write_json(out/'decisions.json',dict(all=decisions,primary=[d for d in decisions if d['primary']],
        scope='Pointwise fixed-margin checks; no familywise coverage. Earlier cohorts remain separate.'))
    figures(data,reports,source,out)
    import matplotlib
    from matplotlib import font_manager
    figure_environment=dict(numpy=np.__version__,matplotlib=matplotlib.__version__,
        font_family='DejaVu Sans',font_sha256=digest(font_manager.findfont('DejaVu Sans')))
    files=[p for p in sorted(data.rglob('*')) if p.is_file() and p.name!='verification.json']
    write_json(out/'verification.json',dict(passed=True,native_trajectories=96,fresh_native_trajectories=80,
        source_trajectories=32,source_seed_groups_per_state=4,salt_continuations=16,new_independent_native_salt_parents=0,
        original_salt_parent_checkpoints=16,final_native_checkpoints=96,selected_native_histories=4,
        source_coordinate_histories=32,native_modules=len(env['native_modules']),endpoint_guards_passed=controls['passed'],
        primary_comparisons=4,all_comparisons=len(decisions),figure_environment=figure_environment,
        artifacts={str(p.relative_to(data)):digest(p) for p in files},
        programs={str(p.relative_to(ROOT)):digest(p) for p in
            (Path(__file__).resolve(),ROOT/'benchmarks/analyze_materials_followup.py')},
        scope='Evidence identity and complete-cohort analysis. Passed is not a claim that all practical comparisons or physical reference tests pass.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path);parser.add_argument('--source',type=Path)
    parser.add_argument('--parents',type=Path);parser.add_argument('--controls',type=Path)
    parser.add_argument('--si-potential',type=Path,default=lammps_potentials()/'Si.sw')
    parser.add_argument('--data',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.data is not None:
        if args.data.resolve()==args.out.resolve():parser.error('Reanalysis requires a separate output directory')
        complete(args.data,args.out)
    else:
        if any(x is None for x in (args.native,args.source,args.parents,args.controls)):
            parser.error('Publication requires --native --source --parents --controls')
        copy_cohorts(args.native,args.source,args.parents,args.controls,args.out,args.si_potential)
        complete(args.out,args.out)


if __name__=='__main__':main()
