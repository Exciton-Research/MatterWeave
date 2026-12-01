#!/usr/bin/env python3
"""Derive the copper temperature-volume figures from verified complete evidence."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from benchmarks.copper_confirmation_analysis import interval, ANALYSIS_HELPERS
from benchmarks.research_followup import digest, write_json
from benchmarks.copper_structure import summarize as structural_summary
PAPER=ROOT/'paper'
COLORS={108:'#2775a5',256:'#cc7434',864:'#347957'}
KEYS=('C11','C12','C44','B')


def save(fig,stem):
    fig.tight_layout()
    fig.savefig(PAPER/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(PAPER/(stem+'.png'),dpi=180)
    plt.close(fig)


def error(axis,x,rows,**style):
    y=np.array([r['mean'] for r in rows]); lo=np.array([r['lower'] for r in rows]); hi=np.array([r['upper'] for r in rows])
    axis.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],capsize=3,**style)


def response(report):
    fig,axes=plt.subplots(3,2,figsize=(6.6,7.6))
    for n,color in COLORS.items():
        groups=[r for r in report['groups'] if r['particles']==n and r['reference']=='own_npt_volume']
        npt=[r for r in report['npt_groups'] if r['particles']==n]
        for engine,marker,line in (('native','o','-'),('lammps','s','--')):
            style=dict(color=color,marker=marker,linestyle=line,markersize=4,linewidth=1,label=f'{n} '+('MW' if engine=='native' else 'LMP'),markerfacecolor=color if engine=='native' else 'white')
            error(axes[0,0],[r['target_K'] for r in npt],[r['engines'][engine]['lattice'] for r in npt],**style)
            for axis,key in zip(axes.flat[2:],KEYS):
                error(axis,[r['target_K'] for r in groups],[r['engines'][engine][key] for r in groups],**style)
    for axis,key,value in zip(axes.flat[2:],KEYS,(168.4,121.4,75.4,(168.4+2*121.4)/3)):
        axis.scatter([300],[value],marker='D',s=22,color='#333333',label='Ultrasonic context')
        axis.set(xlabel='Temperature (K)',ylabel=key+' (GPa)')
    rows=report['expansion']
    scaled=[{k:r[k]*1e6 for k in ('mean','lower','upper')} for r in rows]
    for i,(r,s) in enumerate(zip(rows,scaled)):
        error(axes[0,1],[i],[s],color=COLORS[r['particles']],fmt='o' if r['engine']=='native' else 's')
    nist=np.log(1.005480/1.000117)/300*1e6
    axes[0,1].axhline(nist,color='#333333',linestyle=':',label='NIST SRM 736')
    axes[0,1].set_xticks(range(len(rows)),[f"{r['particles']}\n"+('MW' if r['engine']=='native' else 'LMP') for r in rows],fontsize=7)
    axes[0,1].set_ylabel('Log expansion (1e-6 / K)'); axes[0,1].legend(fontsize=7)
    axes[0,0].set(xlabel='Temperature (K)',ylabel='Lattice parameter (angstrom)'); axes[0,0].legend(fontsize=7,ncol=2)
    for axis,title in zip(axes.flat,('A. Zero-pressure lattice','B. Matched-temperature expansion','C. Longitudinal response','D. Transverse response','E. Simple shear','F. Compression')):
        axis.set_title(title,fontsize=10); axis.grid(alpha=.2)
    save(fig,'copper-confirmation-response')


def partition(report):
    fig,axes=plt.subplots(2,2,figsize=(6.6,5.7))
    for axis,key in zip(axes.flat,KEYS):
        for engine,offset,marker in (('native',-.07,'o'),('lammps',.07,'s')):
            values=next(r for r in report['volume_temperature'] if r['engine']==engine)['components'][key]
            error(axis,np.arange(3)+offset,[values[k] for k in ('temperature_GPa','volume_GPa','total_GPa')],fmt=marker,color='#2775a5' if engine=='native' else '#cc7434',label='MatterWeave' if engine=='native' else 'LAMMPS')
        axis.axhline(0,color='gray',linewidth=.8);axis.set_xticks(range(3),['At fixed V300','Dilation at 600 K','Total'],fontsize=8)
        axis.set(title=key,ylabel='Stiffness change (GPa)');axis.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);save(fig,'copper-confirmation-partition')


def diagnostics(report,details):
    fig,axes=plt.subplots(2,2,figsize=(6.6,5.8))
    for target,color in ((300,'#2775a5'),(600,'#cc7434')):
        selected=[r for r in details.values() if r['ensemble']=='npt' and r['case']['particles']==864 and r['case']['target']==target]
        blocks=np.array([[b['means']['lattice'] for b in r['metrics']['native']['blocks']] for r in selected])
        times=[b['start_ps']+2 for b in selected[0]['metrics']['native']['blocks']]
        axes[0,0].plot(times,blocks.mean(axis=0),'o-',color=color,label=f'{target} K')
        axes[0,0].fill_between(times,blocks.min(axis=0),blocks.max(axis=0),color=color,alpha=.12)
    axes[0,0].set(xlabel='4-ps block midpoint (ps)',ylabel='N=864 lattice (angstrom)');axes[0,0].legend(fontsize=8)
    own=[g for g in report['groups'] if g['reference']=='own_npt_volume']
    for i,g in enumerate(own):
        selected=[r for r in report['replica_stiffness'] if r['particles']==g['particles'] and r['target_K']==g['target_K'] and r['reference']=='own_npt_volume' and r['amplitude']==.005]
        for key,offset,color in (('C44',-.07,'#2775a5'),('B',.07,'#cc7434')):
            error(axes[0,1],[i+offset],[interval(r['engines']['native']['halves'][1][key]-r['engines']['native']['halves'][0][key] for r in selected)],fmt='o',color=color,label=key if i==0 else None)
    axes[0,1].set_xticks(range(6),[f"{g['particles']}/{g['target_K']}" for g in own],rotation=30,fontsize=7)
    axes[0,1].axhline(0,color='gray',linestyle='--');axes[0,1].set_ylabel('Late - early stiffness (GPa)');axes[0,1].legend(fontsize=8)
    for i,g in enumerate(own):
        selected=[r for r in details.values() if r['ensemble']=='npt' and r['case']['particles']==g['particles'] and r['case']['target']==g['target_K']]
        for engine,offset,marker in (('native',-.08,'o'),('lammps',.08,'s')):
            ratios=[r['metrics'][engine]['kinetic_variance_ratio'] for r in selected]
            axes[1,0].scatter(np.full(8,i+offset),ratios,s=12,marker=marker,color=COLORS[g['particles']])
            values=[r['metrics'][engine]['maximum_com_kinetic_fraction'] for r in selected]
            axes[1,1].scatter(np.full(8,i+offset),np.maximum(values,1e-36),s=12,marker=marker,color=COLORS[g['particles']])
    axes[1,0].axhline(1,color='gray',linestyle='--');axes[1,0].set_ylabel('Internal-T variance / (2 Ttarget^2/g)')
    axes[1,1].set(yscale='log',ylabel='Maximum COM kinetic fraction')
    for axis in axes[1]:axis.set_xticks(range(6),[f"{g['particles']}/{g['target_K']}" for g in own],rotation=30,fontsize=7)
    for axis in axes.flat:axis.grid(alpha=.2)
    save(fig,'copper-confirmation-diagnostics')


def performance(controls):
    fig,axes=plt.subplots(1,3,figsize=(9,3.1))
    for n,color in COLORS.items():
        rows=[r for r in controls['timing']['cases'] if r['particles']==n]
        for engine,marker,offset in (('native','o',-.03),('lammps','s',.03)):
            values=[r['engines'][engine]['steps_per_second'] for r in rows]
            axes[0].scatter(np.full(3,n)*(1+offset),values,color=color,marker=marker,s=20)
    axes[0].set(xlabel='Atoms',ylabel='Steps / second',yscale='log',title='A. Serial 20,000-step trials')
    for n,color in ((108,COLORS[108]),(864,COLORS[864])):
        rows=[r for r in controls['timestep']['cases'] if r['particles']==n]
        for engine,marker in (('native','o'),('lammps','s')):
            axes[1].plot([r['dt_ps']*1000 for r in rows],[r['engines'][engine]['maximum_recorded_energy_drift_eV_per_atom'] for r in rows],marker+'-',color=color,label=f'{n} '+engine)
    axes[1].set(xlabel='Timestep (fs)',ylabel='Max recorded |E-E0| / atom (eV)',yscale='log',title='B. Same-phase 10-ps NVE');axes[1].legend(fontsize=6)
    for i,mode in enumerate(('base','simple_xy_shear')):
        rows=[r for r in controls['backend']['cases'] if r['geometry']==mode]
        axes[2].scatter(np.full(len(rows),i),[r['throughput_ratio'] for r in rows],color='#2775a5')
    axes[2].set_xticks([0,1],['Orthogonal','Shear 0.005']);axes[2].set(ylabel='NumPy / scalar throughput',title='C. Same-phase 200-step probes')
    for axis in axes:axis.grid(alpha=.2)
    save(fig,'copper-confirmation-performance')


def structure(data, report):
    from matterweave_gui.trajectory import Trajectory
    cases=[]; all_rows=[]; table=[]
    fig,axes=plt.subplots(1,2,figsize=(6.6,3.3))
    colors=('#2775a5','#cc7434','#347957','#a45575')
    for name,color in zip(report['settings']['recordings']['cases'],colors,strict=True):
        folder=data/'raw'/name; metadata=json.loads((folder/'run.json').read_text());case=metadata['case']
        path=folder/'trajectory.dump.gz'; trajectory=Trajectory(path);ensemble=metadata['ensemble'].lower();params=report['settings'][ensemble]
        result=structural_summary(trajectory.iter_frames(),case['side'],report['settings']['dt_ps'],params['discard_ps'],params['duration_ps'])
        if ensemble=='npt':label=f"{case['target']} K NPT"
        else:
            volume=case['reference_temperature'] if case['reference']=='cold_npt_volume' else case['target']
            label=f"{case['target']} K V{volume} shear"
        rows=result.pop('series');all_rows.extend(dict(case=name,**row) for row in rows)
        cases.append(dict(name=name,label=label,trajectory_sha256=digest(path),**result))
        for axis,key in zip(axes,('mean_bragg_intensity','fraction_coordination_12')):
            axis.plot([r['time_ps'] for r in rows],[r[key] for r in rows],color=color,linewidth=.85,label=label)
        q=result['primary']['mean_bragg_intensity'];coord=result['primary']['fraction_coordination_12']
        table.append([label,f"{result['primary']['mean_coordination']['mean']:.4f}",f"{coord['mean']:.4f} [{coord['minimum']:.4f}, {coord['maximum']:.4f}]",f"{q['mean']:.4f} [{q['minimum']:.4f}, {q['maximum']:.4f}]"])
    axes[0].set(ylabel='Mean normalized Bragg intensity',xlabel='Time (ps)',title='A. Reciprocal-cell order')
    axes[1].set(ylabel='Fraction with 12 neighbors',xlabel='Time (ps)',title='B. First-shell coordination')
    axes[0].legend(fontsize=6.5,loc='upper right')
    for axis in axes:
        axis.axvspan(0,report['settings']['npt']['discard_ps'],color='#eeeeee',alpha=.5,zorder=0)
        axis.grid(alpha=.2)
    save(fig,'copper-confirmation-structure')
    tabular('structure','lrrr',r'Native recording & Mean coordination & Fraction with 12 [range] & Bragg intensity [range]',table)
    with (PAPER/'generated/copper-confirmation-structure.csv').open('w',newline='',encoding='ascii') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(all_rows)
    write_json(PAPER/'generated/copper-confirmation-structure.json',dict(analysis='Secondary descriptive coordinate post-processing; not additional independent replicas or a defect classifier.',cases=cases,
        observer_sha256=digest(ROOT/'benchmarks/copper_structure.py')))
    return cases


def tabular(name,columns,header,rows):
    text=['\\begin{tabular}{'+columns+'}',r'\toprule',header+r'\\',r'\midrule']+[' & '.join(row)+r'\\' for row in rows]+[r'\bottomrule',r'\end{tabular}']
    (PAPER/'generated'/('copper-confirmation-'+name+'.tex')).write_text('\n'.join(text)+'\n',encoding='ascii')


def formatted(r,digits=2):return f"{r['mean']:.{digits}f} [{r['lower']:.{digits}f}, {r['upper']:.{digits}f}]"


def tables(report,controls,details,structure_cases):
    rows=[]
    for g in report['groups']:
        for engine in ('native','lammps'):
            rows.append([str(g['particles']),str(g['target_K']), 'cold' if g['reference']=='cold_npt_volume' else 'own','MW' if engine=='native' else 'LMP']+[formatted(g['engines'][engine][k]) for k in KEYS])
    tabular('stiffness','rrllrrrr',r'$N$ & $T$ & Volume & Engine & $C_{11}$ & $C_{12}$ & $C_{44}$ & $B$',rows)
    rows=[]
    for r in report['expansion']:
        scaled={k:r[k]*1e6 for k in ('mean','lower','upper')}
        rows.append([str(r['particles']),'MW' if r['engine']=='native' else 'LMP',f"{r['low_lattice_A']:.6f}",f"{r['high_lattice_A']:.6f}",formatted(scaled,3)])
    tabular('expansion','rlrrr',r'$N$ & Engine & $a_{300}$ (angstrom) & $a_{600}$ (angstrom) & $10^6\alpha$ (K$^{-1}$)',rows)
    rows=[]
    for group in report['groups']:
        rows.append([str(group['particles']),str(group['target_K']),'cold' if group['reference']=='cold_npt_volume' else 'own']+[formatted(group['paired_engine_difference_GPa'][key],3) for key in KEYS])
    tabular('engine-differences','rrlrrrr',r'$N$ & $T$ & Volume & $C_{11}$ & $C_{12}$ & $C_{44}$ & $B$',rows)
    rows=[]
    for partition in report['volume_temperature']:
        for key in KEYS:
            r=partition['components'][key];fraction=r['volume_fraction']
            rows.append(['MW' if partition['engine']=='native' else 'LMP',key]+[formatted(r[k]) for k in ('temperature_GPa','volume_GPa','total_GPa')]+[formatted(fraction) if fraction else 'withheld'])
    tabular('partition','llrrrr',r'Engine & Response & $B-A$ (GPa) & $C-B$ (GPa) & $C-A$ (GPa) & $(C-B)/(C-A)$',rows)
    rows=[]
    for n in COLORS:
        for engine in ('native','lammps'):
            selected=[r['engines'][engine] for r in controls['timing']['cases'] if r['particles']==n]
            speeds=[r['steps_per_second'] for r in selected];memory=[r['process_peak_rss_KiB']/1024 for r in selected]
            rows.append([str(n),'MW' if engine=='native' else 'LMP',f'{np.median(speeds):.1f}',f'{min(speeds):.1f}--{max(speeds):.1f}',f'{min(memory):.1f}--{max(memory):.1f}'])
    tabular('timing','rlrrr',r'$N$ & Engine & Median steps/s & Range & Peak RSS (MiB)',rows)
    rows=[]
    for r in controls['timestep']['cases']:
        for engine in ('native','lammps'):
            e=r['engines'][engine]
            rows.append([str(r['particles']),f"{r['dt_ps']*1000:g}",'MW' if engine=='native' else 'LMP',f"{e['maximum_recorded_energy_drift_eV_per_atom']:.3e}",f"{e['recorded_energy_slope_eV_per_atom_ps']:.3e}"])
    tabular('timestep','rrlrr',r'$N$ & dt (fs) & Engine & Max $|\Delta E|/N$ (eV) & Slope (eV/atom/ps)',rows)
    rows=[]
    for g in report['groups']:
        selected=[r for r in report['replica_stiffness'] if r['particles']==g['particles'] and r['target_K']==g['target_K'] and r['reference']==g['reference'] and r['amplitude']==.005]
        rows.append([str(g['particles']),str(g['target_K']),'cold' if g['reference']=='cold_npt_volume' else 'own']+[formatted(interval(r['engines']['native']['halves'][1][key]-r['engines']['native']['halves'][0][key] for r in selected)) for key in KEYS])
    tabular('halves','rrlrrrr',r'$N$ & $T$ & Volume & $C_{11}$ & $C_{12}$ & $C_{44}$ & $B$',rows)
    rows=[]
    for target in (300,600):
        selected=[r for r in report['replica_stiffness'] if r['particles']==108 and r['target_K']==target and r['replica']==0]
        a,b=[next(r for r in selected if r['amplitude']==h)['engines']['native']['full'] for h in (.005,.01)]
        rows.append([str(target)]+[f'{b[key]-a[key]:.3f}' for key in KEYS])
    tabular('amplitude','rrrrr',r'$T$ (K) & $C_{11}$ & $C_{12}$ & $C_{44}$ & $B$',rows)
    rows=[]
    for n in COLORS:
        for target in (300,600):
            selected=[r for r in details.values() if r['ensemble']=='npt' and r['case']['particles']==n and r['case']['target']==target]
            for engine in ('native','lammps'):
                metrics=[r['metrics'][engine] for r in selected]
                ratios=[r['kinetic_variance_ratio'] for r in metrics]
                rows.append([str(n),str(target),'MW' if engine=='native' else 'LMP',f"{np.mean([r['means']['internal_temperature'] for r in metrics]):.3f}",f'{min(ratios):.3f}--{max(ratios):.3f}',f"{max(r['maximum_com_kinetic_fraction'] for r in metrics):.2e}"])
    tabular('thermal','rrlrrr',r'$N$ & $T$ & Engine & Mean internal $T$ & Variance-ratio range & Max COM fraction',rows)
    rows=[]
    for group in report['groups']:
        selected=[r for r in details.values() if r['ensemble']=='nvt' and r['case']['particles']==group['particles'] and r['case']['target']==group['target_K'] and r['case']['reference']==group['reference'] and r['case']['amplitude']==.005]
        if len(selected)!=48:raise ValueError('thermal ranges require every primary strain branch from eight parents')
        for engine in ('native','lammps'):
            metrics=[r['metrics'][engine] for r in selected]
            temperatures=[r['means']['internal_temperature'] for r in metrics];ratios=[r['kinetic_variance_ratio'] for r in metrics]
            rows.append([str(group['particles']),str(group['target_K']),'cold' if group['reference']=='cold_npt_volume' else 'own','MW' if engine=='native' else 'LMP',f'{min(temperatures):.2f}--{max(temperatures):.2f}',f'{min(ratios):.3f}--{max(ratios):.3f}',f"{max(r['maximum_com_kinetic_fraction'] for r in metrics):.2e}"])
    tabular('nvt-thermal','rrllrrr',r'$N$ & $T$ & Volume & Engine & Mean internal $T$ range & Variance-ratio range & Max COM fraction',rows)
    macros={}
    for engine,label in (('native','Native'),('lammps','Source')):
        speeds=[row['engines'][engine]['steps_per_second'] for row in controls['timing']['cases'] if row['particles']==864]
        macros['ConfirmLarge'+label+'Steps']=float(np.median(speeds))
    for geometry,label in (('base','Orthogonal'),('simple_xy_shear','Sheared')):
        ratios=[row['throughput_ratio'] for row in controls['backend']['cases'] if row['geometry']==geometry]
        macros['Confirm'+label+'BackendRatioMin']=min(ratios)
        macros['Confirm'+label+'BackendRatioMax']=max(ratios)
    for r in report['expansion']:
        if r['engine']=='native':
            label={108:'Small',256:'Middle',864:'Large'}[r['particles']]
            for key in ('mean','lower','upper'):macros['Confirm'+label+'Alpha'+key.capitalize()]=r[key]*1e6
    alpha=next(r['mean'] for r in report['expansion'] if r['particles']==864 and r['engine']=='native')
    macros['ConfirmLargeAlphaRelativeDifference']=100*(alpha/(np.log(1.005480/1.000117)/300)-1)
    for g in report['groups']:
        if g['particles']==864:
            label='Fixed' if g['reference']=='cold_npt_volume' else ('Cold' if g['target_K']==300 else 'Warm')
            for key in KEYS:
                command={'C11':'Long','C12':'Trans','C44':'Shear','B':'Bulk'}[key]
                for bound in ('mean','lower','upper'):macros['Confirm'+label+command+bound.capitalize()]=g['engines']['native'][key][bound]
    cold_group=next(g for g in report['groups'] if g['particles']==864 and g['target_K']==300)
    macros['ConfirmColdShearRelativeDifference']=100*(cold_group['engines']['native']['C44']['mean']/75.4-1)
    thermal_group=next(g for g in report['npt_groups'] if g['particles']==108 and g['target_K']==300)
    for engine,label in (('native','Native'),('lammps','Source')):
        for bound in ('mean','lower','upper'):macros['ConfirmSmallCold'+label+'Internal'+bound.capitalize()]=thermal_group['engines'][engine]['internal_temperature'][bound]
    for target,label in ((300,'Cold'),(600,'Warm')):
        group=next(g for g in report['groups'] if g['particles']==108 and g['target_K']==target)
        macros['ConfirmSmall'+label+'ShearMean']=group['engines']['native']['C44']['mean']
        selected=[r for r in report['replica_stiffness'] if r['particles']==108 and r['target_K']==target and r['amplitude']==.005]
        half=interval(r['engines']['native']['halves'][1]['C44']-r['engines']['native']['halves'][0]['C44'] for r in selected)
        for bound in ('mean','lower','upper'):macros['ConfirmSmall'+label+'ShearHalf'+bound.capitalize()]=half[bound]
    for n,target,key,label in ((108,300,'C11','SmallColdLong'),(256,300,'C44','MiddleColdShear')):
        group=next(g for g in report['groups'] if g['particles']==n and g['target_K']==target)
        for bound in ('mean','lower','upper'):macros['Confirm'+label+'EngineDifference'+bound.capitalize()]=group['paired_engine_difference_GPa'][key][bound]
    r=next(r for r in report['volume_temperature'] if r['engine']=='native')['components']['C44']
    for component in ('temperature_GPa','volume_GPa','total_GPa'):
        label={'temperature_GPa':'Temperature','volume_GPa':'Volume','total_GPa':'Total'}[component]
        for key in ('mean','lower','upper'):macros['ConfirmShear'+label+key.capitalize()]=r[component][key]
    for key,label in (('C11','Long'),('C12','Trans'),('B','Bulk')):
        component=next(row for row in report['volume_temperature'] if row['engine']=='native')['components'][key]
        fraction=component['volume_fraction']
        if fraction:
            for bound in ('mean','lower','upper'):macros['Confirm'+label+'VolumeFraction'+bound.capitalize()]=fraction[bound]
        for part,stem in (('temperature_GPa','Temperature'),('volume_GPa','Volume'),('total_GPa','Total')):
            for bound in ('mean','lower','upper'):macros['Confirm'+label+stem+bound.capitalize()]=component[part][bound]
    ratio=r['volume_fraction']
    if ratio:
        for bound in ('lower','upper'):macros['ConfirmShearVolumeFraction'+bound.capitalize()]=ratio[bound]
    # A withheld fraction must remain textually withheld, never represented by zero.
    macros['ConfirmColdCrystalIntensity']=structure_cases[0]['primary']['mean_bragg_intensity']['mean']
    macros['ConfirmWarmCrystalIntensity']=structure_cases[1]['primary']['mean_bragg_intensity']['mean']
    macros['ConfirmWarmTwelveFraction']=structure_cases[1]['primary']['fraction_coordination_12']['mean']
    commands=[f'\\newcommand{{\\{k}}}{{{v:.3f}}}' for k,v in macros.items() if k!='ConfirmShearVolumeFraction']
    commands.append('\\newcommand{\\ConfirmShearVolumeFraction}{'+(f"{ratio['mean']:.3f}" if ratio else 'withheld')+'}')
    (PAPER/'generated/copper-confirmation-numbers.tex').write_text('\n'.join(commands)+'\n',encoding='ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=ROOT/'benchmarks/results/copper-confirmation');args=parser.parse_args();data=args.data.resolve()
    evidence=json.loads((data/'evidence.json').read_text()); verification=json.loads((data/'verification.json').read_text())
    if not verification['passed'] or not verification['exact_reanalysis']:raise ValueError('verify complete observations before figures')
    for name,expected in evidence['artifacts'].items():
        if digest(data/name)!=expected:raise ValueError('changed evidence: '+name)
    report=json.loads((data/'analysis.json').read_text());details={name:json.loads(gzip.decompress((data/entry['path']).read_bytes())) for name,entry in report['cases'].items()}
    if report['analysis_sha256']!=digest(ROOT/'benchmarks/copper_confirmation_analysis.py') or report['analysis_helper_sha256']!={name:digest(ROOT/name) for name in ANALYSIS_HELPERS}:
        raise ValueError('figure analysis definitions differ from the archived inference')
    controls={kind:json.loads((data/'controls'/kind/'results.json').read_text()) for kind in ('timestep','timing','backend')}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    response(report);partition(report);diagnostics(report,details);performance(controls);structure_cases=structure(data,report);tables(report,controls,details,structure_cases)
    files=[PAPER/('copper-confirmation-'+stem+suffix) for stem in ('response','partition','diagnostics','performance','structure') for suffix in ('.pdf','.png')]
    files+=list((PAPER/'generated').glob('copper-confirmation-*.tex'))
    files += [PAPER/'generated/copper-confirmation-structure.csv',PAPER/'generated/copper-confirmation-structure.json']
    write_json(PAPER/'copper-confirmation-evidence.json',dict(source_evidence_sha256=digest(data/'evidence.json'),generator_sha256=digest(__file__),
        input_sha256={name:digest(data/name) for name in ('analysis.json','verification.json','controls/timestep/results.json','controls/timing/results.json','controls/backend/results.json')},
        helper_sha256={name:digest(ROOT/name) for name in ('benchmarks/copper_confirmation_analysis.py','benchmarks/copper_structure.py',*ANALYSIS_HELPERS)},
        trajectory_reader_sha256=digest(ROOT.parent/'matterweave-gui/matterweave_gui/trajectory.py'),
        experimental_context=dict(nist_certificate='SRM 736, revised 7 October 1990, pages 1-2',relative_lengths_293_K={'300':117e-6,'600':5480e-6},overton_300_K_GPa=dict(C11=168.4,C12=121.4,C44=75.4)),
        output_sha256={str(path.relative_to(PAPER)):digest(path) for path in sorted(files)},versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__)))


if __name__=='__main__':main()
