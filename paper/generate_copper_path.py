#!/usr/bin/env python3
"""Derive copper follow-up figures and numerical prose from verified observations."""
import argparse
import gzip
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));PAPER=ROOT/'paper'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from benchmarks.research_followup import digest,write_json
from benchmarks.copper_path_analysis import HELPERS
from benchmarks.copper_path import cases
from benchmarks.copper_confirmation_analysis import interval, expansion

LABELS={'baseline':'u3 / 864 atoms','large':'u3 / 1372 atoms','mishin':'Mishin / 864 atoms'}
ENGINES=(('native','MatterWeave','#2775a5','o',-.07),('lammps','LAMMPS','#cc7434','s',.07))
SYMBOLS={'C11':r'$C_{11}$','C12':r'$C_{12}$','C44':r'$C_{44}$','B':r'$B$'}


def save(fig,stem):
    fig.tight_layout()
    fig.savefig(PAPER/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(PAPER/(stem+'.png'),dpi=180);plt.close(fig)


def error(axis,x,rows,**style):
    y=np.array([r['mean'] for r in rows]);lo=np.array([r['lower'] for r in rows]);hi=np.array([r['upper'] for r in rows])
    axis.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],capsize=3,markersize=4,**style)



def scheme(report):
    """Draw the two measured routes; box positions are schematic, not volumes."""
    fig,axis=plt.subplots(figsize=(6.6,3.25))
    axis.set(xlim=(-.45,1.45),ylim=(-.38,1.36));axis.axis('off')
    corners=(('A',0,0,300,300),('B',0,1,600,300),('C',1,1,600,600),('D',1,0,300,600))
    for state,x,y,target,volume in corners:
        row=next(r for r in report['prestress'] if r['campaign']=='stress' and r['target']==target and r['reference_temperature']==volume)
        pressure=row['engines']['native']['pressure']['mean']
        label=f'{state}: {target} K, $V_{{{volume}}}$\nP = {pressure:+.3f} GPa'
        axis.text(x,y,label,ha='center',va='center',fontsize=9,
            bbox=dict(boxstyle='round,pad=.5',facecolor='#f6f7f8',edgecolor='#777777'))
    original='#744293';reverse='#238064'
    for start,end,color in (((0,.19),(0,.81),original),((.24,1),(.76,1),original),
                            ((.24,0),(.76,0),reverse),((1,.19),(1,.81),reverse)):
        axis.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color=color,lw=2))
    axis.text(-.12,.5,'Heat at V300',ha='right',va='center',rotation=90,color=original)
    axis.text(.5,1.16,'Dilate at 600 K',ha='center',color=original)
    axis.text(.5,-.24,'Dilate at 300 K',ha='center',color=reverse)
    axis.text(1.12,.5,'Heat at V600',ha='left',va='center',rotation=90,color=reverse)
    axis.text(.5,.55,r'Original: $A\rightarrow B\rightarrow C$',ha='center',color=original,fontsize=9)
    axis.text(.5,.37,r'Reverse: $A\rightarrow D\rightarrow C$',ha='center',color=reverse,fontsize=9)
    save(fig,'copper-path-scheme')


def convergence(report):
    fig,axes=plt.subplots(3,2,figsize=(6.8,8.0))
    targets=((108,300,'C11'),(108,300,'C12'),(108,300,'C44'),(108,600,'C44'),(256,300,'C44'))
    for axis,(n,t,key) in zip(axes.flat,targets):
        r=next(r for r in report['convergence'] if r['particles']==n and r['target']==t and key in r['engines']['native'])
        for engine,label,color,marker,offset in ENGINES:
            e=r['engines'][engine][key]
            error(axis,np.arange(3)+offset,[e['extension_shift'],e['differences']['fine1'],e['differences']['weak2']],fmt=marker,color=color,label=label)
        axis.axhline(0,color='gray',linewidth=.8)
        axis.set_xticks(range(3),['Window\nlong2 - old','dt\nfine1 - long2','Damping\nweak2 - long2'],fontsize=7)
        axis.set(title=f'{SYMBOLS[key]}: {n} atoms, {t} K',ylabel='Response difference (GPa)');axis.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    axis=axes[-1,-1]
    for i,row in enumerate(report['npt']):
        for engine,label,color,marker,offset in ENGINES:
            value=row['engines'][engine]['internal_temperature'];shift={k:value[k]-row['target'] for k in ('mean','lower','upper')}
            error(axis,[i+offset],[shift],fmt=marker,color=color)
    axis.axhline(0,color='gray',linewidth=.8);axis.set_xticks(range(6),[r['variant']+'\n'+str(r['target']) for r in report['npt']],fontsize=7,rotation=25)
    axis.set(title='108-atom NPT temperature',ylabel='Mean internal T - target (K)');axis.grid(alpha=.2)
    save(fig,'copper-path-convergence')


def shear(report):
    fig,axes=plt.subplots(2,3,figsize=(6.8,5.3),sharey='row')
    for column,campaign in enumerate(LABELS):
        for engine,label,color,marker,offset in ENGINES:
            row=next(r for r in report['paths'] if r['campaign']==campaign and r['engine']==engine)['components']['C44']
            error(axes[0,column],np.arange(4)+offset,[row['states'][k] for k in 'ABCD'],fmt=marker,color=color,label=label)
            for i,path in enumerate(('original','reverse')):
                value=row['volume_fractions'][path]
                if value:error(axes[1,column],[i+offset],[value],fmt=marker,color=color)
        axes[0,column].set_xticks(range(4),list('ABCD'),fontsize=8)
        axes[1,column].set_xticks(range(2),['Original','Reverse'],fontsize=8)
        axes[0,column].set_title(LABELS[campaign])
    axes[0,0].set_ylabel(r'$C_{44}$ (GPa)');axes[1,0].set_ylabel('Volume contribution / total')
    axes[0,0].legend(fontsize=7)
    for a in axes.flat:a.grid(alpha=.2)
    save(fig,'copper-path-shear')


def pressure(report):
    fig,axes=plt.subplots(3,1,figsize=(6.6,6.4),sharex=True,sharey=True)
    corners=((300,300),(600,300),(600,600),(300,600))
    for axis,(campaign,label) in zip(axes,(('stress',LABELS['baseline']),('large',LABELS['large']),('mishin',LABELS['mishin']))):
        for engine,name,color,marker,offset in ENGINES:
            rows=[next(r for r in report['prestress'] if r['campaign']==campaign and r['target']==t and r['reference_temperature']==v)['engines'][engine]['pressure'] for t,v in corners]
            error(axis,np.arange(4)+offset,rows,fmt=marker,color=color,label=name)
        axis.axhline(0,color='gray',linewidth=.8);axis.set(title=label,ylabel='Pressure (GPa)');axis.grid(alpha=.2)
    axes[0].legend(fontsize=8);axes[-1].set_xticks(range(4),['A: 300 K / V300','B: 600 K / V300','C: 600 K / V600','D: 300 K / V600'],fontsize=8)
    save(fig,'copper-path-pressure')


def interaction(report):
    fig,axes=plt.subplots(1,2,figsize=(6.6,3.2),sharey=True)
    for engine,label,color,marker,offset in ENGINES:
        r=next(r for r in report['paths'] if r['campaign']=='baseline' and r['engine']==engine)
        error(axes[0],np.arange(4)+offset,[r['components'][k]['contrasts']['mixed_difference'] for k in ('C11','C12','C44','B')],fmt=marker,color=color,label=label)
        rows=[next(r for r in report['paths'] if r['campaign']==c and r['engine']==engine)['components']['C44']['contrasts']['mixed_difference'] for c in LABELS]
        error(axes[1],np.arange(3)+offset,rows,fmt=marker,color=color)
    axes[0].set_xticks(range(4),[SYMBOLS[k] for k in ('C11','C12','C44','B')]);axes[1].set_xticks(range(3),['u3/864','u3/1372','Mishin/864'],fontsize=8,rotation=20)
    axes[0].set(title='u3 / 864: tensor components',ylabel=r'$I = A-B+C-D$ (GPa)');axes[1].set(title='Shear interaction')
    axes[0].legend(fontsize=7)
    for a in axes:a.axhline(0,color='gray',linewidth=.8);a.grid(alpha=.2)
    save(fig,'copper-path-interaction')


def formatted(value,digits=3):
    if value is None:return 'withheld'
    return f"{value['mean']:.{digits}f} [{value['lower']:.{digits}f}, {value['upper']:.{digits}f}]"


def table(name,columns,header,rows):
    text=['\\begin{tabular}{'+columns+'}',r'\toprule',header+r'\\',r'\midrule']
    text+=[' & '.join(row)+r'\\' for row in rows];text += [r'\bottomrule',r'\end{tabular}']
    (PAPER/'generated'/('copper-path-'+name+'.tex')).write_text('\n'.join(text)+'\n',encoding='ascii')



def reference_expansion(data,report):
    """Secondary material context from the already required reference preparations."""
    plan=cases(report['settings']);result=[]
    for campaign in ('large','mishin'):
        selected=[c for c in plan if c['campaign']==campaign and c['ensemble']=='NPT']
        if len(selected)!=16:raise ValueError('complete fresh reference parents are required')
        details={c['name']:json.loads(gzip.decompress((data/report['cases'][c['name']]['path']).read_bytes())) for c in selected}
        for engine in ('native','lammps'):
            values={t:[details[c['name']]['metrics'][engine]['means']['lattice'] for c in sorted(selected,key=lambda c:c['replica']) if c['target']==t] for t in (300,600)}
            result.append(dict(campaign=campaign,engine=engine,particles=selected[0]['particles'],
                lattice={str(t):interval(values[t]) for t in (300,600)},coefficient=expansion(values[300],values[600],300)))
    return result



def additional_halves(report):
    groups={}
    for row in report['replica_stiffness']:
        if row['campaign'] not in ('reverse','large','mishin'):continue
        for key in row['engines']['native']['full']:
            group=(row['campaign'],row['particles'],row['target'],row['reference_temperature'],key)
            groups.setdefault(group,[]).append(row)
    result=[]
    for (campaign,n,target,reference,key),rows in groups.items():
        if len(rows)!=8 or len({r['root_name'] for r in rows})!=8:raise ValueError('eight distinct parent differences are required')
        result.append(dict(campaign=campaign,particles=n,target=target,reference_temperature=reference,component=key,
            engines={e:interval(r['engines'][e]['halves'][1][key]-r['engines'][e]['halves'][0][key] for r in sorted(rows,key=lambda r:r['replica'])) for e in ('native','lammps')}))
    order={(300,300):0,(600,300):1,(600,600):2,(300,600):3}
    result.sort(key=lambda r:(('reverse','large','mishin').index(r['campaign']),order[r['target'],r['reference_temperature']],('C11','C12','C44','B').index(r['component'])))
    return result


def tables(report):
    rows=[];shifts=[]
    for r in report['convergence']:
        for key in r['engines']['native']:
            for variant in ('long2','fine1','weak2'):
                rows.append([str(r['particles']),str(r['target']),SYMBOLS[key],variant]+
                    [formatted(r['engines'][engine][key]['variants'][variant],2) for engine in ('native','lammps')]+
                    [formatted(r['engine_differences'][variant][key],3)])
            for engine,label,_,_,_ in ENGINES:
                q=r['engines'][engine][key]
                shifts.append([str(r['particles']),str(r['target']),SYMBOLS[key],'MW' if engine=='native' else 'LMP',formatted(q['extension_shift']),formatted(q['differences']['fine1']),formatted(q['differences']['weak2']),formatted(q['long2_half_difference'])])
    table('convergence','rrlllrr',r'$N$ & $T$ & Response & Profile & MW (GPa) & LMP (GPa) & MW-LMP (GPa)',rows)
    table('shifts','rrllrrrr',r'$N$ & $T$ & Response & Engine & Long2-old & Fine1-long2 & Weak2-long2 & Late-early',shifts)
    rows=[]
    for r in report['npt']:
        for engine,label,_,_,_ in ENGINES:
            q=r['engines'][engine]
            rows.append([r['variant'],str(r['target']),'MW' if engine=='native' else 'LMP',formatted(q['internal_temperature']),formatted(q['lattice'],6),formatted(q['pressure'],6)])
    table('npt','lrllrr',r'Profile & Target (K) & Engine & Internal $T$ (K) & Lattice (angstrom) & Pressure (GPa)',rows)
    states=[];contrasts=[];fractions=[]
    for r in report['paths']:
        campaign=r['campaign'];engine='MW' if r['engine']=='native' else 'LMP'
        for key,q in r['components'].items():
            states.append([LABELS[campaign],SYMBOLS[key],engine]+[formatted(q['states'][k],2) for k in 'ABCD'])
            contrasts.append([LABELS[campaign],SYMBOLS[key],engine]+[formatted(q['contrasts'][k],2) for k in ('temperature_at_cold_volume','volume_at_warm_temperature','volume_at_cold_temperature','temperature_at_warm_volume','mixed_difference')])
            if key=='C44':fractions.append([LABELS[campaign],engine,formatted(q['contrasts']['total']),formatted(q['volume_fractions']['original']),formatted(q['volume_fractions']['reverse']),formatted(q['contrasts']['mixed_difference'])])
    table('states','lllrrrr',r'Model/size & Response & Engine & A & B & C & D',states)
    table('contrasts','lllrrrrr',r'Model/size & Response & Engine & $B-A$ & $C-B$ & $D-A$ & $C-D$ & $A-B+C-D$',contrasts)
    table('fractions','llrrrr',r'Model/size & Engine & Total (GPa) & Original volume fraction & Reverse volume fraction & Interaction (GPa)',fractions)
    rows=[]
    for r in report['prestress']:
        for engine,label,_,_,_ in ENGINES:
            q=r['engines'][engine];campaign='baseline' if r['campaign']=='stress' else r['campaign']
            rows.append([LABELS[campaign],str(r['target']),'V'+str(r['reference_temperature']),'MW' if engine=='native' else 'LMP',formatted(q['pressure']),formatted(q['internal_temperature'])])
    table('pressure','lrl lrr'.replace(' ',''),r'Model/size & $T$ & Volume & Engine & Pressure (GPa) & Internal $T$ (K)',rows)
    rows=[]
    for r in report['reference_expansion']:
        coefficient={k:r['coefficient'][k]*1e6 for k in ('mean','lower','upper')}
        rows.append([LABELS[r['campaign']],'MW' if r['engine']=='native' else 'LMP',
            formatted(r['lattice']['300'],6),formatted(r['lattice']['600'],6),formatted(coefficient)])
    table('reference-expansion','llrrr',r'Model/size & Engine & $a_{300}$ (angstrom) & $a_{600}$ (angstrom) & $\alpha$ ($10^{-6}$/K)',rows)
    rows=[]
    for r in report['additional_halves']:
        campaign='baseline' if r['campaign']=='reverse' else r['campaign']
        rows.append([LABELS[campaign],str(r['target']),'V'+str(r['reference_temperature']),SYMBOLS[r['component']]]+
            [formatted(r['engines'][e]) for e in ('native','lammps')])
    table('additional-halves','lrllrr',r'Model/size & $T$ & Volume & Response & MW late-early (GPa) & LMP late-early (GPa)',rows)




def numbers(report):
    values={}
    def put(stem,row,digits=3):
        for bound in ('mean','lower','upper'):values[stem+bound.capitalize()]=f"{row[bound]:.{digits}f}" if row else 'withheld'
    for campaign,label in (('baseline','Base'),('large','Large'),('mishin','Mishin')):
        row=next(r for r in report['paths'] if r['campaign']==campaign and r['engine']=='native')['components']['C44']
        for path,title in (('original','Original'),('reverse','Reverse')):put('Path'+label+title+'Share',row['volume_fractions'][path])
        put('Path'+label+'Interaction',row['contrasts']['mixed_difference'])
        for state in 'ABCD':put('Path'+label+'State'+state,row['states'][state])
    for component,label in (('C11','Long'),('C12','Trans'),('C44','Shear'),('B','Bulk')):
        row=next(r for r in report['paths'] if r['campaign']=='baseline' and r['engine']=='native')['components'][component]
        put('Path'+label+'Interaction',row['contrasts']['mixed_difference'])
        put('Path'+label+'ReverseTemperature',row['contrasts']['temperature_at_warm_volume'])
        put('Path'+label+'ReverseVolume',row['contrasts']['volume_at_cold_temperature'])
    for campaign,label in (('stress','Base'),('large','Large'),('mishin','Mishin')):
        for target,volume,corner in ((300,300,'A'),(600,300,'B'),(600,600,'C'),(300,600,'D')):
            row=next(r for r in report['prestress'] if r['campaign']==campaign and r['target']==target and r['reference_temperature']==volume)
            put('Path'+label+'Pressure'+corner,row['engines']['native']['pressure'])
            put('Path'+label+'Pressure'+corner+'Source',row['engines']['lammps']['pressure'],6)
    for n,target,key,label in ((108,300,'C11','SmallColdLong'),(108,300,'C12','SmallColdTrans'),(108,300,'C44','SmallColdShear'),(108,600,'C44','SmallWarmShear'),(256,300,'C44','MiddleColdShear')):
        row=next(r for r in report['convergence'] if r['particles']==n and r['target']==target and key in r['engines']['native'])
        put('Path'+label+'Window',row['engines']['native'][key]['extension_shift'])
        put('Path'+label+'Half',row['engines']['native'][key]['long2_half_difference'])
        put('Path'+label+'SourceWindow',row['engines']['lammps'][key]['extension_shift'])
        put('Path'+label+'SourceHalf',row['engines']['lammps'][key]['long2_half_difference'])
        for variant,title in (('long2','Long'),('fine1','Fine'),('weak2','Weak')):
            put('Path'+label+title+'Gap',row['engine_differences'][variant][key])
        for variant,title in (('fine1','Fine'),('weak2','Weak')):
            put('Path'+label+title+'Change',row['engines']['native'][key]['differences'][variant])
    for row in report['additional_halves']:
        label='ReverseD' if row['campaign']=='reverse' else ('LargeState' if row['campaign']=='large' else 'MishinState')+{(300,300):'A',(600,300):'B',(600,600):'C',(300,600):'D'}[row['target'],row['reference_temperature']]
        component={'C11':'Long','C12':'Trans','C44':'Shear','B':'Bulk'}[row['component']]
        put('Path'+label+component+'Half',row['engines']['native'])
        put('Path'+label+component+'SourceHalf',row['engines']['lammps'])
    for row in report['reference_expansion']:
        if row['engine']=='native':
            label='Large' if row['campaign']=='large' else 'Mishin'
            put('Path'+label+'Alpha',{k:row['coefficient'][k]*1e6 for k in ('mean','lower','upper')})
            put('Path'+label+'ColdLattice',row['lattice']['300'],6)
            put('Path'+label+'WarmLattice',row['lattice']['600'],6)
    for row in report['npt']:
        profile={'long2':'Long','fine1':'Fine','weak2':'Weak'}[row['variant']]
        temperature='Cold' if row['target']==300 else 'Warm'
        for engine,label in (('native','Native'),('lammps','Source')):
            stem='PathNpt'+profile+temperature+label
            put(stem+'Temperature',row['engines'][engine]['internal_temperature'])
            put(stem+'Lattice',row['engines'][engine]['lattice'],6)
            put(stem+'Pressure',row['engines'][engine]['pressure'],6)
    text=[f'\\newcommand{{\\{key}}}{{{value}}}' for key,value in values.items()]
    (PAPER/'generated/copper-path-numbers.tex').write_text('\n'.join(text)+'\n',encoding='ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'benchmarks/results/copper-path');args=parser.parse_args();data=args.data.resolve()
    evidence=json.loads((data/'evidence.json').read_text());verification=json.loads((data/'verification.json').read_text())
    if not verification['passed'] or not verification['exact_reanalysis']:raise ValueError('verify the complete archive first')
    for name,expected in evidence['artifacts'].items():
        if digest(data/name)!=expected:raise ValueError('changed source observation: '+name)
    report=json.loads((data/'analysis.json').read_text())
    if report['analysis_sha256']!=digest(ROOT/'benchmarks/copper_path_analysis.py'):
        raise ValueError('analysis definitions changed')
    if report['helper_sha256']!={name:digest(ROOT/name) for name in HELPERS}:raise ValueError('analysis helpers changed')
    report['reference_expansion']=reference_expansion(data,report)
    report['additional_halves']=additional_halves(report)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    scheme(report);convergence(report);shear(report);pressure(report);interaction(report);tables(report);numbers(report)
    files=[PAPER/('copper-path-'+name+suffix) for name in ('scheme','convergence','shear','pressure','interaction') for suffix in ('.pdf','.png')]
    files+=list((PAPER/'generated').glob('copper-path-*.tex'))
    write_json(PAPER/'copper-path-evidence.json',dict(source_evidence_sha256=digest(data/'evidence.json'),
        generator_sha256=digest(__file__),input_sha256={name:digest(data/name) for name in ('analysis.json','verification.json')},
        helper_sha256={name:digest(ROOT/name) for name in ('benchmarks/copper_path_analysis.py',*HELPERS)},
        output_sha256={str(p.relative_to(PAPER)):digest(p) for p in sorted(files)},
        versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__),
        secondary_context='Reference-parent expansion and additional-path half-window summaries use the already required records; no new trajectories or primary-estimator changes.',
        interpretation='Derived from every registered case. Conditional extensions are paired sensitivity tests, not new independent replicas.'))


if __name__=='__main__':main()
