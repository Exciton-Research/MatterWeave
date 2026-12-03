#!/usr/bin/env python3
"""Render complete verified precision outcomes; never select passing comparisons."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.publish_copper_precision import artifacts,read
from benchmarks.copper_precision_statistics import interval,uncertainty
from benchmarks.research_followup import digest,write_json

ROOT=Path(__file__).resolve().parents[1]
LABELS=dict(nonlinear_density='D',remaining_regular='R',cutoff_boundary='boundary',fluctuation='fluctuation')
MODEL=dict(mishin='Mishin',u3='Universal-3')
COMPARISON=dict(within_margin='lies within the practical margin',
    resolved_difference='lies wholly beyond the practical margin',inconclusive='is inconclusive at the practical margin')
INTERACTION=dict(resolved_nonzero='is resolved as nonzero',practically_small='is practically small at the stated margin',
    unresolved='remains unresolved at this precision')


def estimate(item,digits=3):
    if item is None: return 'withheld'
    def number(v):
        value=round(v,digits)
        return f'{0. if value==0 else value:.{digits}f}'
    return number(item['mean'])+' ['+number(item['lower'])+', '+number(item['upper'])+']'


def state_total(path,state):
    labels=path['component_order']; k='ABCD'.index(state); m=len(labels)
    cov=np.asarray(path['covariance_of_state_component_means'])[k*m:(k+1)*m,k*m:(k+1)*m]
    mean=sum(path['states'][state][label]['mean'] for label in labels)
    return uncertainty(mean,float(cov.sum()))


def render_manuscripts(out):
    """Render only after outcome generation; preserve user-edited manuscripts."""
    history=ROOT/'paper/history/copper-sampling-2026-12-03'
    for stem,template in (('copper-elasticity','copper-precision-article'),('copper-confirmation-si','copper-precision-si')):
        source=ROOT/'paper/templates'/(template+'.tex'); target=out/(stem+'.tex')
        if target.exists() and target.read_bytes() not in ((history/(stem+'.tex')).read_bytes(),source.read_bytes()):
            raise ValueError('Retain and review manuscript edits before regeneration: '+str(target))
        shutil.copy2(source,target)


def verified(folder):
    proof=read(folder/'publication-verification.json'); evidence=read(folder/'evidence.json')
    if (not proof['passed'] or not proof['parent_inference_reanalysis']
            or proof['evidence_sha256']!=digest(folder/'evidence.json') or evidence['artifacts']!=artifacts(folder)):
        raise ValueError('Complete verified publication required: '+str(folder))
    return read(folder/'analysis.json.gz')


def table(path,headers,rows,long=False):
    environment='longtable' if long else 'tabular'
    specification=(r'>{\raggedright\arraybackslash}p{.22\linewidth}'
        r'>{\raggedright\arraybackslash}p{.22\linewidth}'
        r'>{\raggedright\arraybackslash}p{.26\linewidth}'
        r'>{\raggedright\arraybackslash}p{.16\linewidth}') if long else 'l'+'r'*(len(headers)-1)
    lines=['\\begin{'+environment+'}{'+specification+'}',r'\toprule',
        ' & '.join(headers)+r' \\',r'\midrule']
    if long: lines.append(r'\endhead')
    lines.extend(' & '.join(row)+r' \\' for row in rows)
    lines.extend((r'\bottomrule','\\end{'+environment+'}'))
    path.write_text('\n'.join(lines)+'\n',encoding='ascii')


def errorbar(ax,y,value,color,marker='o',offset=0.):
    ax.errorbar(value['mean'],y+offset,xerr=[[value['mean']-value['lower']],[value['upper']-value['mean']]],
        fmt=marker,color=color,capsize=3,markersize=4)


def generate(main_folder,native_folder,stress_path,density_folder,out):
    main=verified(main_folder); native=verified(native_folder); stress=read(stress_path); density=read(density_folder/'analysis.json')
    original_sha=hashlib.sha256(gzip.decompress((main_folder/'analysis.json.gz').read_bytes())).hexdigest()
    if stress['inputs']['analysis_sha256']!=original_sha or density['primary_analysis_sha256']!=original_sha:
        raise ValueError('Secondary results belong to another primary analysis')
    for name,entry in density['cases'].items():
        if digest(density_folder/entry['path'])!=entry['sha256']: raise ValueError('Density observations changed: '+name)
    if len(main['cases'])!=576 or len(native['cases'])!=32 or len(density['cases'])!=256:
        raise ValueError('Complete declared cohorts required')
    out.mkdir(parents=True,exist_ok=True); generated=out/'generated'; generated.mkdir(exist_ok=True)
    plt.rcParams['font.family']='DejaVu Sans'; outputs=[]; macros=[]; csv_rows=[]
    def save(fig,name):
        if main.get('synthetic_test_only'):
            fig.suptitle('SYNTHETIC TEST DATA - NOT SCIENTIFIC EVIDENCE',fontsize=11,color='#a00000')
            fig.tight_layout(rect=(0.,0.,1.,.93))
        else: fig.tight_layout()
        for suffix in ('.pdf','.png'):
            path=out/(name+suffix)
            fig.savefig(path,**(dict(metadata={'CreationDate':None,'ModDate':None}) if suffix=='.pdf' else dict(dpi=180)))
            outputs.append(path)
        plt.close(fig)
    def add(family,context,quantity,value,decision=None):
        csv_rows.append(dict(family=family,context=context,quantity=quantity,mean=value['mean'],lower=value['lower'],
            upper=value['upper'],standard_error=value['standard_error'],halfwidth=value['halfwidth'],
            comparison=decision['comparison'] if decision else '',interaction=decision['interaction'] if decision else '',
            meets_precision_goal=decision['meets_precision_goal'] if decision else ''))
    def macro(name,value): macros.append('\\newcommand{\\Precision'+name+'}{'+value+'}')
    def prefix(model,n): return ('Mishin' if model=='mishin' else 'UThree')+('Small' if n==864 else 'Large')
    primary=[p for p in main['paths'] if p['window']=='primary']
    paths={(p['model'],p['sampler'],p['particles']):p for p in primary}
    stress_groups={(g['model'],g['sampler'],g['particles']):g for g in stress['groups'] if g['window']=='primary'}
    responses=[]; path_table=[]; fractions_table=[]; interaction_table=[]
    for p in main['paths']:
        context=f"{MODEL[p['model']]} {p['sampler']} N{p['particles']} {p['window']}"
        for method in ('microscopic','finite_strain','second_piola','microscopic_minus_finite_strain'):
            if method not in p: continue
            for state,values in p[method]['states'].items():
                for label,value in values.items(): add('state',context+' '+state,method+' '+label,value)
                add('state',context+' '+state,method+' total',state_total(p[method],state))
            for contrast,result in p[method]['contrasts'].items():
                for label,d in {**result['components'],'total':result['total']}.items():
                    add('path',context,method+' '+contrast+' '+label,d['estimate'],d)
    for key,p in sorted(paths.items()):
        model,sampler,n=key; label=f'{MODEL[model]} '+('L' if sampler=='langevin' else 'NH')+f' N{n}'
        microscopic=p['microscopic']; total=microscopic['contrasts']['total']['total']; interaction=microscopic['contrasts']['interaction']
        responses.append([label,*[estimate(state_total(microscopic,s)) for s in 'ABCD']])
        interaction_table.append([label,*[estimate(interaction['components'][k]['estimate'],6 if k in ('nonlinear_density','cutoff_boundary') else 3)
            for k in LABELS],estimate(interaction['total']['estimate'])])
        if sampler!='langevin': continue
        pre=prefix(model,n); g=stress_groups[key]
        macro(pre+'Total',estimate(total['estimate']))
        macro(pre+'Interaction',estimate(interaction['total']['estimate']))
        macro(pre+'InteractionDecision',INTERACTION[interaction['total']['interaction']])
        for k,name in LABELS.items():
            macro(pre+'Interaction'+name.capitalize(),estimate(interaction['components'][k]['estimate'],6 if name in ('D','boundary') else 3))
            macro(pre+'Thermal'+name.capitalize(),estimate(microscopic['contrasts']['total']['components'][k]['estimate'],6 if name in ('D','boundary') else 3))
        for state in 'ABCD': macro(pre+'State'+state,estimate(state_total(microscopic,state)))
        path_table.append([label,*[estimate(microscopic['contrasts'][c]['total']['estimate']) for c in
            ('temperature_at_cold_volume','volume_at_warm_temperature','volume_at_cold_temperature','temperature_at_warm_volume','interaction')]])
        fraction_row=[label]
        for method,prepart in (('cauchy_fractions','Cauchy'),('green_fractions','Green')):
            f=g[method]['volume_fractions']
            for order in ('original','reverse'):
                value=f[order] if f else None; macro(pre+prepart+order.capitalize()+'Fraction',estimate(value))
                fraction_row.append(estimate(value))
        fractions_table.append(fraction_row)
        macro(pre+'PressureInteraction',estimate(g['normal_pressure']['contrasts']['interaction']['total']['estimate']))
        if 'finite_strain' in p:
            macro(pre+'FiniteInteraction',estimate(p['finite_strain']['contrasts']['interaction']['total']['estimate']))
            macro(pre+'InteractionResidual',estimate(p['microscopic_minus_finite_strain']['contrasts']['interaction']['total']['estimate']))
    for c in main['contrasts']:
        context=f"{MODEL[c['model']]} {c['kind']}"
        for method in ('microscopic','finite_strain'):
            if method not in c: continue
            for contrast,result in c[method]['contrasts'].items():
                for label,d in {**result['components'],'total':result['total']}.items():
                    add('paired condition contrast',context,method+' '+contrast+' '+label,d['estimate'],d)
        if c['kind']=='size':
            pre='Mishin' if c['model']=='mishin' else 'UThree'
            macro(pre+'SizeInteraction',estimate(c['microscopic']['contrasts']['interaction']['total']['estimate']))
    diagnostic_table=[]
    for cohort,diagnostics in (('main',main['diagnostics']),('companion',native['diagnostics'])):
        for d in diagnostics:
            context=' '.join(str(d[k]) for k in ('model','engine','sampler','particles','state') if k in d).replace('_',' ')
            quantity=d['kind'].replace('_',' ')+((' '+d['route']) if 'route' in d else '')
            if 'cadence_ps' in d: quantity+=' '+str(d['cadence_ps'])+' ps'
            result=d['result']; add(cohort+' diagnostic',context,quantity,result['estimate'],result)
            diagnostic_table.append([context,quantity,estimate(result['estimate']),result['comparison'].replace('_',' ')])
            if cohort=='main' and d['kind']=='size' and d['state']=='C':
                pre='Mishin' if d['model']=='mishin' else 'UThree'; macro(pre+'SizeC',estimate(result['estimate']))
                macro(pre+'SizeCDecision',COMPARISON[result['comparison']])
            if cohort=='companion' and d['kind'] in ('late_minus_early','native_minus_source'):
                pre=('Native' if d.get('engine')=='native' else 'Source')+'WarmHalf' if d['kind']=='late_minus_early' else 'NativeMinusSource'
                macro(pre,estimate(result['estimate'])); macro(pre+'Decision',COMPARISON[result['comparison']])
    for engine,values in native['engines'].items():
        add('companion response',engine,'total',values['response'])
        for label,value in values['components'].items(): add('companion response',engine,label,value)
    for label,value in native['paired_components']['values'].items(): add('companion paired component','native minus source',label,value)
    density_table=[]; density_interactions=[]; doubling_table=[]
    for group in density['groups']:
        pre=prefix(group['model'],group['particles']); label=f"{MODEL[group['model']]} N{group['particles']}"
        macro(pre+'DensityQuadraticInteraction',estimate(group['interactions']['quadratic_density_GPa'],6))
        macro(pre+'DensityResidualInteraction',estimate(group['interactions']['exact_minus_quadratic_GPa'],6))
        macro(pre+'MaxDisplacement',f"{group['maximum_site_displacement_A']:.4f}")
        for state,values in group['states'].items():
            density_table.append([label+' '+state,*[estimate(values[k],6) for k in
                ('exact_density_GPa','quadratic_density_GPa','exact_minus_quadratic_GPa','mean_square_displacement_A2')]])
            for metric,value in values.items():
                if value is not None: add('density state',label+' '+state,metric,value)
        density_interactions.append([label,*[estimate(group['interactions'][k],6) for k in
            ('exact_density_GPa','quadratic_density_GPa','exact_minus_quadratic_GPa')]])
        for metric,values in group['temperature_doubling_residuals'].items():
            for reference,value in values.items(): add('temperature doubling residual',label+' '+reference,metric,value)
        for reference,refname in (('cold_reference','Cold'),('warm_reference','Warm')):
            values=group['temperature_doubling_residuals']
            doubling_table.append([label+' '+refname,*[estimate(values[k][reference],6) for k in
                ('exact_density_GPa','quadratic_density_GPa','mean_square_displacement_A2')]])
            for metric,name in (('exact_density_GPa','Density'),('quadratic_density_GPa','Quadratic'),('mean_square_displacement_A2','Displacement')):
                macro(pre+name+refname+'Doubling',estimate(values[metric][reference],6))
        for metric,value in group['interactions'].items(): add('density interaction',label,metric,value)
    expansion=[]
    for model in ('u3','mishin'):
        a={t:[] for t in (300,600)}
        for path in sorted((main_folder/'receipts').glob(model+'-T*-NPT.json.gz')):
            r=read(path); a[r['case']['target']].append(r['mean_lattice_A'])
        if any(len(v)!=16 for v in a.values()): raise ValueError('All fresh NPT parents required')
        cold,warm=interval(a[300]),interval(a[600]); factor=1e6/300
        alpha=uncertainty(float(factor*np.log(warm['mean']/cold['mean'])),
            factor**2*(warm['standard_error']**2/warm['mean']**2+cold['standard_error']**2/cold['mean']**2))
        expansion.append([MODEL[model],estimate(cold,6),estimate(warm,6),estimate(alpha)])
        macro(('Mishin' if model=='mishin' else 'UThree')+'Expansion',estimate(alpha))
        for t,value in ((300,cold),(600,warm)): add('reference lattice',MODEL[model],str(t)+' K Angstrom',value)
        add('expansion',MODEL[model],'logarithmic 1e-6/K',alpha)
    thermal=[]; groups={}
    for ident,entry in main['cases'].items():
        row=read(main_folder/entry['path']); c=row['case']
        if c['gamma']==0: groups.setdefault((c['model'],c['sampler'],c['particles'],c['state']),[]).append(row)
    for key,rows in sorted(groups.items()):
        if sorted(r['case']['replica'] for r in rows)!=list(range(16)): raise ValueError('Thermal parent identities differ')
        label=MODEL[key[0]]+' '+('L' if key[1]=='langevin' else 'NH')+f' N{key[2]} '+key[3]
        values=[interval([r['scalar']['primary']['means'][k] for r in rows]) for k in ('temperature','pyy')]
        values.append(interval([r['scalar']['primary']['kinetic_variance_ratio'] for r in rows]))
        thermal.append([label,*[estimate(v) for v in values]])
        for metric,value in zip(('temperature K','normal pressure GPa','kinetic variance ratio'),values): add('thermal moments',label,metric,value)
    for engine in ('native','lammps'):
        rows=[read(native_folder/entry['path']) for ident,entry in native['cases'].items() if ident.startswith(engine+'/')]
        if sorted(r['case']['replica'] for r in rows)!=list(range(16)): raise ValueError('Companion thermal parents differ')
        values=[interval([r['scalar']['primary']['means'][k] for r in rows]) for k in ('temperature','pyy')]
        values.append(interval([r['scalar']['primary']['kinetic_variance_ratio'] for r in rows]))
        thermal.append(['Companion '+engine,*[estimate(v) for v in values]])
        for metric,value in zip(('temperature K','normal pressure GPa','kinetic variance ratio'),values): add('companion thermal moments',engine,metric,value)
    tables=[('responses',['Condition','A','B','C','D'],responses),
        ('paths',['Condition',r'$B-A$',r'$C-B$',r'$D-A$',r'$C-D$',r'$I$'],path_table),
        ('fractions',['Condition',r'$f_V$',r'$f_V^{rev}$',r'$f_{V,Green}$',r'$f_{V,Green}^{rev}$'],fractions_table),
        ('interactions',['Condition',r'$I_D$',r'$I_R$',r'$I_{boundary}$',r'$I_{fluct}$',r'$I$'],interaction_table),
        ('density',['Condition',r'$D$ (GPa)',r'$D_2$ (GPa)',r'$D-D_2$ (GPa)',r'$\langle u^2\rangle$ (A$^2$)'],density_table),
        ('density-interactions',['Condition',r'$I_D$',r'$I_{D_2}$',r'$I_{D-D_2}$'],density_interactions),
        ('density-doubling',['Condition',r'$D_{hot}-2D_{cold}$',r'$D_{2,hot}-2D_{2,cold}$',r'$u^2_{hot}-2u^2_{cold}$'],doubling_table),
        ('thermal',['Condition','Temperature (K)','Pyy (GPa)','Kinetic variance ratio'],thermal),
        ('expansion',['Model',r'$a_{300}$ (A)',r'$a_{600}$ (A)',r'$10^6\alpha$ (K$^{-1}$)'],expansion)]
    for name,headers,rows in tables:
        path=generated/('copper-precision-'+name+'.tex'); table(path,headers,rows); outputs.append(path)
    path=generated/'copper-precision-diagnostics.tex'
    table(path,['Condition','Contrast','GPa: mean [interval]','Decision'],diagnostic_table,long=True); outputs.append(path)
    path=generated/'copper-precision-numbers.tex'; path.write_text('\n'.join(macros)+'\n',encoding='ascii'); outputs.append(path)
    path=out/'copper-precision-outcomes.csv'
    with path.open('w',newline='',encoding='ascii') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(csv_rows[0]),lineterminator='\n'); writer.writeheader(); writer.writerows(csv_rows)
    outputs.append(path)
    # Every main Langevin condition is shown; NH and all secondary windows
    # remain in the complete tables/CSV rather than being selected by outcome.
    fig,axes=plt.subplots(2,2,figsize=(9,6.6))
    for ax,(model,n) in zip(axes.flat,((m,n) for m in ('u3','mishin') for n in (864,2048))):
        g=stress_groups[(model,'langevin',n)]
        for j,state in enumerate('ABCD'):
            errorbar(ax,j,state_total(g['cauchy'],state),'#216e9c',offset=-.1)
            errorbar(ax,j,state_total(g['green'],state),'#4d8a64',marker='s',offset=.1)
        ax.set_yticks(range(4),list('ABCD')); ax.invert_yaxis(); ax.set(title=f'{MODEL[model]} N{n}',xlabel='Shear response (GPa)')
        ax.grid(axis='x',alpha=.2)
    save(fig,'copper-precision-responses')
    fig,axes=plt.subplots(2,2,figsize=(9,6.6))
    for ax,(model,n) in zip(axes.flat,((m,n) for m in ('u3','mishin') for n in (864,2048))):
        p=paths[(model,'langevin',n)]; result=p['microscopic']['contrasts']['interaction']
        for j,label in enumerate([*LABELS,'total']):
            item=result['total'] if label=='total' else result['components'][label]
            errorbar(ax,j,item['estimate'],'#216e9c')
        if 'finite_strain' in p: errorbar(ax,4,p['finite_strain']['contrasts']['interaction']['total']['estimate'],'#b75b2a',marker='s',offset=.15)
        ax.axvline(0,color='black',linewidth=.7); ax.set_yticks(range(5),['D','R','boundary','fluctuation','total']); ax.invert_yaxis()
        ax.set(title=f'{MODEL[model]} N{n}',xlabel='I = A-B+C-D (GPa)'); ax.grid(axis='x',alpha=.2)
    save(fig,'copper-precision-interaction')
    fig,axes=plt.subplots(1,3,figsize=(11,3.8)); checks=[[],[],[]]
    for d in native['diagnostics']:
        if d['kind'] in ('late_minus_early','native_minus_source'):
            checks[0].append((d.get('engine','native-source'),d['result']['estimate']))
    for d in main['diagnostics']:
        if d['kind'] in ('size','size_finite_strain') and d['state']=='C':
            checks[1].append((MODEL[d['model']]+(' strain' if d['kind']=='size_finite_strain' else ' curvature'),d['result']['estimate']))
    for d in main['contrasts']:
        checks[2].append((MODEL[d['model']]+' '+d['kind'],d['microscopic']['contrasts']['interaction']['total']['estimate']))
    for ax,rows,title in zip(axes,checks,('Warm companion, 2 fs','C: N2048-N864, 1 fs','Interaction contrasts, 1 fs')):
        for j,(label,value) in enumerate(rows): errorbar(ax,j,value,'#216e9c')
        ax.axvspan(-.2,.2,color='#4d8a64',alpha=.12); ax.axvline(0,color='black',linewidth=.7)
        ax.set_yticks(range(len(rows)),[r[0] for r in rows],fontsize=8); ax.invert_yaxis(); ax.set(title=title,xlabel='Difference (GPa)')
        ax.grid(axis='x',alpha=.2)
    save(fig,'copper-precision-diagnostics')
    fig,axes=plt.subplots(2,2,figsize=(9,6.6))
    for ax,group in zip(axes.flat,density['groups']):
        for j,state in enumerate('ABCD'):
            errorbar(ax,j,group['states'][state]['exact_density_GPa'],'#216e9c',offset=-.1)
            errorbar(ax,j,group['states'][state]['quadratic_density_GPa'],'#b75b2a',marker='s',offset=.1)
        ax.set_yticks(range(4),list('ABCD')); ax.invert_yaxis()
        ax.set(title=f"{MODEL[group['model']]} N{group['particles']}",xlabel='Density contribution (GPa)'); ax.grid(axis='x',alpha=.2)
    save(fig,'copper-precision-density')
    fig,ax=plt.subplots(figsize=(6.4,4.2))
    for model,color in (('u3','#216e9c'),('mishin','#b75b2a')):
        for n,marker in ((864,'o'),(2048,'s')):
            p=paths[(model,'langevin',n)]['microscopic']; a=state_total(p,'A'); c=state_total(p,'C')
            ax.errorbar([300,600],[a['mean'],c['mean']],yerr=[a['halfwidth'],c['halfwidth']],
                color=color,marker=marker,linestyle='-' if n==864 else '--',capsize=3,label=f'{MODEL[model]} N{n}')
    ax.plot([300,600],[75.8,67.7],'k^:',label='Smoothed ultrasonic reference')
    ax.set(xlabel='Temperature (K)',ylabel='Own-volume shear response (GPa)',xticks=[300,600]); ax.legend(fontsize=8); ax.grid(alpha=.2)
    save(fig,'copper-precision-experiment')
    text=['# Copper precision outcomes','',
        'Complete fixed-endpoint studies; approximate pointwise t15 intervals. '
        'The original +/-0.2 GPa margin and all failed comparisons are retained. '
        'This report does not establish exact canonical sampling, bulk extrapolation or unique electronic mechanisms.','',
        '| Model and size | Full I, GPa [interval] | Interpretation |','|---|---|---|']
    for (model,sampler,n),p in sorted(paths.items()):
        d=p['microscopic']['contrasts']['interaction']['total']
        text.append(f"| {MODEL[model]} {sampler} N{n} | {estimate(d['estimate'])} | {INTERACTION[d['interaction']]} |")
    text.extend(('', '| Companion contrast | GPa [interval] | Criterion |','|---|---|---|'))
    for d in native['diagnostics']:
        if d['kind'] in ('late_minus_early','native_minus_source'):
            text.append('| '+d['kind']+' '+d.get('engine','')+' | '+estimate(d['result']['estimate'])+' | '+COMPARISON[d['result']['comparison']]+' |')
    text.extend(('', 'All state, route, size, sampler, cadence and half-window contrasts are in '
        '`copper-precision-outcomes.csv`. The source-led main study uses 64 new NPT parents and 576 NVT branches; '
        'the 32-case native/source companion reuses the sixteen new Mishin warm parents. '
        'It adds no independent parents across cohorts. Main and companion windows/timesteps differ and are not pooled.', '',
        'The complete raw cohort is retained and independently checked locally. Public bundles distribute all '
        'parent analyses and an explicit full-raw subset; complete public raw-to-curvature reanalysis '
        'requires the remaining retained raw arrays. Individual movies illustrate recorded configurations, '
        'not sampling convergence or confidence-interval coverage.',''))
    path=out/'copper-precision-results.md'; path.write_text('\n'.join(text),encoding='ascii'); outputs.append(path)
    evidence=dict(program_sha256=digest(__file__),input_sha256={
        (p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)):digest(p) for p in
        (main_folder/'evidence.json',main_folder/'publication-verification.json',native_folder/'evidence.json',
         native_folder/'publication-verification.json',stress_path,density_folder/'analysis.json')},
        outputs={p.relative_to(out).as_posix():digest(p) for p in outputs},
        environment=dict(numpy=np.__version__,matplotlib=matplotlib.__version__,font_family='DejaVu Sans'),
        scope='All complete primary outcomes are retained. Figures show the fixed conditions, not a selection by significance.')
    write_json(out/'copper-precision-evidence.json',evidence); return evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('main','native','stress','density'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'paper')
    parser.add_argument('--render-manuscripts',action='store_true',help='Render the outcome-bound article/SI templates, retaining prior manuscripts')
    args=parser.parse_args()
    generate(args.main.resolve(),args.native.resolve(),args.stress.resolve(),args.density.resolve(),args.out.resolve())
    if args.render_manuscripts: render_manuscripts(args.out.resolve())
