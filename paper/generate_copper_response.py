#!/usr/bin/env python3
"""Generate stress-convention and targeted-response figures from saved analyses."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));PAPER=ROOT/'paper'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.research_followup import digest,write_json

DATA=ROOT/'benchmarks/results/copper-response'
LABELS={'baseline':'u3 / 864','large':'u3 / 1372','mishin':'Mishin / 864'}


def estimate(value,precision=4):
    return '--' if value is None else f"{value['mean']:.{precision}f} [{value['lower']:.{precision}f}, {value['upper']:.{precision}f}]"


def table(name,columns,rows):
    text='\\begin{tabular}{'+columns+'}\n\\toprule\n'+'\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
    (PAPER/'generated'/name).write_text(text,encoding='ascii')


def stress(report):
    fig,axes=plt.subplots(1,2,figsize=(6.8,3.2),sharey=True)
    for axis,path in zip(axes,('original','reverse')):
        for engine,color,eo in (('native','#2775a5',-.04),('lammps','#cc7434',.04)):
            for convention,marker,offset in (('cauchy','o',-.12),('second_piola','s',.12)):
                rows=[next(r for r in report['paths'] if r['campaign']==campaign and r['engine']==engine)[convention]['volume_fractions'][path] for campaign in LABELS]
                for i,r in enumerate(rows):
                    axis.errorbar([i+offset+eo],[r['mean']],yerr=[[r['mean']-r['lower']],[r['upper']-r['mean']]],
                        fmt=marker,color=color,mfc=color if convention=='cauchy' else 'white',capsize=3,markersize=4,
                        label=(('MatterWeave' if engine=='native' else 'LAMMPS')+' / '+('Cauchy' if convention=='cauchy' else 'second Piola')) if i==0 else None)
        axis.set_xticks(range(3),LABELS.values(),fontsize=8);axis.set_title(path.capitalize()+' route')
        axis.grid(alpha=.2);axis.set_ylim(.51,.99)
    axes[0].set_ylabel('Volume contribution / total shear change')
    axes[0].legend(fontsize=6,loc='upper left');fig.tight_layout()
    fig.savefig(PAPER/'copper-response-conventions.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(PAPER/'copper-response-conventions.png',dpi=180);plt.close(fig)
    fractions=[['Model / atoms','Engine','Route','Cauchy','Second Piola','Paired change']]
    states=[['Model / atoms','Engine','A','B','C','D']]
    numbers=[]
    for row in report['paths']:
        label=LABELS[row['campaign']];engine=row['engine'];engine_label='MatterWeave' if engine=='native' else 'LAMMPS'
        states.append([label,engine_label,*[estimate(row['second_piola']['states'][key]) for key in 'ABCD']])
        for path in ('original','reverse'):
            fractions.append([label,engine_label,path,estimate(row['cauchy']['volume_fractions'][path]),
                estimate(row['second_piola']['volume_fractions'][path]),estimate(row['fraction_shift'][path])])
        if engine=='native':
            prefix='Stress'+{'baseline':'Base','large':'Large','mishin':'Mishin'}[row['campaign']]
            values={path.capitalize():row['second_piola']['volume_fractions'][path] for path in ('original','reverse')}
            values.update(Interaction=row['second_piola']['contrasts']['mixed_difference'],
                Heating=row['second_piola']['contrasts']['temperature_at_cold_volume'],
                OriginalShift=row['fraction_shift']['original'],ReverseShift=row['fraction_shift']['reverse'])
            for name,value in values.items():
                for bound in ('mean','lower','upper'):
                    numbers.append('\\newcommand{\\'+prefix+name+bound.capitalize()+'}{'+f'{value[bound]:.4f}'+'}')
    table('copper-response-fractions.tex','lllrrr',fractions)
    table('copper-response-piola-states.tex','llrrrr',states)
    (PAPER/'generated/copper-response-numbers.tex').write_text('\n'.join(numbers)+'\n',encoding='ascii')


def main():
    report=json.loads((DATA/'stress-conventions.json').read_text());stress(report)
    inputs={'stress-conventions.json':digest(DATA/'stress-conventions.json')};helpers={}
    if (DATA/'analysis.json').exists():
        verification=json.loads((DATA/'verification.json').read_text())
        if not verification['passed'] or not verification['exact_reanalysis'] or verification['matched_pairs']!=120:
            raise ValueError('complete targeted response verification required')
        from paper.copper_response_outputs import generate
        generate(json.loads((DATA/'analysis.json').read_text()),verification,PAPER,table,estimate)
        inputs.update({name:digest(DATA/name) for name in ('analysis.json','verification.json','oracle.json')})
        helpers['paper/copper_response_outputs.py']=digest(PAPER/'copper_response_outputs.py')
    # The earlier static study owns copper-response-figure.{pdf,png}.
    # Record only products written by this generator.
    outputs=[PAPER/('copper-response-conventions.'+suffix) for suffix in ('pdf','png')]
    outputs += [PAPER/'generated'/('copper-response-'+name+'.tex') for name in ('fractions','piola-states','numbers')]
    if (DATA/'analysis.json').exists():
        outputs += [PAPER/('copper-response-'+name+'.'+suffix) for name in ('sampling','fluctuation') for suffix in ('pdf','png')]
        outputs += [PAPER/'generated'/('copper-response-'+name+'.tex') for name in (
            'profiles','controls','engine-gaps','windows','thermal','fluctuation','method-checks','endpoint','increments','sampling-numbers')]
    write_json(PAPER/'copper-response-evidence.json',dict(generator_sha256=digest(__file__),
        input_sha256=inputs,helper_sha256=helpers,
        output_sha256={str(f.relative_to(PAPER)):digest(f) for f in sorted(outputs)},
        convention=report['convention'],versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__)))


if __name__=='__main__':main()
