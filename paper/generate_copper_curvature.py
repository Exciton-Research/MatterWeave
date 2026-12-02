#!/usr/bin/env python3
"""Plot the verified post hoc static energy-curvature diagnostic."""

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));PAPER=ROOT/'paper'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.research_followup import digest,write_json


def main():
    data=ROOT/'benchmarks/results/copper-curvature-diagnostic'
    report=json.loads((data/'results.json').read_text());verified=json.loads((data/'verification.json').read_text())
    if not verified['passed'] or not verified['exact_static_reanalysis'] or verified['results_sha256']!=digest(data/'results.json'):
        raise ValueError('verified static diagnostic required')
    fig,axes=plt.subplots(2,2,figsize=(6.8,5.3));rows=[['Configuration / time','Increment','MatterWeave','LAMMPS','Linearized cutoff shift']]
    labels={'cold':'u3 / 300 K / 160 ps','warm':'u3 / 600 K / 0 ps','warm-later':'u3 / 600 K / 160 ps','mishin':'Mishin / 600 K / 64 ps'}
    hs={'0.001':r'$10^{-3}$','0.0003':r'$3\times10^{-4}$','0.0001':r'$10^{-4}$','3e-05':r'$3\times10^{-5}$',
        '1e-05':r'$10^{-5}$','3e-06':r'$3\times10^{-6}$','1e-06':r'$10^{-6}$'}
    for axis,row in zip(axes.flat,report['results']):
        values=row['increments'];increments=sorted(values,key=float);x=[float(h) for h in increments];base=values['0.0001']
        for engine,color,marker,label in (('native','#2775a5','o','MatterWeave'),('source','#cc7434','x','LAMMPS')):
            axis.plot(x,[values[h][engine+'_GPa'] for h in increments],marker=marker,color=color,label=label,ms=4,lw=1)
        prediction=[base['native_GPa']+values[h]['linearized_cutoff_GPa']-base['linearized_cutoff_GPa'] for h in increments]
        axis.plot(x,prediction,ls='--',color='#555555',label='Linearized cutoff / anchored',lw=1)
        axis.axvline(1e-4,color='gray',lw=.8,ls=':');axis.set_xscale('log');axis.grid(alpha=.2)
        axis.set_title(labels[row['label']],fontsize=9);axis.set_xlabel('Energy-strain increment')
        axis.set_ylabel("Instantaneous U'' / V (GPa)")
        for h in values:
            value=values[h];rows.append([labels[row['label']],hs[h],f"{value['native_GPa']:.5f}",f"{value['source_GPa']:.5f}",
                f"{value['linearized_cutoff_GPa']-base['linearized_cutoff_GPa']:.5f}"])
    axes[0,0].legend(fontsize=6);fig.tight_layout()
    fig.savefig(PAPER/'copper-curvature-diagnostic.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(PAPER/'copper-curvature-diagnostic.png',dpi=180);plt.close(fig)
    text='\\begin{tabular}{llrrr}\n\\toprule\n'+'\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
    (PAPER/'generated/copper-curvature-diagnostic.tex').write_text(text,encoding='ascii')
    warm=next(r for r in report['results'] if r['label']=='warm')
    numbers=[]
    for name,value in (('WarmNominal',warm['increments']['0.0001']['native_GPa']),
        ('WarmIntermediate',warm['increments']['3e-06']['native_GPa']),('WarmSmall',warm['increments']['1e-06']['native_GPa'])):
        numbers.append('\\newcommand{\\Curvature'+name+'}{'+f'{value:.5f}'+'}')
    value=verified['maximum_energy_difference_eV'];m,e=f'{value:.2e}'.split('e')
    numbers.append('\\newcommand{\\CurvatureEnergyMaximum}{'+m+r'\times10^{'+str(int(e))+'}}')
    (PAPER/'generated/copper-curvature-numbers.tex').write_text('\n'.join(numbers)+'\n',encoding='ascii')
    outputs=['copper-curvature-diagnostic.pdf','copper-curvature-diagnostic.png','generated/copper-curvature-diagnostic.tex','generated/copper-curvature-numbers.tex']
    write_json(PAPER/'copper-curvature-evidence.json',dict(generator_sha256=digest(__file__),
        input_sha256={name:digest(data/name) for name in ('results.json','verification.json','protocol.json')},
        output_sha256={name:digest(PAPER/name) for name in outputs},versions=dict(numpy=np.__version__,matplotlib=matplotlib.__version__),
        scope='Post hoc static increment diagnostic; linearized cutoff curves are anchored at the measured 1e-4 curvature. These are instantaneous energy derivatives, not ensemble moduli.'))


if __name__=='__main__':main()
