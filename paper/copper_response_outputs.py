"""Figures and tables for the complete targeted Cu response cohort."""

import matplotlib.pyplot as plt
import numpy as np


def generate(report,verification,paper,table,estimate):
    conditions=report['conditions'];numbers=[]

    def numeric(name,value):
        for bound in ('mean','lower','upper'):
            numbers.append('\\newcommand{\\Response'+name+bound.capitalize()+'}{'+f'{value[bound]:.3f}'+'}')

    def point(axis,x,value,**style):
        axis.errorbar([x],[value['mean']],yerr=[[value['mean']-value['lower']],[value['upper']-value['mean']]],
                      capsize=3,markersize=4,**style)

    def save(fig,name):
        fig.tight_layout();fig.savefig(paper/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
        fig.savefig(paper/(name+'.png'),dpi=180);plt.close(fig)

    labels={'u3-N108-T300':'u3 / 108 / 300 K','u3-N108-T600':'u3 / 108 / 600 K','mishin-N864-T600':'Mishin / 864 / 600 K'}
    prefixes={'u3-N108-T300':'Cold','u3-N108-T600':'Warm','mishin-N864-T600':'Mishin'}
    quantities={'C11':'Longitudinal','C12':'Transverse','C44':'Shear','G_S':'Green'}
    symbols={'C11':r'$C_{11}$','C12':r'$C_{12}$','C44':r'$C_{44}$','G_S':r'$G_S$'}
    profile_labels={'long':'2 fs','fine':'1 fs','unstrained':'Unstrained / 2 fs'}
    profiles=[['State','Response','Engine','Profile','Estimate (GPa)']]
    controls=[['State','Response','Engine','1 fs - 2 fs','Late - early, 2 fs','Late - early, 1 fs']]
    gaps=[['State','Response','Native - source, 2 fs','Native - source, 1 fs']]
    windows=[['State','Response','Engine','Window shift, 2 fs','Window shift, 1 fs']]
    thermal=[['State','Engine','Profile','Internal T (K)','Pressure (GPa)','Variance ratio']]
    components=[['State','Affine term','Fluctuation term','Total, Cauchy','Total, Green']]
    method=[['State','Comparison','Difference (GPa)']]
    for row in conditions:
        name=row['condition']['name'];label=labels[name];prefix=prefixes[name]
        for engine,engine_tag in (('native','Native'),('lammps','Source')):
            engine_label='MatterWeave' if engine=='native' else 'LAMMPS'
            for quantity,response in row['engines'][engine].items():
                tag=quantities[quantity]
                for profile,profile_tag in (('long','Long'),('fine','Fine')):
                    result=response['profiles'][profile]
                    profiles.append([label,symbols[quantity],engine_label,profile_labels[profile],estimate(result['estimate'])])
                    numeric(prefix+tag+engine_tag+profile_tag,result['estimate'])
                    numeric(prefix+tag+engine_tag+profile_tag+'Half',result['half_difference'])
                    numeric(prefix+tag+engine_tag+profile_tag+'Window',result['window_shift'])
                numeric(prefix+tag+engine_tag+'Timestep',response['fine_minus_long'])
                controls.append([label,symbols[quantity],engine_label,estimate(response['fine_minus_long']),
                    estimate(response['profiles']['long']['half_difference']),estimate(response['profiles']['fine']['half_difference'])])
                windows.append([label,symbols[quantity],engine_label,*[estimate(response['profiles'][profile]['window_shift']) for profile in ('long','fine')]])
            for profile,result in row['thermal'][engine].items():
                thermal.append([label,engine_label,profile_labels[profile],estimate(result['internal_temperature'],3),
                    estimate(result['pressure'],6),estimate(result['kinetic_variance_ratio'],3)])
        for quantity in row['engine_differences']['long']:
            values=[row['engine_differences'][profile][quantity] for profile in ('long','fine')]
            gaps.append([label,symbols[quantity],*[estimate(v) for v in values]])
            for tag,value in zip(('Long','Fine'),values):numeric(prefix+quantities[quantity]+tag+'Gap',value)
        fluct=row['fluctuation']
        components.append([label,*[estimate(fluct[key]) for key in ('born','fluctuation','total','green_total')]])
        for key,tag in (('born','Affine'),('fluctuation','Fluctuation'),('total','Total'),('green_total','Green'),('half_difference','Half')):
            numeric(prefix+'Born'+tag,fluct[key])
        method.append([label,'Late - early',estimate(fluct['half_difference'])])
        method.append([label,'Mean-stress centering term',estimate(fluct['centering_term'])])
        if 'minus_strain' in fluct:
            for profile,tag in (('long','Long'),('fine','Fine')):
                method.append([label,'Fluctuation - '+profile_labels[profile]+' secant',estimate(fluct['minus_strain'][profile])])
                numeric(prefix+'BornMinus'+tag,fluct['minus_strain'][profile])
        else:
            previous=fluct['previous_strain_reference']
            method.append([label,'Fluctuation - earlier cold secant',estimate(previous['difference'])])
            numeric(prefix+'BornMinusPrevious',previous['difference'])
    for filename,columns,rows in (
            ('profiles','llllr',profiles),('controls','lllrrr',controls),('engine-gaps','llrr',gaps),('windows','lllrr',windows),
            ('thermal','lllrrr',thermal),('fluctuation','lrrrr',components),('method-checks','llr',method)):
        table('copper-response-'+filename+'.tex',columns,rows)
    endpoint=[['Universal-3 / 108 atoms','600 K minus 300 K (GPa)']]
    for key,label,tag in (('born','Affine term','Affine'),('fluctuation','Fluctuation term','Fluctuation'),
                          ('total','Cauchy total','Total'),('green_total','Local Green total','Green')):
        value=report['universal3_endpoint']['changes'][key]
        endpoint.append([label,estimate(value)]);numeric('Endpoint'+tag,value)
    table('copper-response-endpoint.tex','lr',endpoint)
    increments=[['Energy increment','Minimum shift (GPa)','Maximum shift (GPa)','Maximum absolute shift (GPa)']]
    increment_labels={'0.001':r'$10^{-3}$','0.0003':r'$3\times10^{-4}$','0.0001':r'$10^{-4}$',
                      '3e-05':r'$3\times10^{-5}$','1e-05':r'$10^{-5}$'}
    for h,value in verification['increment_sensitivity'].items():
        increments.append([increment_labels[h],*[f"{value[key]:.6f}" for key in ('minimum_GPa','maximum_GPa','maximum_absolute_GPa')]])
    table('copper-response-increments.tex','lrrr',increments)
    for name,value in (('InitialGateMaximum',verification['maximum_initial_state_difference']),
                       ('CurvatureGateMaximum',verification['maximum_source_curvature_difference_GPa'])):
        mantissa,exponent=f'{value:.2e}'.split('e')
        numbers.append('\\newcommand{\\Response'+name+'}{'+mantissa+r'\times10^{'+str(int(exponent))+'}}')
    (paper/'generated/copper-response-sampling-numbers.tex').write_text('\n'.join(numbers)+'\n',encoding='ascii')

    fig,axes=plt.subplots(2,2,figsize=(6.8,5.5))
    selected=[(conditions[0],'C11'),(conditions[0],'C12'),(conditions[1],'C44'),(conditions[2],'C44')]
    for axis,(row,quantity) in zip(axes.flat,selected):
        for engine,color,offset,marker in (('native','#2775a5',-.06,'o'),('lammps','#cc7434',.06,'s')):
            values=row['engines'][engine][quantity]
            point(axis,0+offset,values['fine_minus_long'],fmt=marker,color=color,label='MatterWeave' if engine=='native' else 'LAMMPS')
            for i,profile in enumerate(('long','fine'),1):point(axis,i+offset,values['profiles'][profile]['half_difference'],fmt=marker,color=color)
        axis.axhline(0,color='gray',lw=.8);axis.grid(alpha=.2)
        axis.set_xticks(range(3),['1 fs - 2 fs','Late - early\n2 fs','Late - early\n1 fs'],fontsize=7)
        axis.set_title(labels[row['condition']['name']]+' / '+symbols[quantity],fontsize=9);axis.set_ylabel('Difference (GPa)')
    axes[0,0].legend(fontsize=7)
    save(fig,'copper-response-sampling')

    fig,axes=plt.subplots(2,1,figsize=(6.8,5.7))
    for i,row in enumerate(conditions):
        fluct=row['fluctuation']
        for offset,key,color,label in ((-.16,'born','#2775a5','Affine simple-shear term'),
                                        (.16,'fluctuation','#cc7434','Stress-fluctuation term')):
            value=fluct[key]
            axes[0].bar(i+offset,value['mean'],width=.28,color=color,label=label if i==0 else None)
            point(axes[0],i+offset,value,fmt='none',color='black')
        point(axes[1],i-.13,fluct['total'],fmt='o',color='#117c78',label='Configurational estimate, 2 fs' if i==0 else None)
        if 'minus_strain' in fluct:
            for offset,profile,color,marker,label in ((0.,'long','#2775a5','^','Finite secant, 2 fs'),
                                                     (.13,'fine','#cc7434','s','Finite secant, 1 fs')):
                point(axes[1],i+offset,row['engines']['native']['C44']['profiles'][profile]['estimate'],
                    fmt=marker,color=color,label=label if i==1 else None)
        else:
            point(axes[1],i+.03,fluct['previous_strain_reference']['estimate'],fmt='v',mfc='white',color='#8359a0',label='Earlier cold secant, 2 fs')
    axes[0].axhline(0,color='gray',lw=.8);axes[0].set_ylabel('Component (GPa)')
    axes[1].set_ylabel('Cauchy shear response (GPa)')
    for axis in axes:
        axis.set_xticks(range(3),[label.replace(' / ','\n') for label in labels.values()],fontsize=8)
        axis.grid(axis='y',alpha=.2);axis.legend(fontsize=7,ncol=2)
    save(fig,'copper-response-fluctuation')
