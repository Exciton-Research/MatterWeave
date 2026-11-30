"""SPICA pairs/angles, unfolded paths, source scale audits and exact restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,erfc,exp,hypot,nextafter,pi,sin,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import SPICAAngles,SPICAPairs,Mie,Ewald,Cell,State,PeriodicImages,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.spica import POWERS,_repulsion
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference,write_data as molecular_data
from benchmarks.particle_expressions import continuation
from tests.test_spica import angle,pairs,write_data,decimal_repulsion
from tests.test_angle_extensions import system
from tests.test_mie import system as fluid
from tests.test_rebo_images import repeated


def erfc_difference(s,alpha=.7,cutoff=4.8):
    """Independent source polynomial minus exact-library real-space charge term."""
    energy=0.;forces=np.zeros((len(s.ids),3));virial=np.zeros(6)
    for i in range(len(s.ids)):
        for j in range(i+1,len(s.ids)):
            delta=np.array(s.displacement(i,j));r=float(np.linalg.norm(delta))
            if r>=cutoff:continue
            x=alpha*r;t=1/(1+.3275911*x);gaussian=exp(-x*x)
            approximate=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*gaussian
            difference=approximate-erfc(x);q=s.charges[i]*s.charges[j]
            energy+=q*difference/r
            force=q*(difference+(1.12837917-2/sqrt(pi))*x*gaussian)/r**2
            addition=force*delta/r;forces[i]+=addition;forces[j]-=addition
            virial+=np.array((delta[0]*addition[0],delta[1]*addition[1],delta[2]*addition[2],
                delta[0]*addition[1],delta[0]*addition[2],delta[1]*addition[2]))
    return energy,forces,virial


def compare(args,label,p,bath='static',theta=1.1,wound=False,sdk=False,supplied_state=None,charged=False):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    angular=isinstance(p,SPICAAngles);s=supplied_state if supplied_state is not None else system(theta) if angular else fluid()
    if charged:s=replace(s,charges=(.3,-.3,.3,-.3))
    if wound:
        s=replace(system(2.5),cell=Cell((4.,)*3),positions=((3.5,2.,2.),(2.,2.,2.),
            (2.+1.5*cos(2.5),2.+1.5*sin(2.5),2.)))
    data=None;style=('lj/sdk' if sdk else 'lj/spica')+('/coul/long' if charged else '');pre=[]
    if angular:
        data=root/'molecule.data';write_data(data,p,s)
        pre=['angle_style '+('sdk' if sdk else 'spica'),'bond_style harmonic']
        cutoff=2. if wound else 3.2
        commands=[f'pair_style {style} {cutoff}','pair_coeff * * lj12_6 0 1','bond_coeff 1 0 1']
        commands += [f'pair_coeff {a} {b} {kind} {e:.17g} {sigma:.17g}' for a,b,kind,e,sigma in p.pairs]
    else:
        commands=[f'pair_style {style} 3.2'+(' 4.8' if charged else '')]+[f'pair_coeff {a} {b} {kind} {e:.17g} {sigma:.17g} {cutoff:.17g}'
            for a,b,kind,e,sigma,cutoff in p.coefficients]
        commands+=['pair_modify shift '+('yes' if p.cutoff_mode!='none' else 'no')]
    if charged:commands+=['pair_modify table 0','kspace_style ewald 1e-12','kspace_modify gewald .7 kmax/ewald 12 12 12']
    controls,fixes={},[]
    if bath=='nvt':
        controls['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        controls['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,
        fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj/coul 0 0 0' if angular else 'special_bonds lj/coul 1 1 1')
    terms=(p,Ewald(alpha=.7,cutoff=4.8,kmax=12)) if charged else (p,)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=terms,dt=.0001,steps=steps,pressure=True,**controls))
    errors=np.zeros(7);corrections=[]
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        de,df,dw=erfc_difference(replace(s,positions=a[:,1:4],cell=cell)) if charged else (0.,0.,0.)
        if charged:corrections.append(dict(energy=de,max_force=float(np.max(abs(df))),virial=dw.tolist()))
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10]+df)),abs(f.potential_energy-t[1]+de),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.array(f.pressure_tensor)-t[5:11]+dw/cell.volume)),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>5e-10:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    if charged:(root/'erfc-corrections.json').write_text(json.dumps(corrections)+'\n')
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    if supplied_state is not None:
        result.update(native_energy=frames[0].potential_energy,raw_source_energy=float(rows[0,1]),
            native_endpoint_force=float(frames[0].forces[2,1]),raw_source_endpoint_force=float(atoms[0][2,8]))
    if charged:result['source_erfc_correction']=dict(max_energy=max(abs(x['energy']) for x in corrections),max_force=max(x['max_force'] for x in corrections))
    print(json.dumps(result),flush=True);return result


def pair_edges(args):
    records=[]
    for kind in POWERS:
        p=SPICAPairs(((1,1,kind,.1,.9,2.8),));rmin=angle(kind)._terms[0].pairs[1,1][3]*.9/1.2
        for i,r in enumerate((.72,.9,rmin-1e-8,rmin,nextafter(2.8,0.),2.8)):
            root=args.out/(kind+'-pair-edge-'+str(i));root.mkdir(parents=True,exist_ok=True)
            s=State((0,1),(1.,)*2,((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3))
            rows,atoms=reference(root,args.lmp,s,{},['pair_style lj/spica 2.8',f'pair_coeff * * {kind} .1 .9'],.0001,0)
            a=evaluate(s,(p,));errors=dict(energy=abs(a.energy-rows[0,1]),force=float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10]))))
            if max(errors.values())>5e-11:raise AssertionError((kind,r,errors))
            records.append(dict(case=kind+'-pair-edge-'+str(i),frames=1,max_errors=errors))
        root=args.out/(kind+'-pair-images');root.mkdir(parents=True,exist_ok=True)
        s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.3,)*3));big=repeated(s,(5,)*3)
        rows,atoms=reference(root,args.lmp,big,{},['pair_style lj/spica 2.8',f'pair_coeff * * {kind} .1 .9'],.0001,0)
        a=evaluate(s,(PeriodicImages(p),),virial=True)
        errors=dict(energy=abs(a.energy-rows[0,1]/125),force=float(np.max(abs(atoms[0][:,7:10].mean(axis=0)))),
            pressure=max(abs(v/s.cell.volume-w) for v,w in zip(a.virial,rows[0,5:11])))
        if a.forces!=((0.,)*3,) or max(errors.values())>5e-11:raise AssertionError((kind,errors))
        records.append(dict(case=kind+'-pair-images',frames=1,source_particles=125,max_errors=errors))
    return records


def wound_image_audit(args):
    root=args.out/'audit-long-pair-images';root.mkdir(parents=True,exist_ok=True)
    s=replace(system(2.5),cell=Cell((4.,)*3),positions=((3.5,2.,2.),(2.,2.,2.),
        (2.+1.5*cos(2.5),2.+1.5*sin(2.5),2.)))
    p=replace(angle(),pairs=((1,1,'lj12_6',.1,1.6),));data=root/'molecule.data';write_data(data,p,s)
    rows,atoms=reference(root,args.lmp,s,{},['pair_style lj/spica 3.2','pair_coeff * * lj12_6 0 1',
        'pair_coeff 1 1 lj12_6 .1 1.6','bond_coeff 1 0 1'],.0001,0,data_file=data,
        pre_commands=('angle_style spica','bond_style harmonic'),special='special_bonds lj/coul 0 0 0')
    angular=evaluate(s,(p,),virial=True)
    endpoints=State((0,2),(1.,)*2,(s.positions[0],s.positions[2]),((0.,)*3,)*2)
    extra=evaluate(endpoints,(Mie(.1,1.6,12.,6.,3.2),),virial=True)
    force=np.array(angular.forces);force[0]+=extra.forces[0];force[2]+=extra.forces[1]
    error=max(abs(angular.energy+extra.energy-rows[0,1]),float(np.max(abs(force-atoms[0][:,7:10]))))
    if error>3e-12:raise AssertionError(('unexcluded long source pair image',error))
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    return dict(case='long-pair-image',native_angle_energy=angular.energy,
        independent_extra_pair_energy=extra.energy,raw_source_energy=float(rows[0,1]),max_decomposition_error=error)


def reciprocal_audit(args):
    root=args.out/'audit-reciprocal-cutoff';root.mkdir(parents=True,exist_ok=True)
    p=pairs();s=replace(fluid(),charges=(.3,-.3,.3,-.3))
    commands=['pair_style lj/spica/coul/long 3.2 4.8']+[f'pair_coeff {a} {b} {kind} {e:.17g} {sigma:.17g} {cutoff:.17g}'
        for a,b,kind,e,sigma,cutoff in p.coefficients]
    commands+=['pair_modify table 0','kspace_style ewald 1e-12','kspace_modify gewald .7 kmax/ewald 5 5 5']
    rows,atoms=reference(root,args.lmp,s,{},commands,.0001,0)
    a=evaluate(s,(p,Ewald(alpha=.7,cutoff=4.8,kmax=5)));q=np.array(s.charges);x=np.array(s.positions)
    missing_energy=0.;missing_force=np.zeros_like(x);modes=0
    for indices in product(range(-5,6),repeat=3):
        if next((i for i in indices if i),0)<=0 or sum(i*i for i in indices)<=25:continue
        k=np.array(s.cell.reciprocal(indices));square=float(k@k);phase=x@k
        real=float(q@np.cos(phase));imag=float(q@np.sin(phase))
        coefficient=4*pi/s.cell.volume*exp(-square/(4*.7**2))/square
        missing_energy+=coefficient*(real*real+imag*imag)
        missing_force+=2*coefficient*q[:,None]*(real*np.sin(phase)-imag*np.cos(phase))[:,None]*k[None,:]
        modes+=1
    de,df,_=erfc_difference(s)
    error=max(abs(a.energy-rows[0,1]-missing_energy+de),float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10]-missing_force+df))))
    if error>3e-12:raise AssertionError(('independent reciprocal cube/sphere audit',error))
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    return dict(case='reciprocal-cutoff',extra_half_cube_modes=modes,independent_missing_energy=missing_energy,
        raw_energy_difference=a.energy-float(rows[0,1]),max_analytic_decomposition_error=error)


def audits(args):
    records=[];source_values=[]
    for scale in (.3,1.):
        p=angle(scale=scale);root=args.out/('audit-scale-'+str(scale));root.mkdir(parents=True,exist_ok=True)
        s=system();data=root/'molecule.data';write_data(data,p,s)
        rows,atoms=reference(root,args.lmp,s,{},['pair_style lj/spica 3.2','pair_coeff * * lj12_6 0 1',
            'pair_coeff 1 1 lj12_6 .1 1.2','bond_coeff 1 0 1'],.0001,0,data_file=data,
            pre_commands=('angle_style spica','bond_style harmonic'),special='special_bonds lj/coul 0 0 0')
        source_values.append((float(rows[0,1]),atoms[0][:,7:10]));a=evaluate(s,(p,))
        records.append(dict(case='fractional-scale',scale=scale,raw_source_energy=float(rows[0,1]),native_energy=a.energy,
            raw_source_force_error=float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10])))))
    if source_values[0][0]!=source_values[1][0] or not np.array_equal(source_values[0][1],source_values[1][1]):
        raise AssertionError('source scale omission not reproduced')
    root=args.out/'audit-mixed-zero-scale';root.mkdir(parents=True,exist_ok=True)
    s=State(range(4),(1.,2.,1.,2.),((3.1,2.,2.),(2.,2.,2.),(2.8,2.8,2.),(3.8,2.7,2.)),((0.,)*3,)*4,Cell((10.,)*3),types=(1,2,1,2))
    p=SPICAAngles(((0,1,2,1),(1,2,3,2)),((1,.4,.8,0.),(2,.4,.8,1.)),
        ((1,1,'lj12_6',.1,1.2),(2,2,'lj12_6',.1,1.2)))
    data=root/'molecule.data';molecular_data(data,s,{'bonds':((0,1,1),(1,2,1),(2,3,1)),'angles':((0,1,2,1),(1,2,3,2))})
    text=data.read_text();start=text.index('\nAtoms')
    data.write_text(text[:start]+'\nAngle Coeffs # spica\n\n1 .4 '+format(.8*180/pi,'.17g')+' 0\n2 .4 '+format(.8*180/pi,'.17g')+' 1\n'+text[start:])
    rows,atoms=reference(root,args.lmp,s,{},['pair_style lj/spica 3.2','pair_coeff * * lj12_6 .1 1.2','bond_coeff 1 0 1'],.0001,0,
        data_file=data,pre_commands=('angle_style spica','bond_style harmonic'),special='special_bonds lj/coul 0 0 0')
    a=evaluate(s,(p,));distance=hypot(*(x-y for x,y in zip(s.positions[0],s.positions[2])))
    expected=decimal_repulsion(p._terms[0].pairs[1,1],distance)[0]
    error=abs(rows[0,1]-a.energy-expected)
    if error>3e-12:raise AssertionError(('mixed source scale omission',error))
    records.append(dict(case='mixed-zero-scale',raw_source_energy=float(rows[0,1]),native_energy=a.energy,
        source_extra_repulsion=expected,analytic_energy_bias_error=float(error)))
    records.append(wound_image_audit(args))
    records.append(reciprocal_audit(args))
    return records


def independent():
    records=[]
    for kind in POWERS:
        params=angle(kind)._terms[0].pairs[1,1];cutoff=params[3]
        for r in (.8*cutoff,.95*cutoff,cutoff-1e-8,nextafter(cutoff,0.)):
            actual=_repulsion(params,r);expected=decimal_repulsion(params,r)
            error=max(abs(a/b-1.) for a,b in zip(actual,expected))
            if error>3e-14:raise AssertionError((kind,r,error))
            records.append(dict(kind=kind,radius=r,energy=actual[0],force=actual[1],max_relative_error=error))
    return records


def native_controls(args):
    rows=[];refinement=[]
    for label,p,s in (('angles',angle(),system()),('pairs',pairs(),fluid())):
        n=len(s.ids)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*n)),
                ('body',dict(semiaxes=((.2,.3,.4),)*n,angular_momenta=((.01,.02,.03),)*n))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0001,steps=8,pressure=True,**params,**control))
                name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames)
                rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.0004,.0002,.0001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.01/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError((label,'NVE refinement',drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for kind in POWERS:
        for scale in (0.,1.):
            p=angle(kind,scale);label='angle-'+kind+'-scale-'+str(scale)
            for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
            for i,theta in enumerate((.8,1.1,1.4,2.)):
                rows.append(compare(args,label+'-scan-'+str(i),p,theta=theta))
    for kind in (*POWERS,None):
        for bath in ('nve','nvt','npt'):rows.append(compare(args,'pair-'+(kind or 'mixed'),pairs(kind),bath))
    for bath in ('nve','nvt','npt'):rows.append(compare(args,'pair-charged-mixed',pairs(),bath,charged=True))
    rows.extend(pair_edges(args))
    for kind in POWERS:
        p=replace(angle(kind),coefficients=((1,0.,.8,1.),));minimum=p._terms[0].pairs[1,1][3]
        for i,r in enumerate((minimum-1e-8,nextafter(minimum,0.),minimum,nextafter(minimum,float('inf')),minimum+1e-8)):
            s=State((0,1,2),(1.,2.,1.),((1.,0.,0.),(0.,)*3,(1.,r,0.)),((0.,)*3,)*3,Cell((10.,)*3),types=(1,2,1))
            rows.append(compare(args,'angle-'+kind+'-minimum-'+str(i),p,supplied_state=s))
    rows.append(compare(args,'angle-wound-path',replace(angle(),pairs=((1,1,'lj12_6',.1,1.6),)),wound=True))
    rows.append(compare(args,'angle-sdk-alias',angle(),sdk=True))
    numerical=audits(args);native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,
        lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),
        numerical_audits=numerical,native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r.get('exact_restart',False) for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),
        exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
