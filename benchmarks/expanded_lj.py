"""Expanded LJ source controls with explicit energy-offset and Coulomb audits."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (ExpandedLennardJones,ExpandedLennardJonesMixture,Ewald,SpecialBonds,PeriodicImages,
    State,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_expanded_lj import model,write_data
from tests.test_mie import system


def offset_bias(s,p):
    """Independent difference between native and plain-source energy shifts."""
    total=0.
    for i in range(len(s.ids)):
        for j in range(i+1,len(s.ids)):
            child=p._table._parameters[s.types[i],s.types[j]] if isinstance(p,ExpandedLennardJonesMixture) else p
            distance=sum(v*v for v in s.displacement(i,j))**.5
            if distance>=child.cutoff:continue
            def energy(h):
                x=child.sigma/h;return 4*child.epsilon*(x**12-x**6)
            weight=1.
            if p.special_bonds is not None:
                frontier={s.ids[i]};seen=set(frontier)
                for candidate in p.special_bonds.lj:
                    frontier={b for a,b in (*p.special_bonds.bonds,*(tuple(reversed(edge)) for edge in p.special_bonds.bonds))
                        if a in frontier}-seen
                    if s.ids[j] in frontier:weight=candidate;break
                    seen.update(frontier)
            total+=weight*(energy(child.cutoff)-energy(child.core_cutoff))
    return total


def erfc_error(s):
    """Independent source minus mathematical real-space Ewald kernel."""
    energy=0.;forces=np.zeros((len(s.ids),3));tensor=np.zeros((3,3))
    for i in range(len(s.ids)):
        for j in range(i+1,len(s.ids)):
            delta=np.asarray(s.displacement(i,j));r=float(np.linalg.norm(delta))
            if r>=3.5:continue
            x=.5*r;t=1./(1.+.3275911*x);exponential=exp(-x*x)
            approximate=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exponential
            difference=approximate-erfc(x);q=s.charges[i]*s.charges[j];energy+=q*difference/r
            radial=q*(difference+(1.12837917-2/sqrt(pi))*x*exponential)/r**2
            addition=radial*delta/r;forces[i]+=addition;forces[j]-=addition;tensor+=np.outer(delta,addition)
    return energy,forces,np.asarray([tensor[a,b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])


def compare(args,rule,mode,override,bath,delta=None,charged=False,crossing=False):
    name=f'{rule}-{mode}-override-{override}-{bath}'+('' if delta is None else f'-uniform-{delta}')
    if charged:name+='-coul-long'
    if crossing:name+='-crossing'
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    p=model(rule,mode,override)
    if delta is not None:
        child=ExpandedLennardJones(.4,.9,delta,2.7,cutoff_mode=mode)
        table=ExpandedLennardJonesMixture(((1,1,.4,.9,delta,2.7),(2,2,.4,.9,delta,2.7)),mix=rule,cutoff_mode=mode)
        p=child
    else:table=p
    if charged:s=replace(s,charges=(.7,-.4,.3,-.6))
    special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6),coul=(.8,.7,.5)) if delta is None else None
    if special is not None:p=replace(p,special_bonds=special)
    data=root/'expanded.data';commands=[f'pair_modify mix {rule} shift '+('yes' if mode=='energy_shift' else 'no')]
    style='lj/expand/coul/long' if charged else 'lj/expand'
    if crossing:
        s=State((0,1),(1.,)*2,((1.,2.,3.),(1.+p.cutoff-.001,2.,3.)),((-.1,0.,0.),(.1,0.,0.)),Cell((10.,)*3))
        data=None;pre=();commands=[f'pair_style lj/expand {p.core_cutoff}',
            f'pair_coeff * * {p.epsilon} {p.sigma} {p.delta}',*commands]
    else:
        write_data(data,table,diagonal=not override,state=s)
        if charged:data.write_text(data.read_text().replace('# lj/expand','# lj/expand/coul/long'))
        pre=(f'pair_style {style} 3.2'+(' 3.5' if charged else ''),)
    if special is not None:
        data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
            '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
        commands+=['bond_style harmonic','bond_coeff 1 0 1']
    terms=(p,)
    if charged:
        terms+=(Ewald(cutoff=3.5,alpha=.5,kmax=10,special_bonds=special),)
        commands+=['pair_modify table 0','kspace_style ewald 1e-12','kspace_modify gewald .5 kmax/ewald 10 10 10']
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt,steps=(.001,16) if crossing else (.0005,12)
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,dt,steps,data_file=data,pre_commands=pre,
        fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj .2 .4 .6 coul .8 .7 .5' if special is not None else 'special_bonds lj/coul 1 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,
        dt=dt,steps=steps,pressure=True,**options));errors=np.zeros(7);raw_energy=0.;biases=[]
    same=np.zeros(3);approximation=np.zeros(3)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        source_state=replace(s,positions=a[:,1:4],velocities=a[:,4:7],cell=cell)
        bias=offset_bias(source_state,p) if mode=='energy_shift' and not charged else 0.;biases.append(bias)
        if charged:
            energy_error,force_error,virial_error=erfc_error(source_state);bias=-energy_error;biases[-1]=bias
            measured=evaluate(source_state,terms,virial=True)
            kinetic=np.asarray([sum(m*v[i]*v[j] for m,v in zip(s.masses,source_state.velocities))
                for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
            same=np.maximum(same,[abs(measured.energy-(t[1]+bias)),
                np.max(abs(np.asarray(measured.forces)-(a[:,7:10]-force_error))),
                np.max(abs(np.asarray(measured.virial)-(t[5:11]*cell.volume-kinetic-virial_error)))])
            approximation=np.maximum(approximation,[abs(energy_error),np.max(abs(force_error)),np.max(abs(virial_error/cell.volume))])
        raw_energy=max(raw_energy,abs(f.potential_energy-t[1]))
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-(t[1]+bias)),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if charged:
        if (max(same)>3e-12 or max(errors[[0,1,3,4,6]])>1e-9 or
                errors[2]>approximation[1]+1e-9 or errors[5]>approximation[2]+1e-11):
            raise AssertionError((name,errors,same,approximation))
    elif max(errors)>3e-11:raise AssertionError((name,errors))
    if crossing and not (frames[0].potential_energy!=0. and frames[-1].potential_energy==0.):raise AssertionError('expanded LJ crossing absent')
    continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=True,raw_energy_max_error=raw_energy,source_energy_corrections=biases,
        max_errors=dict(zip(('position','velocity','force','corrected_energy','kinetic','pressure','cell'),map(float,errors))))
    if charged:
        result.update(same_coordinate_corrected_errors=dict(zip(('energy','force','virial'),map(float,same))),
            independently_predicted_erfc_errors=dict(zip(('energy','force','pressure'),map(float,approximation))))
    print(json.dumps(result),flush=True);return result


def images(args):
    root=args.out/'primitive-images';root.mkdir(parents=True,exist_ok=True)
    x=[tuple(v+2*d for v,d in zip((.2,.3,.4),shift)) for shift in product(range(4),repeat=3)]
    s=State(range(64),(1.,)*64,x,((0.,)*3,)*64,Cell((8.,)*3))
    rows,atoms=reference(root,args.lmp,s,{},['pair_style lj/expand 2.5','pair_coeff * * .4 .8 .2'],.0005,0)
    one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
    actual=evaluate(one,(PeriodicImages(ExpandedLennardJones(.4,.8,.2,2.5)),),virial=True)
    errors=dict(energy=abs(actual.energy-rows[0,1]/64),force=float(np.max(abs(atoms[0][:,7:10]))),
        pressure=max(abs(v/8-w) for v,w in zip(actual.virial,rows[0,5:11])))
    if max(errors.values())>2e-14:raise AssertionError(('expanded LJ primitive',errors))
    result=dict(case='primitive-images',frames=1,source_particles=64,max_errors=errors);print(json.dumps(result),flush=True);return result


def native_runs(args):
    s=system();records=[];refinement=[]
    for name,p in (('uniform',ExpandedLennardJones(.4,.9,.1,3.2,cutoff_mode='force_shift')),('typed',model(mode='force_shift'))):
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                case=f'ensemble-{name}-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('expanded LJ refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def independent():
    rows=[]
    for delta,mode in product((-.2,0.,.25),('none','energy_shift','force_shift')):
        p=ExpandedLennardJones(.4,.8,delta,2.7,cutoff_mode=mode)
        a,b=1.1,2.
        def force(r):
            h=r-delta;x=.8/h;value=9.6/h*(2*x**12-x**6)
            if mode=='force_shift':
                h=p.core_cutoff;x=.8/h;value-=9.6/h*(2*x**12-x**6)
            return value
        works=[]
        for n in (4096,8192,16384):
            step=(b-a)/n
            works.append(step/3*sum((1 if i in (0,n) else 4 if i%2 else 2)*force(a+i*step) for i in range(n+1)))
        energies=[]
        for r in (a,b):
            state=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2);energies.append(evaluate(state,(p,)).energy)
        work=works[-1];error=abs(energies[0]-energies[1]-work)
        if error>2e-13:raise AssertionError(('expanded LJ independent work',delta,mode,error))
        rows.append(dict(delta=delta,mode=mode,energy_difference=energies[0]-energies[1],integrated_force=work,
            quadrature_intervals=(4096,8192,16384),quadrature_values=works,max_error=error))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[compare(args,rule,mode,override,bath) for rule,mode,override,bath in
        product(('geometric','arithmetic','sixthpower'),('none','energy_shift'),(False,True),('nve','nvt','npt'))]
    rows += [compare(args,'geometric',mode,False,bath,delta) for mode,bath,delta in
        product(('none','energy_shift'),('nve','nvt','npt'),(-.2,0.,.2))]
    rows += [compare(args,'arithmetic','energy_shift',True,bath,charged=True) for bath in ('nve','nvt','npt')]
    rows += [compare(args,'geometric','energy_shift',False,bath,.2,crossing=True) for bath in ('nve','nvt','npt')]
    rows.append(images(args));ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
