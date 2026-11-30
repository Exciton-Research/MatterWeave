"""Source linear-force-shift imports, matched dynamics and analytic laws."""

import argparse
from dataclasses import replace
from decimal import Decimal, localcontext
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell, State, PeriodicImages, evaluate, read_lammps_data, NoseHoover, IsotropicNPT
from matterweave.array_md import periodic_md
from matterweave.native import split_potentials
from matterweave.runfile import read_run
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_linear_force_shift import model, write_data, run_spec, source_style, coefficients
from tests.test_mie import system
from tests.test_rebo_images import repeated


def compare(args, kind, bath, rule='geometric', weighted=False):
    name = kind+'-'+rule+'-'+bath+('-weighted' if weighted else '')
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    data=root/'coefficients.data';write_data(data,kind,override=weighted)
    s=system();params=run_spec(kind);commands=[]
    if kind=='lj':params['mix']=rule;commands.append('pair_modify mix '+rule)
    spec=dict(version=1,system=dict(file=data.name),potentials=[params],dt=.0005,steps=12)
    if weighted:
        data.write_text(data.read_text().replace('4 atoms\n','4 atoms\n3 bonds\n1 bond types\n')+
            '\nBonds\n\n1 1 1 2\n2 1 2 3\n3 1 3 4\n')
        spec['special_bonds']=dict(lj=[.2,.4,.6],bonds='system')
        commands += ['bond_style harmonic','bond_coeff 1 0 1']
    source=root/'run.json';source.write_text(json.dumps(spec,indent=2)+'\n');run=read_run(source)
    controls,fixes={},[]
    if bath=='nvt':
        controls['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        controls['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
               'fix_modify bath temp full press tensor']
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0005,12,data_file=data,
        pre_commands=(f'pair_style {source_style(kind)} 3.2',),fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj .2 .4 .6 coul 1 1 1' if weighted else 'special_bonds lj/coul 1 1 1')
    frames=list(periodic_md(run.state.positions,run.state.velocities,run.state.cell,masses=run.state.masses,
        types=run.state.types,dt=.0005,steps=12,pressure=True,**split_potentials(run.potentials),**controls))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    result=dict(case=name,frames=len(frames),exact_restart=True,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True)
    return result


def static_controls(args):
    records=[]
    for kind in ('lj','morse'):
        p=model(kind);cutoff=2.8 if kind=='lj' else 2.7
        pair='pair_coeff * * .4 .9' if kind=='lj' else 'pair_coeff * * .4 1.2 1.1'
        for i,r in enumerate((.9,1.2,2.,cutoff-1e-8,nextafter(cutoff,0.),cutoff)):
            name=kind+'-edge-'+str(i);root=args.out/name;root.mkdir(parents=True,exist_ok=True)
            s=State((0,1),(1.,)*2,((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,Cell((10.,)*3))
            rows,atoms=reference(root,args.lmp,s,{},[f'pair_style {source_style(kind)} {cutoff}',pair],.0005,0)
            a=evaluate(s,(p,),virial=True)
            errors=dict(energy=abs(a.energy-rows[0,1]),force=float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10]))))
            if max(errors.values())>3e-11:raise AssertionError((name,errors))
            records.append(dict(case=name,frames=1,radius=r,max_errors=errors))
        root=args.out/(kind+'-self-images');root.mkdir(parents=True,exist_ok=True)
        s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.3,)*3));big=repeated(s,(5,)*3)
        rows,atoms=reference(root,args.lmp,big,{},[f'pair_style {source_style(kind)} {cutoff}',pair],.0005,0)
        actual=evaluate(s,(PeriodicImages(p),),virial=True)
        errors=dict(energy=abs(actual.energy-rows[0,1]/125),
            force=float(np.max(abs(atoms[0][:,7:10].mean(axis=0)))),
            pressure=max(abs(v/s.cell.volume-w) for v,w in zip(actual.virial,rows[0,5:11])))
        if actual.forces!=((0.,)*3,) or max(errors.values())>3e-11:raise AssertionError((kind,errors))
        records.append(dict(case=kind+'-self-images',frames=1,source_particles=125,max_errors=errors))
    return records


def independent():
    records=[]
    for kind in ('lj','morse'):
        p=model(kind,override=True)
        for a,b,*values in coefficients(kind,override=True):
            cutoff=values[-1]
            for r in (.9,1.2,2.,cutoff-1e-4,nextafter(cutoff,0.),cutoff):
                with localcontext() as ctx:
                    ctx.prec=80
                    params=list(map(Decimal.from_float,map(float,values)))
                    def raw(radius):
                        if kind=='lj':
                            e,s,_=params;x=(s/radius)**6
                            return 4*e*x*(x-1),24*e*x*(2*x-1)/radius
                        e,alpha,r0,_=params;t=(-alpha*(radius-r0)).exp()
                        return e*(t*t-2*t),2*e*alpha*t*(t-1)
                    radius=Decimal.from_float(r);edge,edge_force=raw(params[-1]);energy,force=raw(radius)
                    expected=(float(energy-edge+(radius-params[-1])*edge_force),float(force-edge_force))
                state=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,types=(a,b))
                actual=evaluate(state,(p,));observed=(actual.energy,actual.forces[0][0])
                error=max(abs(v-w)/max(1.,abs(w)) for v,w in zip(observed,expected))
                if error>3e-14:raise AssertionError((kind,a,b,r,error))
                records.append(dict(family=kind,types=[a,b],radius=r,max_scaled_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for kind in ('lj','morse'):
        for bath in ('nve','nvt','npt'):
            for rule in ('geometric','arithmetic','sixthpower') if kind=='lj' else ('geometric',):
                records.append(compare(args,kind,bath,rule))
            records.append(compare(args,kind,bath,weighted=True))
    records.extend(static_controls(args))
    report=dict(python=platform.python_version(),numpy=np.__version__,
        lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,
        independent=independent(),exact_continuations=sum(r.get('exact_restart',False) for r in records))
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),
        exact_continuations=report['exact_continuations'])),flush=True)


if __name__=='__main__':main()
