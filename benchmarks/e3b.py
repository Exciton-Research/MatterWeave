"""Reproducible E3B water corrections, source comparisons and analytic checks."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import fsum
from pathlib import Path
import platform

import numpy as np

from matterweave import E3B,Cell,State,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_e3b import system,model,oracle


def commands(p,preset=None):
    prefix=['pair_style hybrid/overlay zero '+str(max(p.cutoff2,p.cutoff3))+' e3b 1','pair_coeff * * zero']
    if preset is not None:return prefix+[f'pair_coeff * * e3b preset {preset} neigh 1000']
    names=dict(ea='Ea',eb='Eb',ec='Ec',e2='E2',k3='K3',k2='K2',switch='Rs',cutoff3='Rc3',cutoff2='Rc2')
    return prefix+['pair_coeff * * e3b '+' '.join(f'{label} {getattr(p,key):.17g}' for key,label in names.items())+' bondL .5 neigh 1000']


def compare(args,label,s,p,bath='static',units='lj',preset=None,energy_scale=1.,length_scale=1.):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);options={};fixes=[]
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    # Cover the O-O reach needed by dangling hydrogens. The range audit below
    # deliberately uses the source's smaller default skin instead.
    fixes.append(f'neighbor {1.1*length_scale:.17g} bin')
    steps=0 if bath=='static' else 12
    post=['compute pieces all pair e3b','thermo_style custom step c_pieces[1] c_pieces[2] c_pieces[3] c_pieces[4]','run 0','print "$(c_pieces[1]:%.17g) $(c_pieces[2]:%.17g) $(c_pieces[3]:%.17g) $(c_pieces[4]:%.17g)" file components.txt'] if steps==0 else []
    thermo,atoms,cells=reference(root,args.lmp,s,{},commands(p,preset),.0001,steps,fixes=fixes,units=units,record_cells=True,independent_thermo=True,post_commands=post)
    if units=='lj':
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
        for f,row,a,cell in zip(frames,thermo,atoms,cells):
            geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
        if max(errors)>2e-10:raise AssertionError((label,bath,errors))
        if steps:continuation(root/'restart.npz',frames)
        record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    else:
        a=evaluate(s,(p,),virial=True);pressure_factor={'real':68568.415,'metal':1602176.5,'si':1.,'cgs':1.}[units]
        errors=[abs(a.energy-thermo[0,1])/energy_scale,np.max(abs(np.array(a.forces)-atoms[0][:,7:10]))*length_scale/energy_scale,np.max(abs(np.array(a.virial)*pressure_factor/s.cell.volume-thermo[0,5:11]))*s.cell.volume/(energy_scale*pressure_factor)]
        if max(errors)>3e-11:raise AssertionError((label,errors))
        record=dict(case=root.name,frames=1,exact_restart=False,units=units,scaled_energy_force_virial_errors=list(map(float,errors)))
    if post:
        actual=list(p.components(s).values());source=np.loadtxt(root/'components.txt');error=np.max(abs(np.array(actual)-source))/energy_scale
        if error>2e-11:raise AssertionError(('components',label,error))
        record['components']=dict(native=actual,source=source.tolist(),scaled_error=float(error))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');print(json.dumps(record),flush=True);return record


def independent():
    rows=[]
    for count,k3,switch in product((2,3,4),(.0,.5,1.2,20.),(0.,1.,2.7,3.5)):
        p=model(count,k3=k3,switch=switch);s=system(count);expected=oracle(p,s);actual=tuple(p.components(s).values());error=max(abs(x-y)/max(1.,abs(y)) for x,y in zip(actual,expected))
        if error>5e-15:raise AssertionError(('independent stars',count,k3,switch,error))
        rows.append(dict(waters=count,k3=k3,switch=switch,components=actual,max_scaled_error=error))
    p=model(e2=0.,ea=1e300,eb=0.,ec=0.,k3=250.);expected=oracle(p,system())[1];a=evaluate(system(),(p,));error=abs(a.energy/expected-1)
    if error>3e-13:raise AssertionError(('underflow-rescued product',error))
    rows.append(dict(case='underflow-rescued-product',energy=a.energy,expected=expected,relative_error=error));return rows


def ensembles(args):
    s=replace(system(),cell=Cell((10.,)*3));p=model();rows=[]
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*9)),('body',dict(semiaxes=((.2,.3,.4),)*9,angular_momenta=((.01,.02,.03),)*9))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
    drifts=[]
    for dt in (.008,.004,.002):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',drifts,ratios))
    return rows,dict(max_energy_drifts=drifts,ratios=ratios)


def range_audit(args):
    root=args.out/'audit-dangling-hydrogen';root.mkdir(parents=True,exist_ok=True)
    positions=((2.,2.,2.),(2.9,2.,2.),(2.,2.9,2.),(7.6,2.,2.),(6.7,2.,2.),(7.6,2.9,2.),(4.8,4.,2.),(4.8,3.1,2.),(5.7,4.,2.))
    s=replace(system(),positions=positions,velocities=((0.,)*3,)*9,cell=Cell((16.,)*3));p=model(e2=0.,k3=1.907,switch=5.,cutoff3=5.2,cutoff2=5.2)
    source_commands=commands(p);source_commands[-1]=source_commands[-1].replace('bondL .5','bondL 1.')
    thermo,atoms=reference(root,args.lmp,s,{},source_commands,.0001,0);a=evaluate(s,(p,),virial=True)
    # An independent high-precision quadratic sum with the omitted long O-O
    # legs removed predicts the finite source neighbor-list result.
    screened=replace(s,positions=positions)
    from decimal import Decimal,localcontext
    with localcontext() as ctx:
        ctx.prec=100;f={};accept=[Decimal(0)]*3;donate=[[Decimal(0),Decimal(0)] for _ in range(3)];parts=[Decimal(0)]*3
        for i,j,h in product(range(3),range(3),range(2)):
            if i==j:continue
            oo=sum(Decimal(v)**2 for v in screened.displacement(3*i,3*j)).sqrt();r=sum(Decimal(v)**2 for v in screened.displacement(3*i,3*j+h+1)).sqrt();v=Decimal(0)
            if oo<Decimal('5.5') and r<Decimal(p.cutoff3):
                u=(Decimal(p.cutoff3)-r)/(Decimal(p.cutoff3)-Decimal(p.switch)) if r>p.switch else Decimal(1);v=(-Decimal(p.k3)*r).exp()*u*u*(3-2*u)
            f[i,j,h]=v;accept[i]+=v;donate[j][h]+=v
        for (i,j,h),v in f.items():
            parts[0]+=Decimal(p.ea)*v*(donate[j][1-h]-f[i,j,1-h])/2
            parts[1]+=Decimal(p.eb)*v*(accept[j]+sum(donate[i])-2*(f[j,i,0]+f[j,i,1]))/2
            parts[2]+=Decimal(p.ec)*v*(accept[i]-f[i,j,0]-f[i,j,1])/2
        prediction=float(sum(parts))
    residual=abs(prediction-thermo[0,1])
    if residual>3e-18 or abs(a.energy-thermo[0,1])<1e-8:raise AssertionError(('dangling hydrogen range',prediction,thermo[0,1],a.energy))
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n')
    return dict(case='dangling-hydrogen',oxygen_distance=5.6,source_neighbor_reach=5.5,source_energy=float(thermo[0,1]),native_energy=a.energy,independent_screened_energy=prediction,residual=residual,max_force_difference=float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10]))))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for count,component,bath in product((2,3,4),('e2','ea','eb','ec','combined'),('static','nve','nvt','npt')):
        params={} if component=='combined' else {name:0. for name in ('e2','ea','eb','ec') if name!=component};p=model(count,**params);rows.append(compare(args,f'cluster-{count}-{component}',system(count),p,bath))
    for switch in (.2,1.,3.5):rows.append(compare(args,'switch-'+str(switch),system(4),model(4,switch=switch)))
    for tilt in (False,True):
        s=replace(system(1),cell=Cell((1.73,)*3,(.2,.1,.15) if tilt else (0.,)*3),positions=((.2,.3,.4),(.5,.4,.6),(.5,0.,.5)))
        for bath in ('static','nve','nvt','npt'):rows.append(compare(args,'primitive-'+str(tilt),s,model(1,images=True),bath))
    for preset,units in product((2011,2015),('real','metal','si','cgs')):
        energy,length={'real':(1/4.184,1.),'metal':(.103653271,1.),'si':(1.660578e-21,1e-10),'cgs':(1.660578e-14,1e-8)}[units];s=system();s=replace(s,positions=tuple(tuple(v*length for v in row) for row in s.positions),velocities=((0.,)*3,)*9,cell=Cell((14*length,)*3));p=E3B.from_preset(model().waters,preset,units);rows.append(compare(args,f'preset-{preset}-{units}',s,p,units=units,preset=preset,energy_scale=energy,length_scale=length))
    native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,independent=independent(),source_audits=[range_audit(args)],native_ensembles=native,refinement=refinement,exact_continuations=sum(row['exact_restart'] for row in rows)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(row['frames'] for row in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
