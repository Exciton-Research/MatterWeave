"""SNAP file models, source trajectories, analytic density and source audits."""

import argparse
from dataclasses import replace
from itertools import product
import hashlib
import json
from math import cos,fsum,hypot,isfinite,nextafter,pi,sin
from pathlib import Path
import platform

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from matterweave import SNAP,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_snap import model,system,write_model,uniform_oracle,symmetric_representation


def write_data(path,p,s):
    count=max(p._labels);masses={t:m for t,m in zip(s.types,s.masses)};xy,xz,yz=s.cell.tilts
    lines=['SNAP matched atomic state','',f'{len(s.ids)} atoms',f'{count} atom types','']
    lines += [f'0 {length} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    lines += [f'{xy} {xz} {yz} xy xz yz','','Masses','']+[f'{t} {masses.get(t,1.)}' for t in range(1,count+1)]
    lines += ['','Atoms # atomic','']+[' '.join(map(str,(i+1,t,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions))]
    lines += ['','Velocities','']+[' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities)]
    path.write_text('\n'.join(lines)+'\n')


def source(args,label,p,s,published=None,fixes=(),steps=0,units='lj'):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);coeff=root/'model.snapcoeff';params=root/'model.snapparam';data=root/'atoms.data'
    if published:
        for origin,target in zip(published,(coeff,params)):
            lines=[]
            for line in origin.read_text().splitlines():
                body,marker,comment=line.partition('#');body.encode('ascii');lines.append(body+marker+comment.encode('ascii','backslashreplace').decode('ascii'))
            target.write_text('\n'.join(lines)+'\n')
    else:write_model(coeff,params,p)
    write_data(data,p,s);mapping=[p._labels[t] or 'NULL' for t in range(1,max(p._labels)+1)]
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style snap','pair_coeff * * '+coeff.name+' '+params.name+' '+' '.join(mapping)],.0001,steps,fixes=fixes,units=units,data_file=data,atom_style='atomic',record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in rows])+'\n')
    return root,rows,atoms,cells


def compare(args,label,p,s=None,bath='static',published=None):
    s=system() if s is None else s;p=symmetric_representation(p);fixes=[];options={}
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        s=replace(s,cell=Cell(s.cell.lengths));options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 8;root,rows,atoms,cells=source(args,label+'-'+bath,p,s,published,fixes,steps,'metal' if published else 'lj')
    if published:
        a=evaluate(s,(p,),virial=True);errors=[abs(a.energy-rows[0,1]),np.max(abs(np.array(a.forces)-atoms[0][:,7:10])),np.max(abs(np.array(a.virial)-rows[0,5:11]*s.cell.volume/1602176.5))]
        if not np.all(np.isfinite(errors)) or max(errors)>1e-8:raise AssertionError((label,errors))
        record=dict(case=root.name,frames=1,exact_restart=False,energy_force_virial_errors=list(map(float,errors)),file_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in published])
    else:
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
        for f,row,atoms_row,cell in zip(frames,rows,atoms,cells):
            geometry=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-atoms_row[:,1:4])),np.max(abs(f.velocities-atoms_row[:,4:7])),np.max(abs(f.forces-atoms_row[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
        if not np.all(np.isfinite(errors)) or max(errors)>3e-10:raise AssertionError((label,bath,errors))
        if steps:continuation(root/'restart.npz',frames)
        record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))),chemical_coefficient_projection=bool(p.chemflag))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=system()
    for chemical,quadratic,zero,normalize,self_all in product((False,True),repeat=5):
        p=model(chemical,quadratic,rfac0=0.,switchflag=0,bzeroflag=int(zero),bnormflag=int(normalize),wselfallflag=int(self_all));rows,energies=uniform_oracle(p,s);a=evaluate(s,(p,));error=max(abs(a.energy-fsum(energies)),np.max(abs(np.array(p.bispectrum(s))-rows)))
        if error>8e-14 or a.forces!=((0.,)*3,)*4:raise AssertionError(('100-digit density law',error))
        records.append(dict(case='uniform-density',chemical=chemical,quadratic=quadratic,subtract_self=zero,normalized=normalize,self_all=self_all,max_error=float(error)))
    # The lowest two angular components have closed two-site polynomials.
    for r,zero,normalize in product((.1,.5,1.,1.7,2.5,2.99),(False,True),(False,True)):
        p=SNAP((('A',1.5,1.),),(('A',(.01,.07,.1)),),twojmax=1,rfac0=.8,bzeroflag=int(zero),bnormflag=int(normalize));s=two_sites(r);a=evaluate(s,(p,),virial=True)
        w=cos(pi*r/6)**2;dw=-pi/6*sin(pi*r/3);theta=.8*pi*r/3;alpha=.8*pi/3;rho=1+w;j=2*(1+w*w+2*w*cos(theta));b0=rho**3-int(zero);b1=rho*j-2*int(zero);d0=3*rho*rho*dw;d1=dw*j+rho*(4*w*dw+4*dw*cos(theta)-4*w*sin(theta)*alpha)
        if normalize:b1/=2;d1/=2
        energy=2*(.01+.07*b0+.1*b1);force=-2*(.07*d0+.1*d1);error=max(abs(a.energy-energy),abs(a.forces[0][0]-force),abs(a.virial[0]-r*force))
        if error>8e-15:raise AssertionError(('closed angular polynomial',r,error))
        records.append(dict(case='two-site-angular-law',distance=r,subtract_self=zero,normalized=normalize,max_error=error))
    return records


def two_sites(r):
    return State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,Cell((12.,)*3),types=(1,1))


def audits(args):
    records=[];p=model(True,twojmax=0);s=system();root,rows,atoms,_=source(args,'audit-chemical-original',p,s);q=symmetric_representation(p);_,canonical,canonical_atoms,_=source(args,'audit-chemical-equivalent',q,s);a=evaluate(s,(p,));b=evaluate(s,(q,));predicted=np.zeros((4,3))
    # At j=0 the source optimized adjoint uses only the last element slot.
    for i,t in enumerate(s.types):
        center=p._active.index(p._labels[t]);rho=[float(channel==center) for channel in range(2)];neighbors=[]
        for j,u in enumerate(s.types):
            if i==j:continue
            vector=s.displacement(i,j);r=hypot(*vector);name=p._labels[u];cut=p.rcutfac*(p._metadata[p._labels[t]][0]+p._metadata[name][0])
            if r>=cut:continue
            channel=p._active.index(name);weight=p._metadata[name][1];rho[channel]+=weight*.5*(1+cos(pi*r/cut));neighbors.append((j,channel,vector,r,-weight*pi/(2*cut)*sin(pi*r/cut)))
        beta=p._coefficients[p._labels[t]][1:]
        for j,channel,vector,r,derivative in neighbors:
            gradient=3*fsum(beta[(first*2+second)*2+channel]*rho[first]*rho[second] for first,second in product(range(2),repeat=2))*derivative
            for axis in range(3):predicted[i,axis]-=gradient*vector[axis]/r;predicted[j,axis]+=gradient*vector[axis]/r
    residual=float(np.max(abs(predicted-atoms[0][:,7:10])));canonical_error=float(np.max(abs(np.array(a.forces)-canonical_atoms[0][:,7:10])));difference=float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10])))
    if residual>1e-14 or canonical_error>1e-14 or difference<1e-4 or abs(a.energy-b.energy)>1e-15 or abs(rows[0,1]-canonical[0,1])>1e-15:raise AssertionError(('chemical adjoint audit',residual,canonical_error,difference))
    records.append(dict(case='chemical-coefficient-representation',source_prediction_error=residual,equivalent_source_native_force_error=canonical_error,original_source_native_force_difference=difference,energy_difference=float(abs(rows[0,1]-canonical[0,1]))))
    p=SNAP((('A',1.5,1.),),(('A',(0.,0.,.1)),),twojmax=1,rfac0=.8,rmin0=1.,switchflag=0);s=two_sites(.5);_,rows,atoms,_=source(args,'audit-radial-sign',p,s);a=evaluate(s,(p,));theta=.8*pi*(.5-1)/2;alpha=.8*pi/2;source_e=.2*(6-8*cos(theta));native_e=.2*(6+8*cos(theta));source_f=-1.6*alpha*sin(theta);native_f=-source_f;error=max(abs(rows[0,1]-source_e),abs(atoms[0][0,7]-source_f),abs(a.energy-native_e),abs(a.forces[0][0]-native_f))
    if error>1e-14:raise AssertionError(('radial sign convention',error))
    records.append(dict(case='radial-sign-below-rmin',source_energy=float(rows[0,1]),native_energy=a.energy,source_force=float(atoms[0][0,7]),native_force=a.forces[0][0],closed_law_residual=error))
    p=SNAP((('A',1.5,1.),),(('A',(0.,.1)),),twojmax=0)
    for r in (0.,1e-12):
        s=two_sites(r);_,rows,atoms,_=source(args,'audit-near-core-'+str(r),p,s);a=evaluate(s,(p,));error=abs(a.energy-1.4)
        if error>1e-14 or rows[0,1]!=0. or np.any(atoms[0][:,7:10]):raise AssertionError(('source neighbor pruning',r,error))
        records.append(dict(case='near-core-pruning',distance=r,source_energy=float(rows[0,1]),native_energy=a.energy,closed_law_error=error))
    r=nextafter(3.,0.);s=two_sites(r);_,rows,atoms,_=source(args,'audit-cutoff-tail',p,s);a=evaluate(s,(p,));w=sin(pi*(3-r)/6)**2;expected=.2*(3*w+3*w*w+w**3)
    if rows[0,1]!=0. or not a.energy or abs(a.energy/expected-1)>1e-14:raise AssertionError(('cutoff tail',a.energy,expected,rows[0,1]))
    records.append(dict(case='cutoff-tail',source_energy=float(rows[0,1]),native_energy=a.energy,independent_energy=expected,source_force=float(atoms[0][0,7]),native_force=a.forces[0][0]))
    p=SNAP((('A',1.5,1.),),(('A',(0.,0.,.1)),),twojmax=1,rfac0=0.,switchflag=0);s=two_sites(.9);_,rows,atoms,_=source(args,'audit-zero-radial-factor',p,s);a=evaluate(s,(p,))
    if isfinite(rows[0,1]) or np.all(np.isfinite(atoms[0][:,7:10])) or abs(a.energy-2.8)>1e-14:raise AssertionError('zero radial factor limit')
    records.append(dict(case='zero-radial-factor',source_energy_nonfinite=True,source_forces_nonfinite=True,native_energy=a.energy,native_forces=a.forces))
    return records


def ensembles(args):
    records=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for chemical,quadratic in product((False,True),repeat=2):
        p=model(chemical,quadratic)
        for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name=f'ensemble-{chemical}-{quadratic}-{shape}-{bath}';continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',chemical,quadratic,ratios))
        refinement.append(dict(chemical=chemical,quadratic=quadratic,drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--potentials',type=Path,default=lammps_potentials());args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for chemical,quadratic,bath in product((False,True),(False,True),('nve','nvt','npt')):records.append(compare(args,f'cluster-{chemical}-{quadratic}',model(chemical,quadratic),bath=bath))
    for chemical,quadratic,normalize,zero,self_all,outer,inner in product((False,True),repeat=7):
        p=model(chemical,quadratic,bnormflag=int(normalize),bzeroflag=int(zero),wselfallflag=int(self_all),switchflag=int(outer),switchinnerflag=int(inner),inner_parameters=(('A',.8,.4),('B',.9,.35)))
        records.append(compare(args,'flags-'+''.join(str(int(v)) for v in (chemical,quadratic,normalize,zero,self_all,outer,inner)),p))
    for chemical,basis,tilt,bath in product((False,True),('single','mixed'),(False,True),('nve','nvt','npt')):
        positions=((.2,.3,.4),) if basis=='single' else ((.2,.3,.4),(1.,.9,.7));n=len(positions);s=State(range(n),(1.,)*n,positions,((0.,)*3,)*n,Cell((2.73,)*3,(.2,.1,.15) if tilt else (0.,)*3),types=(1,) if n==1 else (1,2));records.append(compare(args,f'primitive-{chemical}-{basis}-{tilt}',model(chemical,twojmax=0),s,bath))
    for name in ('Si_Zuo_JPCA2020','Si_Zuo_JPCA2020.quadratic','Ta06A'):
        files=tuple(args.potentials/(name+ext) for ext in ('.snapcoeff','.snapparam'));p=SNAP.from_files(*files);s=replace(system(),types=(1,)*4,positions=tuple(tuple(v*1.8 for v in row) for row in system().positions),velocities=((0.,)*3,)*4,cell=Cell((24.,)*3));records.append(compare(args,'published-'+name,p,s,published=files))
    independent_rows=independent();audit_rows=audits(args);native,refinement=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent_rows,source_audits=audit_rows,native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(independent_rows),source_audits=len(audit_rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
