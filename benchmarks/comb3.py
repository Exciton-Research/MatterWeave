"""Complete COMB3 source energies, conservative derivatives and charge minima."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import cos,erfc,exp,fsum,pi,sin,sqrt
import os
from pathlib import Path
import platform
import shutil
import zipfile

import numpy as np

from matterweave import (COMB3,ChargeDynamics,ScheduledCharges,ReactivePolarization,InducedDipoles,DipoleCut,
    State,Cell,NoseHoover,IsotropicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from matterweave.streitz import slater_integral
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from benchmarks.tersoff_zbl import MVV2E,BOLTZ,PRESSURE
from tests.test_comb3 import records,library,torsion_model


def cases(records_,library_):
    result=[]
    def add(name,species,positions,charges):
        elements=tuple(dict.fromkeys(species));p=COMB3(records_,tuple(enumerate(elements,1)),
            library_ if 'C' in species else (),equilibrate_charges=False,coulomb_mode='force_shift')
        x=tuple(tuple(v+5. for v in row) for row in positions)
        velocities=tuple((.01*(i+1),-.02,.01) for i in range(len(x)))
        s=State(range(len(x)),(1.,)*len(x),x,velocities,Cell((30.,31.,32.),(.4,-.2,.3)),
            types=tuple(elements.index(e)+1 for e in species),charges=charges)
        result.append((name,s,p))
    for element,r in (('O',1.5),('Cu',2.5),('N',1.2),('C',1.4),('H',.8),('Ti',2.8),('Zn',2.5),('Zr',3.0)):
        for charge in (0.,.12):add(element+'-dimer-'+str(charge),(element,)*2,((0.,)*3,(r,0.,0.)),(charge,-charge))
    for metal,r in (('Cu',1.95),('Ti',2.05),('Zn',2.05),('Zr',2.15)):
        add(metal+'-oxide',('O',metal,'O'),((-r*.8,r*.6,0.),(0.,)*3,(r*.8,r*.6,.1)),(-.3,.6,-.3))
    add('water',('O','H','H'),((0.,)*3,(.96,0.,0.),(-.24,.94,0.)),(-.4,.2,.2))
    add('ammonia',('N','H','H','H'),((0.,0.,.2),(1.,0.,0.),(-.5,.866,0.),(-.5,-.866,0.)),(-.3,.1,.1,.1))
    add('methane',('C',)+('H',)*4,((0.,)*3,(.63,.63,.63),(-.63,-.63,.63),(.63,-.63,-.63),(-.63,.63,-.63)),(-.2,)+(.05,)*4)
    add('carbon4',('C',)*4,((0.,)*3,(1.4,.1,.2),(.4,1.3,.1),(1.5,1.4,1.1)),(.1,-.2,.05,.05))
    add('oxygenated-carbon',('C','O','C','H'),((0.,)*3,(1.3,.1,.2),(.4,1.3,.1),(1.5,1.4,1.1)),(.1,-.2,.05,.05))
    add('titanium-coordination',('Ti','Ti','O','O'),((0.,)*3,(3.2,0.,0.),(0.,3.05,.1),(3.,3.,.2)),(.4,.3,-.35,-.35))
    add('carbon-dispersion',('C','H','C','H'),((0.,)*3,(1.1,0.,0.),(0.,3.4,0.),(1.1,3.4,.3)),(-.1,.1,-.1,.1))
    return result


def fc(x,lo,hi):
    if x<=lo:return 1.
    if x>=hi:return 0.
    return .5*(1+cos(pi*(x-lo)/(hi-lo)))


def dispersion(p,r,rc):
    if not p.vdwflag:return 0.
    inner=p.short if p.vdwflag==1 else p.bigr-p.bigd;outer=.95*p.vsig
    def tail(x):
        return p.veps*(p.vsig**12*(x**-12-rc**-12+12*(x-rc)/rc**13)-p.vsig**6*(x**-6-rc**-6+6*(x-rc)/rc**7))
    if r<=inner:return 0.
    if r>=outer:return tail(r)
    width=outer-inner;v=tail(outer)
    derivative=p.veps*(12*p.vsig**12*(rc**-13-outer**-13)-6*p.vsig**6*(rc**-7-outer**-7))
    return (r-inner)**2*((3*v/width-derivative)/width+(derivative-2*v/width)/width**2*(r-inner))


def table_difference(s,p):
    """Source tabulated energy minus the complete analytic native convention."""
    labels=tuple(p._labels[t] for t in s.types);rc=p._coulomb_cutoff
    groups=[0.]*len(s.ids);pairs=[]
    for i in range(len(s.ids)):
        for j in range(i):
            r=sqrt(sum(x*x for x in s.displacement(i,j)));a,b=labels[i],labels[j]
            first,second=p._params[a,b,b],p._params[b,a,a]
            if second.jelementgp==3:groups[j]+=second.pcross*fc(r,second.bigr-second.bigd,second.short)
            if first.jelementgp==3:groups[i]+=first.pcross*fc(r,first.bigr-first.bigd,first.short)
            pairs.append((i,j,r,first,second))
    difference=0.
    for i,j,r,a,b in pairs:
        if r>min(a.coulcut,b.coulcut):continue
        lookup=min(rc-.002,max(.102,r));n=int((lookup-.1)/.001)
        if (lookup-.1)/.001-n>.5:n+=1
        t=(lookup-.1-n*.001)/.001;weights=((t*t-t)/2,1-t*t,(t*t+t)/2)
        grid=tuple(.1+(n-1+k)*.001 for k in range(3))
        def overlap(x):
            edge,de=slater_integral(a.esm,b.esm,rc)
            return slater_integral(a.esm,b.esm,x)[0]-1/x-(edge-1/rc)-(x-rc)*(de+1/rc**2)
        def core(z,x):
            shift=-exp(-2*z*rc)*(z+1/rc)
            slope=exp(-2*z*rc)*(2*z*z+2*z/rc+1/rc**2)
            return -exp(-2*z*x)*(z+1/x)-shift-(x-rc)*slope
        def curl(param,index):
            return param.curl+(param.curl0-param.curl)*fc(groups[index],param.curlcut1,param.curlcut2) if (
                param.ielementgp==2 and param.curl>param.curl0) else param.curl
        approximate=fsum(w*erfc(.2*x) for w,x in zip(weights,grid))/r-erfc(.2*rc)/rc
        exact=erfc(.2*r)/r-erfc(.2*rc)/rc
        if p.coulomb_mode=='force_shift':exact+=.5*p._point_force*(r*r-rc*rc)
        otable=fsum(w*overlap(x) for w,x in zip(weights,grid));oval=overlap(r)
        qi,qj=s.charges[i],s.charges[j]
        difference+=p.coupling*qi*qj*(approximate+otable-exact-oval)
        for index,qvalue,other,own in ((i,qi,b,a),(j,qj,a,b)):
            z=p._params[labels[index],labels[index],labels[index]].esm
            ctable=fsum(w*core(z,x) for w,x in zip(weights,grid))
            other_index=j if index==i else i
            difference+=p.coupling*qvalue*curl(other,other_index)*(ctable-otable-core(z,r)+oval)
        difference+=fsum(w*dispersion(a,x,rc) for w,x in zip(weights,grid))-dispersion(a,r,rc)
    return difference


def source(args,s,p,root,steps=0,**options):
    root.mkdir(parents=True,exist_ok=True)
    library_link=root/'lib.comb3'
    if not library_link.exists():library_link.symlink_to(os.path.relpath(args.out/'lib.comb3',root))
    path=os.path.relpath(args.out/'ffield.comb3',root)
    symbols=' '.join(e for _,e in p.type_elements)
    commands=['pair_style comb3 polar_off','pair_coeff * * '+path+' '+symbols]
    physical=replace(s,masses=tuple(m/MVV2E for m in s.masses))
    return reference(root,args.lmp,physical,{},commands,.00001,steps,units='metal',charges=True,**options)


def source_energy(args,s,p,root):
    rows,_=source(args,s,p,root)
    return float(rows[0,1])-table_difference(s,p)


def compare(args,name,s,p):
    root=args.out/name;rows,atoms=source(args,s,p,root)
    actual=evaluate(s,[p],virial=True);correction=table_difference(s,p)
    error=abs(actual.energy-(rows[0,1]-correction))
    if error>3e-7:raise AssertionError(('COMB3 corrected source energy',name,error))
    row=dict(case=name,raw_source_energy=float(rows[0,1]),source_minus_native_correction=correction,
        native_energy=actual.energy,corrected_energy_error=error,
        raw_force_difference=float(np.max(abs(np.asarray(actual.forces)-atoms[0][:,7:10]))),
        native_forces=actual.forces,raw_source_forces=atoms[0][:,7:10].tolist())
    (root/'comparison.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items() if 'forces' not in k}),flush=True);return row


def derivatives(args,name,s,p):
    root=args.out/(name+'-derivatives');root.mkdir(parents=True,exist_ok=True)
    actual=evaluate(s,[p],virial=True);h=2e-5;probes=[];references=[]
    for i,a in product(range(len(s.ids)),range(3)):
        references.append(('position',i,a,actual.forces[i][a]))
        for sign in (-2,-1,1,2):
            x=[list(row) for row in s.positions];x[i][a]+=sign*h;probes.append(replace(s,positions=x))
    for i in range(len(s.ids)):
        references.append(('charge',i,0,p.charge_gradient(s)[i]))
        for sign in (-2,-1,1,2):
            q=list(s.charges);q[i]+=sign*h;probes.append(replace(s,charges=q))
    work=actual.virial+actual.virial_lower
    for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
        references.append(('affine',a,b,work[index]))
        for sign in (-2,-1,1,2):
            x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
            probes.append(replace(s,positions=x,cell=None))
    # A finite nonperiodic source box covers these small affine probes.
    probes=[replace(v,cell=Cell((40.,)*3,periodic=(False,)*3)) if v.cell is None else v for v in probes]
    def run(item):
        index,state=item;native=evaluate(state,[p]).energy
        return native,source_energy(args,state,p,root/('probe-'+str(index)))
    with ThreadPoolExecutor(max_workers=4) as pool:values=list(pool.map(run,enumerate(probes)))
    rows=[];maximum=np.zeros(2)
    for index,(kind,i,a,reference_) in enumerate(references):
        block=values[4*index:4*index+4];derivatives_=[]
        for column in range(2):
            y=[r[column] for r in block];slope=(y[0]-8*y[1]+8*y[2]-y[3])/(12*h)
            derivatives_.append(slope if kind=='charge' else -slope)
        errors=[abs(v-reference_) for v in derivatives_];maximum=np.maximum(maximum,errors)
        rows.append(dict(kind=kind,first=i,second=a,analytic=reference_,native_derivative=derivatives_[0],
            corrected_source_derivative=derivatives_[1],native_error=errors[0],source_error=errors[1]))
    if maximum[0]>2e-6 or maximum[1]>3e-5:raise AssertionError(('COMB3 conservative derivatives',name,maximum))
    (root/'probes.json').write_text(json.dumps(rows,indent=2)+'\n')
    return dict(case=name,source_energy_probes=len(probes),native_derivative_error=float(maximum[0]),
        corrected_source_derivative_error=float(maximum[1]))


def minima(args,records_,library_):
    results=[]
    for species,r in ((('O','Cu'),1.95),(('O','Ti'),2.),(('C','H'),1.1),(('O','H'),1.0)):
        for total in (0.,.2):
            name='minimum-'+'-'.join(species)+'-'+str(total);root=args.out/name;root.mkdir(parents=True,exist_ok=True)
            p=COMB3(records_,tuple(enumerate(species,1)),library_ if 'C' in species else (),total_charge=total,equilibrate_charges=False)
            s=State((0,1),(1.,1.),((5.,5.,5.),(5.+r,5.,5.)),((0.,)*3,)*2,Cell((30.,)*3),types=(1,2))
            first=p._params[species[0],species[0],species[0]];second=p._params[species[1],species[1],species[1]]
            left=max(first.QL,total-second.QU)+1e-6;right=min(first.QU,total-second.QL)-1e-6;samples=[]
            def objective(q):
                e=source_energy(args,replace(s,charges=(q,total-q)),p,root/('sample-'+str(len(samples))))
                samples.append(dict(charge=q,energy=e));return e
            grid=np.linspace(left,right,17);energies=[objective(float(q)) for q in grid];index=int(np.argmin(energies))
            if index in (0,16):raise AssertionError('COMB3 source minimum must lie inside the fitted charge-shape domain')
            left,right=float(grid[index-1]),float(grid[index+1]);ratio=(sqrt(5)-1)/2
            a=right-ratio*(right-left);b=left+ratio*(right-left);ea,eb=objective(a),objective(b)
            for _ in range(48):
                if ea<eb:right,b,eb=b,a,ea;a=right-ratio*(right-left);ea=objective(a)
                else:left,a,ea=a,b,eb;b=left+ratio*(right-left);eb=objective(b)
            qref=.5*(left+right);eref=objective(qref);relaxed=replace(p,equilibrate_charges=True)
            solution=relaxed.solve(s);actual=evaluate(s,[relaxed]);qerror=abs(solution.charges[0]-qref);eerror=abs(actual.energy-eref)
            if qerror>5e-6 or eerror>3e-7:raise AssertionError(('COMB3 source energy minimum',name,qerror,eerror))
            (root/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
            row=dict(case=name,source_energy_samples=len(samples),reference_first_charge=qref,native_charges=solution.charges,
                max_charge_error=qerror,energy_error=eerror,native_residual=solution.residual)
            print(json.dumps(row),flush=True);results.append(row)
    return results


def dynamics(args,cases_):
    results=[]
    for name,s,parent in cases_:
        if name not in ('water','methane','titanium-coordination','carbon4'):continue
        p=replace(parent,equilibrate_charges=True);n=len(s.ids);s=replace(s,cell=Cell(s.cell.lengths));drifts=[]
        for dt in (.0004,.0002,.0001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                potentials=[p],dt=dt,steps=round(.004/dt),pressure=True))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-energies[0]) for v in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if any(not 3.3<v<4.8 for v in ratios):raise AssertionError(('COMB3 refinement',name,drifts,ratios))
        paths=[]
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*n)),
                ('body',dict(semiaxes=((.2,.3,.4),)*n,angular_momenta=((.01,.02,.03),)*n))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=[p],dt=.00001,steps=4,pressure=True,**geometry,**control))
                path=args.out/(name+'-'+kind+'-'+bath+'.npz');continuation(path,frames);paths.append(path.name)
        results.append(dict(case=name,max_energy_drifts=drifts,refinement_ratios=ratios,exact_continuations=paths))
    return results


def analytic():
    p=torsion_model();results=[]
    for phi in (.2,.7,1.2,2.2):
        s=State(range(4),(1.,)*4,((0.,)*3,(1.4,0.,0.),(0.,1.1,0.),(1.4,1.2*cos(phi),1.2*sin(phi))),
            ((0.,)*3,)*4,types=(1,1,2,2))
        actual=evaluate(s,[p],virial=True);amplitude=.8*exp(-.7*1.4)
        energy=-amplitude*(1+.14*sin(phi)**2);torque=4*.07*amplitude*sin(phi)*cos(phi)
        actual_torque=1.2*(-sin(phi)*actual.forces[3][1]+cos(phi)*actual.forces[3][2])
        error=max(abs(actual.energy-energy),abs(actual_torque-torque))
        if error>3e-15:raise AssertionError('analytic COMB3 torsion')
        results.append(dict(angle=phi,energy=actual.energy,reference_energy=energy,rotation_force=actual_torque,
            reference_rotation_force=torque,max_error=error))
    return results


def source_dynamics(args,cases_):
    results=[]
    for name,s,p in cases_:
        if name not in ('water','methane','carbon4'):continue
        s=replace(s,cell=Cell(s.cell.lengths))
        for bath in ('nve','nvt','npt'):
            options,fixes={},[]
            if bath=='nvt':
                options['nvt']=NoseHoover(.1,.3,tchain=3)
                fixes=['unfix integrate',f'fix bath all nvt temp {.1/BOLTZ:.17g} {.1/BOLTZ:.17g} .3 tchain 3',
                    'fix_modify bath temp full']
            elif bath=='npt':
                options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
                fixes=['unfix integrate',f'fix bath all npt temp {.1/BOLTZ:.17g} {.1/BOLTZ:.17g} .3 iso '+
                    f'{.001*PRESSURE:.17g} {.001*PRESSURE:.17g} 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
                    'fix_modify bath temp full press tensor']
            root=args.out/('source-'+name+'-'+bath)
            rows,atoms,cells=source(args,s,p,root,steps=8,fixes=fixes,record_cells=True,independent_thermo=True)
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                potentials=[p],dt=.00001,steps=8,pressure=True,**options))
            errors=np.zeros(7)
            for f,t,a,cell in zip(frames,rows,atoms,cells):
                current=f.settings.cell or Cell(f.settings.box);snapshot=replace(s,positions=f.positions,cell=current)
                expected=t[1]-table_difference(snapshot,p)
                errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
                    np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-expected),abs(f.kinetic_energy-t[2]),
                    np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]/PRESSURE)),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
            if max(errors)>2e-6:raise AssertionError(('COMB3 source nuclear trajectory',name,bath,errors))
            continuation(root/'restart.npz',frames)
            (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
            results.append(dict(case=name,bath=bath,frames=len(frames),exact_restart=True,
                **dict(zip(('max_position','max_velocity','max_force','max_corrected_energy','max_kinetic','max_pressure','max_cell'),map(float,errors)))))
    return results


def compact_checkpoints(root):
    """Deflate saved NPY members without changing any checkpoint contents."""
    count=0
    for path in root.rglob('*.npz'):
        temporary=path.with_suffix('.npz.compact')
        with zipfile.ZipFile(path) as original:
            members=[(info,original.read(info.filename)) for info in original.infolist()]
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as compact:
            for info,data in members:compact.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
        with zipfile.ZipFile(temporary) as compact:
            if compact.namelist()!=[info.filename for info,_ in members] or any(
                    compact.read(info.filename)!=data for info,data in members):
                raise AssertionError('checkpoint compression changed an array member')
        temporary.replace(path);count+=1
    return count


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    for name in ('ffield.comb3','lib.comb3'):shutil.copyfile(args.potentials/name,args.out/name)
    from matterweave.comb3_parameters import read_records
    from matterweave.comb3_library import read_library
    records_,library_=read_records(args.out/'ffield.comb3'),read_library(args.out/'lib.comb3')
    cases_=cases(records_,library_);comparisons=[compare(args,name,s,p) for name,s,p in cases_]
    selected={'water','carbon4','titanium-coordination','oxygenated-carbon'}
    checks=[derivatives(args,name,s,p) for name,s,p in cases_ if name in selected]
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,derivatives=checks,
        charge_minima=minima(args,records_,library_),dynamics=dynamics(args,cases_),
        analytic_torsions=analytic(),source_dynamics=source_dynamics(args,cases_),
        parameter_sha256={name:hashlib.sha256((args.out/name).read_bytes()).hexdigest() for name in ('ffield.comb3','lib.comb3')},
        parameter_records=len(records_),library_records=len(library_),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MANYBODY',
        conventions='Complete polar_off COMB3, with analytic Slater/core kernels and literal source parameters. '
        'The default energy_shift differentiates written Coulomb energy; force_shift adds the quadratic '
        'point correction required by the source shifted force. Source table and point-shift energy '
        'differences are independently accounted, while raw force differences are retained. All Cartesian, '
        'charge and affine derivatives are checked against corrected source energies. Carbon library '
        'polynomials are differentiated directly, including zero-coordinate limits and bounded regions; '
        'angular lookup energies use their actual linear slope. Radical and torsion terms include all '
        'neighbor chains. Source torsion sine gates are retained. Nonlinear minima use source energy-only '
        'searches within fitted charge-shape domains, independently of native analytic charge gradients. '
        'Input files are unchanged and hashed; numerical comparisons do not validate unfitted mixtures. '
        'Library symlinks keep every archived source deck portable relative to the benchmark root.')
    result['compact_checkpoints']=compact_checkpoints(args.out)
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
