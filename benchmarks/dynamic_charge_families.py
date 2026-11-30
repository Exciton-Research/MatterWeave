"""Additional charge Hamiltonians against independent source oscillators."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import cos,erfc,exp,fsum,pi,sin,sqrt
import os
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import (ChargeDynamics,QTPIE,RelativeQEq,StreitzMintmire,SlaterQEq,CTIP,LongRangeQEq,
    Ewald,PPPM,State,Cell,NoseHoover,AxisNPT)
from matterweave.array_md import periodic_md
from benchmarks.charge_dynamics import continuation
from benchmarks.native_physics import reference
from benchmarks.ctip_materials import erfc_difference,source_offset


def slater_values(a,b,r):
    # Direct Slater integral from the manual, independently evaluated at
    # these well-separated exponents and positive radii.
    e1=a*b**4/((a+b)**2*(a-b)**2);e2=b*a**4/((a+b)**2*(a-b)**2)
    e3=(3*a*a*b**4-b**6)/((a+b)**3*(a-b)**3)
    e4=(3*b*b*a**4-a**6)/((a+b)**3*(b-a)**3)
    ea,eb=exp(-2*a*r),exp(-2*b*r)
    value=1/r-ea*(e1+e3/r)-eb*(e2+e4/r)
    derivative=-1/r**2+ea*(2*a*(e1+e3/r)+e3/r**2)+eb*(2*b*(e2+e4/r)+e4/r**2)
    def point(z):
        e=exp(-2*z*r)
        return 1/r-e*(1/r+z),-1/r**2+e*(1/r**2+2*z/r+2*z*z)
    return value,derivative,*point(a),*point(b)


def independent_short_energy(s,p,penalties=True):
    q=np.asarray(s.charges);rows=[dict((r[0],r[1:]) for r in p.coefficients)[t] for t in s.types]
    r=sqrt(fsum(x*x for x in s.displacement(0,1)));rc=p.cutoff
    if type(p) in (QTPIE,RelativeQEq):
        a,b=[row[3]*3.571064831 for row in rows]
        overlap=(2*sqrt(a*b)/(a+b))**1.5*exp(-a*b/(a+b)*r*r)
        difference=(0. if p.relative else rows[0][0]-rows[1][0])-p.field_scale*fsum(
            e*d for e,d in zip(p.field,s.displacement(0,1)))
        effective=np.array([difference,-difference])*overlap/(1+overlap)
        if p.relative:effective+=np.array([row[0] for row in rows])
        x=r/rc;taper=1-35*x**4+84*x**5-70*x**6+20*x**7
        kernel=p.coupling*taper/(r**3+(rows[0][2]*rows[1][2])**-1.5)**(1/3)
        return p.energy_scale*(float(effective@q)+.5*fsum(row[1]*v*v for row,v in zip(rows,q))+kernel*q[0]*q[1])
    if type(p) is CTIP:
        def radial(g,r):
            reff=(r**3+g**-3)**(1/3);x=p.alpha*r
            value=erfc(x)/r+1/reff-1/r
            derivative=-erfc(x)/r**2-2*p.alpha/sqrt(pi)*exp(-x*x)/r-r*r/reff**4+1/r**2
            second=(2*erfc(x)/r**3+4*p.alpha/sqrt(pi)*exp(-x*x)/r**2+
                4*p.alpha**3/sqrt(pi)*exp(-x*x)-2/r**3-2*r/reff**4+4*r**4/reff**7)
            return value,derivative,second
        energy=[]
        for row,v in zip(rows,q):
            chi,eta,g,low,high,omega=row
            a,b,c=radial(g,rc);hardness=eta-p.coupling*(a-rc*b+.5*rc*rc*c+2*p.alpha/sqrt(pi))
            energy.append(chi*v+.5*hardness*v*v+(omega*(v-min(high,max(low,v)))**2 if penalties else 0.))
        gamma=sqrt(rows[0][2]*rows[1][2]);a,b,c=radial(gamma,rc);dr=r-rc
        kernel=p.coupling*(radial(gamma,r)[0]-a-dr*b-.5*dr*dr*c)
        return p.energy_scale*(fsum(energy)+kernel*q[0]*q[1])
    a,b=rows[0][2],rows[1][2]
    j,dj,pa,dpa,pb,dpb=slater_values(a,b,r)
    jc,djc,pac,dpac,pbc,dpbc=slater_values(a,b,rc)
    point=erfc(p.alpha*r)/r;pc=erfc(p.alpha*rc)/rc
    dpc=-pc/rc-2*p.alpha/sqrt(pi)*exp(-(p.alpha*rc)**2)/rc
    x=max(0.,(r-rc+p.taper_width)/p.taper_width) if p.taper_width else 0.
    taper=(1-x)**3*(1+3*x+6*x*x)
    first,second=pa-j,pb-j
    if type(p) is StreitzMintmire:
        first-=pac-jc+(r-rc)*(dpac-djc);second-=pbc-jc+(r-rc)*(dpbc-djc)
        kernel=point-pc+(j-1/r-(jc-1/rc)-(r-rc)*(djc+1/rc**2))*taper
    elif p.summation=='cut':kernel=(point+j-1/r)*taper
    elif p.summation=='wolf':
        first-=pac-jc;second-=pbc-jc
        kernel=point-pc+(j-1/r-(jc-1/rc)-(r-rc)*(.5*(dpac+dpbc)+1/rc**2))*taper
    else:kernel=point-pc+(j-1/r)*taper
    if p.summation=='dsf':kernel-=(r-rc)*dpc
    self_energy=.5*pc+p.alpha/sqrt(pi)
    energy=fsum(row[0]*v+.5*(row[1]-2*p.coupling*self_energy)*v*v for row,v in zip(rows,q))
    return p.energy_scale*(energy+p.coupling*(kernel*q[0]*q[1]+taper*(first*rows[1][3]*q[0]+second*rows[0][3]*q[1])))


def source_energy(args,s,p,root):
    root.mkdir(parents=True,exist_ok=True)
    if type(p) is CTIP:
        commands=['pair_style coul/ctip '+str(p.alpha)+' '+str(p.cutoff),
            'pair_coeff * * '+os.path.relpath(args.out/'NiO.ctip',root)+' Ni O']
        correction=source_offset(s,p)[0];units='metal'
    elif type(p) is StreitzMintmire:
        commands=['pair_style coul/streitz '+str(p.cutoff)+' '+p.summation+' '+str(p.alpha)+' '+str(p.taper_width),
            'pair_coeff * * '+os.path.relpath(args.out/'AlO.streitz',root)+' Al O']
        correction=0.;units='metal'
    elif type(p) is LongRangeQEq:
        kernel=p.electrostatics
        commands=['pair_style coul/long '+str(kernel.cutoff),'pair_coeff * *','pair_modify table 0',
            'dielectric '+str(kernel.dielectric),'kspace_style ewald 1e-13',
            'kspace_modify gewald '+str(kernel.alpha)+' kmax/ewald 16 16 16']
        if kernel.slab_factor is not None:commands+=['kspace_modify slab '+str(kernel.slab_factor)]
        correction=-fsum(chi*q+.5*eta*q*q for t,q in zip(s.types,s.charges) for label,chi,eta in p.coefficients if t==label)
        r=sqrt(fsum(x*x for x in s.displacement(0,1)))
        correction+=s.charges[0]*s.charges[1]*erfc_difference(kernel.alpha*r)/(r*kernel.dielectric)
        units='lj'
    else:raise ValueError('no source pair energy for this charge-fix functional')
    rows,atoms=reference(root,args.lmp,s,{},commands,.0001,0,charges=True,units=units)
    (root/'energy.json').write_text(json.dumps(dict(raw_energy=float(rows[0,1]),correction=float(correction),
        accounted_energy=float(rows[0,1])-correction),indent=2)+'\n')
    return float(rows[0,1])-correction,atoms[0]


def source_minimum(args,s,p,root):
    root.mkdir(parents=True,exist_ok=True)
    if type(p) in (QTPIE,RelativeQEq):
        (root/'params').write_text('\n'.join(' '.join(map(str,row[:4])) for row in p.coefficients)+'\n')
        (root/'gauss').write_text('\n'.join(str(row[0])+' '+str(row[4]) for row in p.coefficients)+'\n')
        mode='qeq/rel/reaxff' if p.relative else 'qtpie/reaxff'
        commands=['pair_style zero '+str(max(p.cutoff,p.overlap_cutoff)),'pair_coeff * *',
            'fix charges all '+mode+' 1 0 '+str(p.cutoff)+' 1e-14 params gauss scale '+str(p.field_scale)+' maxiter 2000',
            'fix field all efield '+' '.join(map(str,p.field))]
        units='real'
    else:
        (root/'params').write_text('\n'.join(' '.join(map(str,(label,chi,eta,0.,zeta,core)))
            for label,chi,eta,zeta,core in p.coefficients)+'\n')
        extra='' if p.summation=='cut' else ' '+p.summation+' '+str(p.taper_width)
        commands=['pair_style zero '+str(p.cutoff),'pair_coeff * *',
            'fix charges all qeq/slater 1 '+str(p.cutoff)+' 1e-14 2000 params alpha '+str(p.alpha)+extra]
        units='metal'
    _,atoms=reference(root,args.lmp,s,{},commands,.0001,0,charges=True,units=units)
    return atoms[0][:,10]


def run_case(args,name,s,parent,q0):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    total=parent.total_charge;mass=.3+.7
    p=ChargeDynamics(parent,mass_by_type=((1,.3),(2,.7)))
    # Independent coefficients: manual integrals for short-range models,
    # unchanged source energy samples for the complete lattice functional.
    def energy(q,penalties=True):
        state=replace(s,charges=(q,total-q))
        if type(parent) is LongRangeQEq:return source_energy(args,state,parent,root/('basis-'+str(q)))[0]
        return float(independent_short_energy(state,parent,penalties))
    e0,ep,em=(energy(q,False) for q in (0.,1.,-1.))
    a,b,c=.5*(ep+em)-e0,.5*(ep-em),e0
    expression=format(a,'.17g')+'*(r-3)^2'+format(b,'+.17g')+'*(r-3)'+format(c,'+.17g')
    if type(parent) is CTIP:
        for i,row in enumerate(parent.coefficients):
            low,high,omega=row[4:]
            coord='(r-3)' if i==0 else '('+format(total,'.17g')+'-(r-3))'
            expression+='+'+format(omega*parent.energy_scale,'.17g')+'*(max(0,'+coord+format(-high,'+.17g')+')^2+min(0,'+coord+format(-low,'+.17g')+')^2)'
    q0=(3+q0)-3;rate=.02
    s=replace(s,charges=(q0,total-q0),charge_velocities=(rate,-rate),masses=(1e30,)*2,velocities=((0.,)*3,)*2)
    crossing=type(parent) is CTIP and name.endswith('crossing')
    drifts=[];analytic=[];series=None
    for dt in (.002,.001,.0005):
        series=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
            charge_velocities=s.charge_velocities,potentials=[p],dt=dt,steps=round(.08/dt),pressure=True))
        drifts.append(max(abs(f.extended_energy-series[0].extended_energy) for f in series))
        if not crossing:
            center=-b/(2*a);frequency=sqrt(2*a/mass)
            analytic.append(max(abs(f.charges[0]-(center+(q0-center)*cos(frequency*f.step*dt)+
                rate/frequency*sin(frequency*f.step*dt))) for f in series))
    ratios=[x/y for x,y in zip(drifts,drifts[1:])]
    if not crossing and not all(3.8<r<4.2 for r in ratios):raise AssertionError(('energy refinement',name,drifts,ratios))
    if crossing and not drifts[-1]<drifts[0]/3:raise AssertionError(('penalty crossing convergence',name,drifts))
    if analytic and not analytic[-1]<analytic[0]/3:raise AssertionError(('analytic charge convergence',name,analytic))
    source=State((0,1),(2*mass,)*2,((1.,2.,2.),(4+q0,2.,2.)),((-.5*rate,0.,0.),(.5*rate,0.,0.)),Cell((20.,)*3))
    (root/'source-oscillator').mkdir(exist_ok=True)
    rows,atoms=reference(root/'source-oscillator',args.lmp,source,{},
        ['pair_style lepton 6','pair_coeff * * "'+expression+'"'],.0005,160)
    (root/'source-oscillator'/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    errors=np.zeros(4)
    for f,t,atom in zip(series,rows,atoms):
        errors=np.maximum(errors,[abs(f.charges[0]-(atom[1,1]-atom[0,1]-3)),
            abs(f.charge_velocities[0]-(atom[1,4]-atom[0,4])),abs(f.potential_energy-t[1]),abs(f.charge_kinetic_energy-t[2])])
    tolerance=(2e-8 if type(parent.electrostatics) is PPPM else 5e-10) if type(parent) is LongRangeQEq else 2e-10
    if max(errors)>tolerance:raise AssertionError(('source charge oscillator',name,errors,tolerance))
    continuation(root/'oscillator.npz',series)
    comparisons=[]
    for i in (0,80,160):
        state=replace(s,charges=series[i].charges)
        actual=parent.evaluate_equilibrated(state).energy
        if type(parent) in (CTIP,StreitzMintmire,LongRangeQEq):
            expected,_=source_energy(args,state,parent,root/('fixed-phase-'+str(i)))
        else:expected=float(independent_short_energy(state,parent))
        error=abs(actual-expected);comparisons.append(error)
        if error>2e-8:raise AssertionError(('fixed phase energy',name,error))
    ground=None
    if type(parent) in (QTPIE,RelativeQEq,SlaterQEq):
        neutral=replace(s,charges=(q0,-q0))
        neutral_parent=replace(parent,total_charge=0.)
        expected=source_minimum(args,neutral,neutral_parent,root/'source-minimum')
        ground=float(np.max(abs(np.asarray(neutral_parent.equilibrate(neutral))-expected)))
        if ground>2e-10:raise AssertionError(('source minimum',name,ground))
    # A separate moving-nuclei run exercises the geometry-dependent chi,
    # relaxed full lattice potential and all mechanical work components.
    continuations=[]
    moving=replace(s,masses=(1.,2.),velocities=((.01,-.02,.03),(-.02,.01,.01)))
    for kind,geometry in (('point',{}),('sphere',dict(radii=(.3,.4),angular_velocities=((.1,.2,.3),)*2)),
            ('body',dict(semiaxes=((.3,.4,.5),)*2,angular_momenta=((.01,.02,.03),)*2))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('axes',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy')))):
            frames=list(periodic_md(moving.positions,moving.velocities,moving.cell,masses=moving.masses,types=moving.types,
                charges=moving.charges,charge_velocities=moving.charge_velocities,potentials=[p],dt=.0001,steps=8,
                pressure=True,**geometry,**control))
            continuation(root/(kind+'-'+bath+'.npz'),frames)
            continuations.append(dict(kind=kind,bath=bath,frames=len(frames),exact_restart=True))
    result=dict(case=name,source_frames=len(series),source_oscillator_expression=expression,quadratic_coefficients=(a,b,c),
        energy_drifts=drifts,refinement_ratios=ratios,analytic_charge_errors=analytic,penalty_boundary_crossing=crossing,
        max_source_charge=float(errors[0]),max_source_charge_velocity=float(errors[1]),
        max_source_energy=float(errors[2]),max_source_charge_kinetic=float(errors[3]),
        fixed_phase_energy_errors=comparisons,source_ground_charge_error=ground,exact_restart=True,
        ensemble_continuations=continuations)
    if crossing:
        charges=[float(f.charges[0]) for f in series];result['charge_range']=(min(charges),max(charges))
        if not min(charges)<2<max(charges):raise AssertionError('CTIP control did not cross its soft bound')
    print(json.dumps(result),flush=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    for name in ('NiO.ctip','AlO.streitz'):shutil.copyfile(args.potentials/name,args.out/name)
    s=State((0,1),(1.,2.),((5.,5.,5.),(6.9,5.2,5.1)),((0.,)*3,)*2,Cell((26.,)*3),types=(1,2))
    definitions=[]
    for cls in (QTPIE,RelativeQEq):
        p=cls(((1,3.,25.,1.,.224),(2,7.,28.,1.2,.5434)),cutoff=8.,field=(.1,-.03,.02),total_charge=.1)
        definitions.append((cls.__name__,s,p,.15))
    for cls in (StreitzMintmire,SlaterQEq):
        for mode in cls.summations:
            p=cls.from_file(args.out/'AlO.streitz',cutoff=8.,alpha=.2,summation=mode,taper_width=2.,total_charge=.1)
            definitions.append((cls.__name__+'-'+mode,s,p,.15))
    p=CTIP.from_file(args.out/'NiO.ctip',cutoff=8.,total_charge=.1)
    definitions.extend((('CTIP-interior',s,p,.6),('CTIP-crossing',s,p,2.2)))
    for cls in (Ewald,PPPM):
        for slab in (False,True):
            cell=Cell((8.,9.,10.),periodic=(True,True,not slab))
            state=replace(s,positions=((1.,1.3,2.),(2.9,1.5,2.1)),cell=cell)
            options=dict(kmax=16) if cls is Ewald else dict(mesh=(32,32,48),order=8)
            p=LongRangeQEq(((1,-.4,3.),(2,.2,4.)),cls(cutoff=3.5,alpha=.3,dielectric=2.,
                neutralizing_background=True,slab_factor=3. if slab else None,**options),total_charge=.1)
            definitions.append((cls.__name__+('-slab' if slab else '-periodic'),state,p,.15))
    result=dict(python=platform.python_version(),numpy=np.__version__,cases=[run_case(args,*case) for case in definitions],
        potential_sha256={name:hashlib.sha256((args.out/name).read_bytes()).hexdigest() for name in ('NiO.ctip','AlO.streitz')},
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial KSPACE/EXTRA-PAIR/QEQ/REAXFF/LEPTON',
        conventions='Physical finite-inertia charges at frozen nuclear geometry have an independent one-coordinate '
        'Hamiltonian, encoded as an unchanged source Lepton pair with reduced mass M1+M2. Short-range coefficients '
        'come from independent manual expressions; lattice coefficients come from unchanged source Ewald energies. '
        'CTIP retains explicit piecewise-quadratic soft penalties and the crossing control traverses a bound. '
        'Source Slater/QTPIE/relative QEq are compared at neutral equilibrium minima only; their source fixes '
        'impose zero selected charge. Streitz source energies '
        'match directly; CTIP polynomial-erfc differences are accounted analytically; long-range atomic self '
        'energies are added explicitly, its real-space erfc polynomial difference is accounted analytically, '
        'and native FFT discretization differences are retained. Exact continuation '
        'checks also use moving nuclei, point/sphere/body mechanics and three nuclear ensembles.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
