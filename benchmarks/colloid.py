"""Integrated colloid pair source trajectories and independent volume integrals."""

import argparse
from dataclasses import replace
import json
from math import pi
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,Colloid,IsotropicNPT,NoseHoover,PeriodicImages,State,evaluate
from matterweave.array_md import periodic_md
from benchmarks.mixed_aspheres import continuation
from benchmarks.native_physics import reference


def coefficients(A,sigma,d1,d2,cutoff=4.):
    return ((1,1,A,sigma,d1,d1,cutoff),(1,2,A,sigma,d1,d2,cutoff),(2,2,A,sigma,d2,d2,cutoff))


def configuration(radius):
    return State((0,1),(1.,2.),((1.,2.,3.),(1.+radius,2.,3.)),
        ((.02,-.03,.01),(-.01,.02,-.03)),Cell((12.,13.,14.),(.4,-.3,.2)),types=(1,2))


def compare(args,name,s,p,images=False):
    pair=p.pair if images else p
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    commands=['pair_style colloid '+str(pair.cutoff)]
    commands += ['pair_coeff '+' '.join(format(x,'.17g') if isinstance(x,float) else str(x) for x in row)
                 for row in pair.coefficients]
    if pair.cutoff_mode=='energy_shift':commands.append('pair_modify shift yes')
    dt,steps=.0001,10
    rows,atoms=reference(root,args.lmp,s,{},commands,dt,steps)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=dt,steps=steps,pressure=True))
    raw=np.zeros(5);same=np.zeros(3)
    for f,row,a in zip(frames,rows,atoms):
        raw=np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
        snapshot=replace(s,positions=a[:,1:4],velocities=a[:,4:7])
        actual=evaluate(snapshot,[p],virial=True)
        kinetic=[sum(m*v[i]*v[j] for m,v in zip(s.masses,snapshot.velocities))
            for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
        same=np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.asarray(actual.forces)-a[:,7:10])),
            np.max(abs((np.asarray(actual.virial)+kinetic)/s.cell.volume-row[5:11]))])
    if max(raw)>2e-11 or max(same)>2e-11:
        raise AssertionError(('colloid source',name,raw,same))
    continuation(args.out/(name+'.npz'),frames)
    record=dict(case=name,frames=len(frames),exact_restart=True,images=images,
        **dict(zip(('raw_position','raw_velocity','raw_force','raw_energy','raw_pressure'),map(float,raw))),
        **dict(zip(('same_energy','same_force','same_pressure'),map(float,same))))
    print(json.dumps(record),flush=True);return record


def volume_integral(A,sigma,a,b,r,n):
    # Uniform sphere density 6/(pi*sigma^3) makes the integrated LJ kernel
    # use the same Hamaker A in the solvent and volume-integrated formulas.
    if not a and not b:
        t=(sigma/r)**6;return A/36*t*(t-1)
    if not a:a,b=b,a
    node,weight=np.polynomial.legendre.leggauss(n)
    bound=b if b else a
    t=.5*bound*(node+1)
    radii=np.sqrt(r*r+t[:,None]**2-2*r*t[:,None]*node[None,:])
    if b:
        den=a*a-radii*radii
        polynomial=5*a**6+45*a**4*radii**2+63*a*a*radii**4+15*radii**6
        values=2*a**3*sigma**3*A/(9*den**3)*(1-polynomial*sigma**6/(15*den**6))
    else:
        ratio=(sigma/radii)**6;values=A/36*ratio*(ratio-1)
    integral=2*pi*.5*bound*np.sum(weight[:,None]*t[:,None]**2*weight[None,:]*values)
    return float(6/(pi*sigma**3)*integral)


def oracle(A,sigma,d1,d2,r):
    a,b=d1/2,d2/2
    p=Colloid(coefficients(A,sigma,d1,d2,cutoff=2*r))
    s=replace(configuration(r),cell=None)
    actual=evaluate(s,[p]);reference=volume_integral(A,sigma,a,b,r,96)
    coarse=volume_integral(A,sigma,a,b,r,64)
    h=1e-4
    energies=[volume_integral(A,sigma,a,b,r+k*h,96) for k in (-2,-1,1,2)]
    slope=(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
    force_error=abs(actual.forces[1][0]+slope)
    if abs(actual.energy-reference)>3e-12 or abs(reference-coarse)>3e-12 or force_error>3e-9:
        raise AssertionError(('colloid volume integral',d1,d2,r,actual.energy,reference,coarse,force_error))
    row=dict(A=A,sigma=sigma,diameters=[d1,d2],radius=r,nodes=[64,96],
        energy_difference=abs(actual.energy-reference),quadrature_difference=abs(reference-coarse),
        force_difference=force_error)
    print(json.dumps(row),flush=True);return row


def refinement(args,index,p,r):
    s=configuration(r);drifts=[]
    for dt in (.002,.001,.0005):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=[p],dt=dt,steps=round(.04/dt),pressure=True))
        energy=lambda f:f.potential_energy+f.kinetic_energy
        drifts.append(max(abs(energy(f)-energy(frames[0])) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.3<r<4.7 for r in ratios):raise AssertionError(('colloid refinement',index,drifts,ratios))
    for name,extra in (('nvt',dict(nvt=NoseHoover(.1,.3))),
        ('npt',dict(npt=IsotropicNPT(temperature=.1,pressure=.001,tdamp=.3,pdamp=.7)))):
        frames=list(periodic_md(s.positions,s.velocities,Cell(s.cell.lengths),masses=s.masses,types=s.types,
            potentials=[p],dt=.0001,steps=10,pressure=True,**extra))
        continuation(args.out/('model'+str(index)+'-'+name+'.npz'),frames)
    row=dict(model=index,dt=[.002,.001,.0005],duration=.04,max_energy_drifts=drifts,
        refinement_ratios=ratios,nvt_exact_restart=True,npt_exact_restart=True)
    print(json.dumps(row),flush=True);return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    records=[];oracles=[];refinements=[]
    for index,parameters in enumerate(((2.,.35,0.,0.,.8),(.7,.3,0.,1.2,1.1),
        (.4,.3,1.2,1.2,1.5),(.5,.3,.8,1.6,1.6),(-.2,.3,.6,1.2,1.3)),1):
        A,sigma,d1,d2,r=parameters
        p=Colloid(coefficients(A,sigma,d1,d2))
        for mode in ('none','energy_shift'):
            pair=replace(p,cutoff_mode=mode)
            for name,cell in (('orthogonal',Cell((12.,13.,14.))),('triclinic',configuration(r).cell),
                ('partial',Cell((12.,13.,14.),(.4,-.3,.2),(True,False,True)))):
                records.append(compare(args,'model'+str(index)+'-'+mode+'-'+name,replace(configuration(r),cell=cell),pair))
        oracles.append(oracle(*parameters))
        refinements.append(refinement(args,index,p,r))
    one=State((0,),(1.,),((.2,.3,.4),),((.01,.02,-.01),),Cell((2.,)*3))
    for mode in ('none','energy_shift'):
        p=PeriodicImages(Colloid(((1,1,.7,.3,.8,.8,2.8),),cutoff_mode=mode))
        records.append(compare(args,'primitive-'+mode,one,p,True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial COLLOID',
        comparisons=records,volume_integrals=oracles,energy_refinement=refinements,
        conventions='All three exact integrated LJ sphere/solvent branches, unequal sizes and negative '
        'Hamaker amplitudes use explicit complete pair tables with fixed interaction diameters. None and '
        'energy-shift cutoffs are matched against unchanged source, including primitive-cell self images. '
        'Independent 64/96-node radial/angular Gauss integrals of an LJ point kernel or the independently '
        'written integrated point/sphere kernel verify sphere volume energies; finite differences of these '
        'independent integrals verify radial forces. Native sphere/sphere energies and analytic derivatives '
        'retain enough internal precision for the cancellation in the closed-form integral. Five NVE '
        'refinements and 42 exact NVE/NVT/NPT continuations are retained.'),indent=2)+'\n')


if __name__=='__main__':
    main()
