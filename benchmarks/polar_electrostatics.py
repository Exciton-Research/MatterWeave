"""Dipolar FFT and slab validation against unchanged LAMMPS direct Ewald."""

import argparse
from dataclasses import replace
import json
from math import erfc,exp,fsum,pi,sqrt
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import (AxisNPT,Cell,DipoleEwald,DipolePPPM,NoseHoover,PeriodicImages,
                         SpecialBonds,State,evaluate,pressure_tensor)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.dipole_ewald import _pair
from matterweave.neighbors import neighbor_pairs
from benchmarks.dipoles import aligned_state,reference,snapshot,system as material


def slab_system(tilted=False):
    return State(range(4),(1.,2.,1.,2.),
        ((1.,1.,.5),(2.3,1.6,1.4),(1.5,3.7,2.2),(4.2,3.5,3.3)),
        ((.01,0.,0.),(-.01,.003,.002),(0.,-.01,.003),(.004,0.,-.01)),
        Cell((8.,9.,4.),(.4 if tilted else 0.,0.,0.),(True,True,False)),
        types=(1,2,1,2),charges=(.2,-.2,.1,-.1),semiaxes=((.5,.5,.5),)*4,
        quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3),(.8,.2,.1,-.2),(.9,-.2,.1,.3)),
        angular_momenta=((.001,.002,.003),(-.001,.003,.001),(.002,-.001,.003),(-.002,.003,.001)))


def source_correction(s,p):
    moments = p.space_dipoles(s)
    energy,forces,torques,work = 0.,np.zeros((len(s.ids),3)),np.zeros((len(s.ids),3)),np.zeros(6)
    for i,j,delta,squared in neighbor_pairs(s,p.cutoff):
        r = sqrt(squared)
        x = p.alpha*r
        t = 1./(1.+.3275911*x)
        polynomial = t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-x*x)
        b0 = (erfc(x)-polynomial)/r
        b1,b2,b3 = b0/squared,3*b0/squared**2,15*b0/squared**3
        de,df,ti,tj = _pair(delta,s.charges[i],s.charges[j],moments[i],moments[j],(b0,b1,b2,b3),True)
        energy += de/p.dielectric
        force = np.asarray(df)/p.dielectric
        forces[i] += force
        forces[j] -= force
        torques[i] += np.asarray(ti)/p.dielectric
        torques[j] += np.asarray(tj)/p.dielectric
        work += [delta[a]*force[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
    if p.slab_factor is not None:
        mq = fsum(q*x[2] for q,x in zip(s.charges,s.positions))
        polar = np.sum(moments,axis=0)
        total = mq+polar[2]
        c = 2*pi/(s.cell.volume*p.slab_factor*p.dielectric)
        e = c*total**2
        work += (e,e,e-2*c*mq*total,0.,2*c*total*polar[0],2*c*total*polar[1])
    else:
        # ewald/disp subtracts a negative background virial_self, reversing
        # its sign relative to the derivative of its negative energy.
        bg = -pi*fsum(s.charges)**2/(2*p.alpha**2*s.cell.volume*p.dielectric)
        work[:3] += 2*bg
    return energy,forces,torques,work


def resume(args,label,frames):
    mid = (len(frames)-1)//2
    path = args.out/(label+'.npz')
    save_checkpoint(path,frames[mid])
    continued = list(restart(path,steps=len(frames)-1-mid,pressure=True))
    if len(continued) != len(frames)-mid:
        raise AssertionError('restart count')
    for a,b in zip(continued,frames[mid:]):
        for name in ('positions','velocities','forces','quaternions','angular_momenta','torques','npt_rates'):
            if getattr(a,name) is not None:
                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        for name in ('potential_energy','kinetic_energy','pressure_tensor','extended_energy','chain_state'):
            if getattr(a,name) != getattr(b,name):
                raise AssertionError((label,name))
    return True


def compare(args,label,s,p,*,steps=0,nvt=None):
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),args.lmp,s,p,.0002,steps,ewald=True,nvt=nvt)
    options = dict(masses=s.masses,types=s.types,charges=s.charges,semiaxes=s.semiaxes,
                   quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=[p])
    start = perf_counter()
    frames = list(periodic_md(s.positions,s.velocities,s.cell,dt=.0002,steps=steps,
                              pressure=True,nvt=nvt,**options))
    elapsed = perf_counter()-start
    raw,corrected = np.zeros(6),np.zeros(4)
    for f,t,a,cell in zip(frames,thermo,atoms,cells):
        raw = np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),np.max(abs(f.torques-a[:,16:19])),
            abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
        same = aligned_state(s,p,a,cell)
        result = evaluate(same,[p],virial=True)
        de,df,dt,dw = source_correction(same,p)
        corrected = np.maximum(corrected,[abs(result.energy-t[1]-de),
            np.max(abs(np.asarray(result.forces)-a[:,7:10]-df)),
            np.max(abs(np.asarray(result.torques)-a[:,16:19]-dt)),
            np.max(abs(np.asarray(pressure_tensor(same,result))-t[5:11]-dw/cell.volume))])
    tolerance = 3e-6 if type(p) is DipolePPPM else 3e-11
    if np.max(corrected) > tolerance or np.max(raw[:2]) > 2e-6:
        raise AssertionError((label,raw,corrected))
    row = dict(case=label,solver=type(p).__name__,slab_factor=p.slab_factor,particles=len(s.ids),
        frames=len(frames),native_seconds=elapsed,
        **dict(zip(('raw_position','raw_velocity','raw_force','raw_torque','raw_energy','raw_pressure'),map(float,raw))),
        **dict(zip(('corrected_energy','corrected_force','corrected_torque','corrected_pressure'),map(float,corrected))))
    if isinstance(p,DipolePPPM):
        row.update(mesh=p.mesh,order=p.order,differentiation=p.differentiation)
    if steps:
        row['exact_restart'] = resume(args,label,frames)
    print(json.dumps(row),flush=True)
    return row


def independent(args):
    # Converge toward the analytic conducting cubic single-dipole energy,
    # using real self images as well as reciprocal images.
    s = State((71,),(1.,),((.23,.37,.41),),((0.,0.,0.),),Cell((2.,)*3),semiaxes=((.5,)*3,))
    expected = -2*pi*(.2**2+.3**2+.4**2)/(3*8)
    convergence = []
    for m in (12,24,40):
        p = PeriodicImages(DipolePPPM(3.53,((1,.2,-.3,.4),),alpha=1.3,mesh=(m,)*3,order=8))
        r = evaluate(s,[p],virial=True)
        convergence.append(dict(mesh=m,energy_error=abs(r.energy-expected),
            force_error=float(np.max(abs(np.asarray(r.forces)))),
            torque_error=float(np.max(abs(np.asarray(r.torques))))))
    if convergence[-1]['energy_error'] > 2e-10 or convergence[-1]['energy_error'] >= convergence[0]['energy_error']:
        raise AssertionError('Lorentz energy convergence')
    # NVE/NVT and conservative xy pressure work must converge in timestep.
    s = slab_system()
    p = DipolePPPM(3.5,((1,.02,.03,.04),(2,.03,-.01,.02)),alpha=.7,
                   slab_factor=3.,mesh=(24,24,40),order=8)
    controls = ({},dict(nvt=NoseHoover(.02,.2)),
                dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy')))
    dynamics = []
    for label,bath in zip(('nve','nvt','xy-pressure'),controls):
        drifts = []
        for dt,steps in ((.002,10),(.001,20)):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=[p],dt=dt,steps=steps,pressure=True,**bath))
            values = [f.extended_energy if bath else f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(e-values[0]) for e in values))
        if drifts[1] > drifts[0]/3.5:
            raise AssertionError((label,'energy convergence',drifts))
        dynamics.append(dict(ensemble=label,timesteps=(.002,.001),energy_drifts=drifts,
                             exact_restart=resume(args,'native-slab-'+label,frames)))
    # Small, explicitly bounded timings compare complete evaluations, not
    # an FFT alone. The real pair loop remains a reference implementation.
    s,base = material()
    s = replace(s,charges=(0.,)*len(s.ids))
    p = DipolePPPM(base.cutoff,base.dipoles,alpha=.6,mesh=(32,)*3,order=8)
    direct = DipoleEwald(p.cutoff,p.dipoles,alpha=p.alpha,kmax=12)
    timing = []
    for model in (direct,p):
        samples = []
        for _ in range(3):
            start = perf_counter()
            evaluate(s,[model],virial=True)
            samples.append(perf_counter()-start)
        timing.append(dict(solver=type(model).__name__,particles=len(s.ids),
                           median_seconds=median(samples),samples_seconds=samples))
    return dict(lorentz_convergence=convergence,dynamics=dynamics,timings=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    s,base = material()
    charges = list(s.charges)
    charges[-1] = -fsum(charges[:-1])
    s = replace(s,charges=charges)
    for label,state,dipoles,bg in (
        ('mixed-tilted',s,base.dipoles,False),
        ('mixed-orthogonal',replace(s,cell=Cell(s.cell.lengths)),base.dipoles,False),
        ('pure-dipoles',replace(s,charges=(0.,)*len(s.ids)),base.dipoles,False),
        ('charges-only',s,((1,0.,0.,0.),(2,0.,0.,0.)),False),
        ('background',replace(s,charges=(.1,)*len(s.ids)),base.dipoles,True)):
        for size in (24,40):
            for mode in ('analytic','ik'):
                p = DipolePPPM(base.cutoff,dipoles,alpha=.6,mesh=(size,)*3,order=8,
                    dielectric=2.,neutralizing_background=bg,differentiation=mode)
                records.append(compare(args,f'{label}-{size}-{mode}',state,p))
    for slab in (False,True):
        for tilted in (False,True):
            state = slab_system(tilted)
            if not slab:
                state = replace(state,cell=Cell((8.,9.,12.),(.4,-.2,.3) if tilted else (0.,)*3))
            label = ('slab' if slab else 'periodic')+('-tilted' if tilted else '-orthogonal')
            for solver in (DipoleEwald,DipolePPPM):
                parameters = dict(kmax=18) if solver is DipoleEwald else dict(mesh=(32,32,48),order=8)
                p = solver(3.5,((1,.02,.03,.04),(2,.03,-.01,.02)),alpha=.7,
                           slab_factor=3. if slab else None,**parameters)
                for bath in ('nve','nvt'):
                    records.append(compare(args,label+'-'+solver.__name__+'-'+bath,state,p,steps=6,
                        nvt=NoseHoover(.02,.2) if bath == 'nvt' else None))
                special = SpecialBonds(((0,1),),(1.,)*3,(.25,1.,1.))
                records.append(compare(args,label+'-'+solver.__name__+'-molecular',state,
                                       replace(p,special_bonds=special)))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        independent=independent(args),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial KSPACE/DIPOLE',
        conventions='All source runs use unchanged ewald/disp/dipole and lj/cut/dipole/long. '
            'Raw differences are preserved. Same-state corrections account for the source real erfc polynomial, '
            'its reversed background diagonal virial and omitted slab cell work. Native conservative quaternion '
            'integration and source sphere DLM have distinct finite-timestep splitting. Dipolar slabs require '
            'neutrality; nonneutral dipolar slab extensions are intentionally rejected. Native mesh Green '
            'functions and analytic interpolation differ from source PPPM; source direct Ewald supplies the reference.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
