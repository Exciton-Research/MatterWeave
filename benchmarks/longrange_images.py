"""Primitive-cell electrostatics and dipoles with complete real-image sums."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (PeriodicImages,Ewald,PPPM,DipoleCut,DipoleShiftedForce,DipoleEwald,
    State,Cell,evaluate,pressure_tensor,NoseHoover,AxisNPT,IsotropicNPT)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from matterweave.dipole_ewald import _pair
from matterweave.neighbors import image_pairs
from benchmarks.native_physics import reference
from benchmarks.dipoles import reference as polar_reference,aligned_state,snapshot


def erfc_difference(x):
    t = 1./(1.+.3275911*x)
    approximate = t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*exp(-x*x)
    return erfc(x)-approximate


def correction(state,inner):
    n = len(state.ids)
    energy,forces,torques,virial = 0.,np.zeros((n,3)),np.zeros((n,3)),np.zeros(6)
    multipoles = type(inner) is DipoleEwald
    moments = inner.space_dipoles(state) if multipoles else None
    for i,j,delta,squared in image_pairs(state,inner.cutoff):
        r = sqrt(squared)
        difference = erfc_difference(inner.alpha*r)
        if multipoles:
            b0 = difference/r
            b1 = b0/squared
            b2 = 3.*b1/squared
            b3 = 5.*b2/squared
            de,df,ti,tj = _pair(delta,state.charges[i],state.charges[j],moments[i],moments[j],
                               (b0,b1,b2,b3),inner.include_charge_charge)
            torques[i] += np.asarray(ti)/inner.dielectric
            torques[j] += np.asarray(tj)/inner.dielectric
        else:
            charge = state.charges[i]*state.charges[j]
            de = charge*difference/r
            # coul/long also rounds the 2/sqrt(pi) Gaussian coefficient.
            radial = charge*(difference+(2./sqrt(pi)-1.12837917)*inner.alpha*r*exp(-(inner.alpha*r)**2))/squared
            df = tuple(radial*d/r for d in delta)
        energy += de/inner.dielectric
        force = np.asarray(df)/inner.dielectric
        if i != j:
            forces[i] += force
            forces[j] -= force
        virial += np.array([delta[a]*force[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])
    if multipoles and inner.special_bonds is not None:
        indices = {pid:i for i,pid in enumerate(state.ids)}
        for (first,second),weight in inner.special_bonds._coul_weights.items():
            i,j = indices[first],indices[second]
            if i >= j or weight != 0.:
                continue
            delta = tuple(map(float,state.displacement(i,j)))
            squared = sum(v*v for v in delta)
            r = sqrt(squared)
            if r >= inner.cutoff:
                continue
            # Source dipole/long retains (screened-bare) force/torque
            # for weight zero, but its energy guard omits that term.
            gaussian = exp(-(inner.alpha*r)**2)/sqrt(pi)
            d0 = (erfc(inner.alpha*r)-erfc_difference(inner.alpha*r)-1.)/r
            d1 = (d0+2.*inner.alpha*gaussian)/squared
            d2 = (3.*d1+4.*inner.alpha**3*gaussian)/squared
            d3 = (5.*d2+8.*inner.alpha**5*gaussian)/squared
            missing = _pair(delta,state.charges[i],state.charges[j],moments[i],moments[j],
                            (d0,d1,d2,d3),inner.include_charge_charge)[0]
            energy += missing/inner.dielectric
    if not multipoles:
        # Standard source Ewald includes the background energy but omits
        # its diagonal virial. Native retains the energy derivative.
        background = -pi*sum(state.charges)**2/(2.*inner.alpha**2*state.cell.volume*inner.dielectric)
        virial[:3] += background
    return energy,forces,torques,virial


def state(skew=True,polar=False,single=False,background=False,wire=False):
    cell = Cell((1.2,1.4,1.7),(.3,.1,.2) if skew else (0.,)*3,
                periodic=(True,False,False) if wire else (True,True,True))
    n = 1 if single else 2
    return State(range(n),(1.,) if single else (1.,2.),((.2,.3,.4),) if single else ((.2,.3,.4),(.8,.9,1.)),
        ((.01,.02,.03),) if single else ((.01,.02,.03),(-.01,-.02,-.03)),cell,
        types=(1,)*n if single or polar else (1,2),
        charges=(0.,) if single and polar else (1.,) if single else (.2,-.1 if background else -.2),
        semiaxes=((.1,.1,.1),)*n if polar else None)


def digest(frames):
    result = hashlib.sha256()
    for frame in frames:
        for name in ('positions','velocities','forces','quaternions','angular_momenta','torques','pressure_tensor'):
            value = getattr(frame,name)
            if value is not None:
                result.update(np.asarray(value,dtype=float).tobytes())
        result.update(np.asarray((frame.potential_energy,frame.kinetic_energy),dtype=float).tobytes())
    return result.hexdigest()


def resume(args,name,frames):
    middle = (len(frames)-1)//2
    path = args.out/(name+'.npz')
    save_checkpoint(path,frames[middle])
    for a,b in zip(restart(path,steps=len(frames)-1-middle,pressure=True),frames[middle:]):
        for key in ('positions','velocities','forces','quaternions','angular_momenta','torques','npt_rates'):
            if getattr(a,key) is not None:
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
    fresh = name in ('mesh-32-analytic-orthogonal-nve','DipoleEwald-self-nve',
                    'molecular-ewald-zero-tilt-nve','molecular-dipole-zero-tilt-nve')
    if fresh:
        source = ('from matterweave.checkpoint import restart\n'
                  'from benchmarks.longrange_images import digest\nimport sys\n'
                  'print(digest(restart(sys.argv[1],steps=int(sys.argv[2]),pressure=True)))\n')
        completed = subprocess.run([sys.executable,'-c',source,str(path),str(len(frames)-1-middle)],
                                   text=True,capture_output=True,check=True,timeout=60)
        if completed.stdout.strip() != digest(frames[middle:]):
            raise AssertionError('fresh-process continuation differs: '+name)
    return fresh


def point_case(args,name,s,inner,bath='nve',steps=6):
    p,fixes,options = PeriodicImages(inner),[],{}
    if bath == 'nvt':
        options = dict(nvt=NoseHoover(.02,.2))
        fixes = ['unfix integrate','fix integrate all nvt temp .02 .02 .2 tchain 1','fix_modify integrate temp full']
    elif bath == 'npt':
        options = dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False))
        fixes = ['unfix integrate','fix integrate all npt temp .02 .02 .2 x .001 .001 1 y .001 .001 1 couple xy tchain 1 pchain 1 mtk no fixedpoint 0 0 0',
                 'fix_modify integrate temp full press tensor']
    commands = [f'pair_style coul/long {inner.cutoff:.17g}','pair_coeff * *','pair_modify table 0',
        'kspace_style ewald 1e-13',f'kspace_modify gewald {inner.alpha:.17g} kmax/ewald 7 7 7',
        f'dielectric {inner.dielectric:.17g}']
    topology,extra = {},{}
    if inner.special_bonds is not None:
        indices = {pid:i for i,pid in enumerate(s.ids)}
        topology = dict(bonds=[(indices[a],indices[b],1) for a,b in inner.special_bonds.bonds])
        commands += ['bond_style harmonic','bond_coeff * 0 1']
        extra = dict(special='special_bonds lj '+' '.join(map(str,inner.special_bonds.lj))+
                     ' coul '+' '.join(map(str,inner.special_bonds.coul)))
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),args.lmp,s,topology,commands,.0001,steps,fixes=fixes,
                                      record_cells=True,independent_thermo=True,**extra)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=[p],dt=.0001,steps=steps,pressure=True,**options))
    raw,matched = np.zeros(7),np.zeros(3)
    for f,t,a,cell in zip(frames,thermo,atoms,cells):
        raw = np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(f.settings.box)-cell.lengths))])
        source = replace(s,positions=a[:,1:4],velocities=a[:,4:7],cell=cell)
        r = evaluate(source,[p],virial=True)
        de,df,dt,dw = correction(source,inner)
        matched = np.maximum(matched,[abs(r.energy-t[1]-de),np.max(abs(np.asarray(r.forces)-a[:,7:10]-df)),
            np.max(abs(np.asarray(pressure_tensor(source,r))-t[5:11]-dw/cell.volume))])
    tolerance = 2e-8 if type(inner) is PPPM else 2e-12
    if np.max(matched) > tolerance or np.max(raw[[0,1,4,6]]) > 2e-7:
        raise AssertionError((name,raw,matched))
    fresh = resume(args,name+'-'+bath,frames)
    result = dict(case=name,ensemble=bath,solver=type(inner).__name__,particles=len(s.ids),frames=len(frames),exact_restart=True,
        **dict(zip(('raw_position','raw_velocity','raw_force','raw_energy','raw_kinetic','raw_pressure','raw_lengths'),map(float,raw))),
        corrected_same_state_energy=float(matched[0]),corrected_same_state_force=float(matched[1]),
        corrected_same_state_pressure=float(matched[2]))
    if fresh:
        result['fresh_process_restart'] = True
    if inner.special_bonds is not None:
        result.update(coul_weights=inner.special_bonds.coul,topology_bonds=len(inner.special_bonds.bonds))
    print(json.dumps(result),flush=True)
    return result


def polar_case(args,name,s,inner,bath='nve'):
    p = PeriodicImages(inner)
    nvt = NoseHoover(.02,.2) if bath == 'nvt' else None
    npt = IsotropicNPT(.02,.001,.2,1.,mtk=False) if bath == 'npt' else None
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = polar_reference(Path(tmp),args.lmp,s,inner,.0001,6,nvt=nvt,npt=npt,
            ewald=type(inner) is DipoleEwald,shifted=type(inner) is DipoleShiftedForce)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,types=s.types,
        semiaxes=s.semiaxes,potentials=[p],dt=.0001,steps=6,pressure=True,nvt=nvt,npt=npt))
    raw,matched = np.zeros(9),np.zeros(4)
    for f,t,a,cell in zip(frames,thermo,atoms,cells):
        current = snapshot(f,s)
        raw = np.maximum(raw,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),np.max(abs(f.torques-a[:,16:19])),abs(f.potential_energy-t[1]),
            abs(f.kinetic_energy-t[2]-t[3]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),
            np.max(abs(np.asarray(inner.space_dipoles(current))-a[:,10:13])),
            np.max(abs(np.asarray(current.cell.vectors)-cell.vectors))])
        source = aligned_state(s,inner,a,cell)
        r = evaluate(source,[p],virial=True)
        de,df,dt,dw = correction(source,inner) if type(inner) is DipoleEwald else (0.,0.,0.,0.)
        matched = np.maximum(matched,[abs(r.energy-t[1]-de),np.max(abs(np.asarray(r.forces)-a[:,7:10]-df)),
            np.max(abs(np.asarray(r.torques)-a[:,16:19]-dt)),
            np.max(abs(np.asarray(pressure_tensor(source,r))-t[5:11]-dw/cell.volume))])
    if np.max(matched) > 2e-11 or np.max(raw[[0,1,5,7,8]]) > 2e-6:
        raise AssertionError((name,raw,matched))
    fresh = resume(args,name+'-'+bath,frames)
    result = dict(case=name,ensemble=bath,solver=type(inner).__name__,particles=len(s.ids),frames=len(frames),exact_restart=True,
        **dict(zip(('raw_position','raw_velocity','raw_force','raw_torque','raw_energy','raw_kinetic','raw_pressure','raw_dipole','raw_cell'),map(float,raw))),
        **dict(zip(('corrected_same_state_energy','corrected_same_state_force','corrected_same_state_torque','corrected_same_state_pressure'),map(float,matched))))
    if fresh:
        result['fresh_process_restart'] = True
    if inner.special_bonds is not None:
        result.update(coul_weights=inner.special_bonds.coul,topology_bonds=len(inner.special_bonds.bonds),
                      source_zero_weight_energy_omission=any(w == 0. for w in inner.special_bonds._coul_weights.values()))
    print(json.dumps(result),flush=True)
    return result


def analytic():
    crystal = State((0,1),(1.,1.),((0.,0.,0.),(1.,1.,1.)),((0.,)*3,)*2,Cell((2.,)*3),charges=(1.,-1.))
    expected = -1.76267477307099/sqrt(3.)
    records = []
    for alpha in (1.,1.5,2.):
        r = evaluate(crystal,[PeriodicImages(Ewald(cutoff=6.5/alpha,alpha=alpha,kmax=8))],virial=True)
        records.append(dict(check='cscl-ewald',alpha=alpha,energy_error=abs(r.energy-expected),
            virial_trace_error=abs(sum(r.virial[:3])-r.energy)))
    for mesh in (12,24,32,48):
        shifted = replace(crystal,positions=tuple(tuple(v+d for v,d in zip(row,(.13,.27,.39))) for row in crystal.positions))
        r = evaluate(shifted,[PeriodicImages(PPPM(cutoff=4.5,alpha=1.5,mesh=(mesh,)*3,order=8))],virial=True)
        records.append(dict(check='cscl-mesh',mesh=mesh,energy_error=abs(r.energy-expected),
            max_force=float(np.max(np.abs(r.forces)))))
    s = replace(state(polar=True,single=True),cell=Cell((1.2,)*3))
    for a in (.8,1.3,1.8):
        p = DipoleEwald(6.5/a,((1,.2,-.3,.4),),alpha=a,kmax=7)
        r = evaluate(s,[PeriodicImages(p)],virial=True)
        exact = -2.*pi*(.2**2+.3**2+.4**2)/(3.*1.2**3)
        records.append(dict(check='cubic-dipole',alpha=a,energy_error=abs(r.energy-exact),
            virial_trace_error=abs(sum(r.virial[:3])-3*r.energy),max_torque=float(np.max(np.abs(r.torques)))))
    direct = [r for r in records if r['check'] != 'cscl-mesh']
    meshes = [r for r in records if r['check'] == 'cscl-mesh']
    if (max(r['energy_error'] for r in direct) > 3e-14 or
            meshes[-1]['energy_error'] > 1e-9 or meshes[-1]['max_force'] > 1e-7 or
            meshes[-1]['energy_error'] > meshes[0]['energy_error']/10.):
        raise AssertionError(records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    solvers = [(f'ewald-{a}',Ewald(cutoff=3.5,alpha=a,kmax=7)) for a in (.8,1.3,1.8)]
    solvers += [(f'mesh-{size}-{method}',PPPM(cutoff=3.5,alpha=1.3,mesh=(size,)*3,order=8,differentiation=method))
                for size in (16,32) for method in ('analytic','ik')]
    for label,inner in solvers:
        for skew in (False,True):
            for bath in ('nve','nvt'):
                records.append(point_case(args,label+('-tilt' if skew else '-orthogonal'),state(skew),inner,bath))
        if label in ('ewald-1.3','mesh-32-analytic'):
            records.append(point_case(args,label+'-piston',state(False),inner,'npt'))
            for skew in (False,True):
                records.append(point_case(args,label+'-background'+('-tilt' if skew else '-orthogonal'),
                    state(skew,background=True),replace(inner,neutralizing_background=True),steps=0))
    for cls in (DipoleCut,DipoleShiftedForce,DipoleEwald):
        inner = cls(3.5,((1,.02,-.03,.04),),**(dict(alpha=1.3,kmax=5) if cls is DipoleEwald else {}))
        for skew in (False,True):
            for bath in ('nve','nvt'):
                records.append(polar_case(args,cls.__name__+('-tilt' if skew else '-orthogonal'),state(skew,polar=True),inner,bath))
        for bath in ('nve','nvt'):
            records.append(polar_case(args,cls.__name__+'-self',state(polar=True,single=True),inner,bath))
        if cls is not DipoleEwald:
            records.append(polar_case(args,cls.__name__+'-wire',state(False,polar=True,wire=True),inner))
        if cls is not DipoleCut:
            records.append(polar_case(args,cls.__name__+'-piston',state(False,polar=True),inner,'npt'))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,analytic=analytic(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial KSPACE/DIPOLE',
        conventions='Raw source trajectory differences are retained. Separate same-state comparisons correct the interior erfc polynomial and rounded Gaussian coefficient in coul/long; dipole/long requires only the erfc kernel correction. Standard source Ewald omits background diagonal virial; add its energy derivative for background static comparisons. PPPM controls use source direct Ewald and record mesh approximation error. Finite dipole cut/SF comparisons use their unmodified source styles without corrections. Source dipole DLM and native rigid-rotor splitting can differ in trajectories. Pressure controls disable MTK in both engines and use translational pressure. Native self images have zero center force and retain both dipole torque endpoints; real-image sums do not multiply reciprocal/self/background terms.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
