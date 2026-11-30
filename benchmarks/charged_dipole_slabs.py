"""Charged slab multipoles against source Ewald plus finite-charge corrections."""

import argparse
from dataclasses import replace
import json
from math import fsum
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT,Cell,DipoleEwald,DipolePPPM,NoseHoover,State,evaluate,pressure_tensor
from matterweave.array_md import periodic_md
from matterweave.electrostatics import _ewald_geometry,_slab_correction
from benchmarks.dipoles import reference
from benchmarks.polar_electrostatics import resume,slab_system,source_correction


def finite_charge_correction(s,p):
    x,charges,arms = [],[],[]
    for center,q,mu in zip(s.positions,s.charges,p.space_dipoles(s)):
        magnitude = float(np.linalg.norm(mu))
        offset = np.asarray(mu)*(.01/magnitude) if magnitude else np.zeros(3)
        x.extend((center,np.asarray(center)+offset,np.asarray(center)-offset))
        charges.extend((q,magnitude/.02,-magnitude/.02))
        arms.extend((np.zeros(3),offset,-offset))
    cluster = State(range(len(x)),np.ones(len(x)),x,np.zeros((len(x),3)),s.cell,charges=charges)
    forces = [[0.,0.,0.] for _ in x]
    e = _slab_correction(_ewald_geometry(cluster,p.slab_factor),fsum(charges),p.dielectric,forces,None)
    forces = np.asarray(forces)
    center_forces = forces.reshape(-1,3,3).sum(axis=1)
    torques = np.cross(np.asarray(arms),forces).reshape(-1,3,3).sum(axis=1)
    return e,center_forces,torques


def oracle(s,p):
    energy,force,torque = finite_charge_correction(s,p)
    work = np.zeros(6)
    work[:2] = energy
    values = []
    h = 1e-4
    for sign in (-2,-1,1,2):
        factor = 1+sign*h
        x = np.array(s.positions)
        x[:,2] *= factor
        cell = replace(s.cell,lengths=(*s.cell.lengths[:2],s.cell.lengths[2]*factor))
        values.append(finite_charge_correction(replace(s,positions=x,cell=cell),p)[0])
    work[2] = -(values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
    work[4],work[5] = torque[:,1].sum(),-torque[:,0].sum()
    return energy,force,torque,work


def compare(args,label,s,p):
    padded = replace(s,cell=Cell((*s.cell.lengths[:2],s.cell.lengths[2]*p.slab_factor),s.cell.tilts))
    base = replace(p,slab_factor=None)
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),args.lmp,padded,base,.0001,0,ewald=True)
    result = evaluate(s,[p],virial=True)
    de,df,dt,dw = source_correction(padded,base)
    se,sf,st,sw = oracle(s,p)
    native_pressure = np.asarray(pressure_tensor(s,result))
    source_pressure = thermo[0,5:11]*padded.cell.volume/s.cell.volume
    errors = [abs(result.energy-thermo[0,1]-de-se),
        np.max(abs(np.asarray(result.forces)-atoms[0][:,7:10]-df-sf)),
        np.max(abs(np.asarray(result.torques)-atoms[0][:,16:19]-dt-st)),
        np.max(abs(native_pressure-source_pressure-(dw+sw)/s.cell.volume))]
    tolerance = 3e-8 if type(p) is DipolePPPM else 3e-11
    if max(errors) > tolerance:
        raise AssertionError((label,errors))
    row = dict(case=label,solver=type(p).__name__,total_charge=fsum(s.charges),
        corrected_energy=float(errors[0]),corrected_force=float(errors[1]),
        corrected_torque=float(errors[2]),corrected_pressure=float(errors[3]),
        native_energy=result.energy,finite_charge_slab_energy=se)
    print(json.dumps(row),flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    comparisons,dynamics = [],[]
    for tilted in (False,True):
        for sign in (-1,1):
            s = replace(slab_system(tilted),charges=tuple(sign*q for q in (.2,.2,.1,-.1)))
            for cls in (DipoleEwald,DipolePPPM):
                controls = dict(kmax=16) if cls is DipoleEwald else dict(mesh=(32,32,48),order=8)
                p = cls(3.5,((1,.02,.03,.04),(2,.03,-.01,.02)),alpha=.7,slab_factor=3.,
                        neutralizing_background=True,dielectric=2.,**controls)
                label = cls.__name__+('-tilted' if tilted else '-orthogonal')+('-positive' if sign > 0 else '-negative')
                comparisons.append(compare(args,label,s,p))
    s = replace(slab_system(),charges=(.2,.2,.1,-.1))
    for cls in (DipoleEwald,DipolePPPM):
        controls = dict(kmax=8) if cls is DipoleEwald else dict(mesh=(24,24,40),order=8)
        p = cls(3.5,((1,.02,.03,.04),(2,.03,-.01,.02)),alpha=.7,slab_factor=3.,
                neutralizing_background=True,**controls)
        for label,bath in (('nve',{}),('nvt',dict(nvt=NoseHoover(.02,.2))),
                           ('xy-pressure',dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy')))):
            drifts = []
            for dt,steps in ((.002,10),(.001,20)):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=dt,steps=steps,pressure=True,**bath))
                values = [f.extended_energy if bath else f.potential_energy+f.kinetic_energy for f in frames]
                drifts.append(max(abs(v-values[0]) for v in values))
            if drifts[1] > drifts[0]/3.4:
                raise AssertionError((cls.__name__,label,drifts))
            dynamics.append(dict(solver=cls.__name__,ensemble=label,energy_drifts=drifts,
                                 exact_restart=resume(args,cls.__name__+'-'+label,frames)))
    results = dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,dynamics=dynamics,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial KSPACE/DIPOLE',
        conventions='Source charged dipolar Ewald/disp slabs are rejected by that implementation. '
            'The reference here is explicitly source fully periodic Ewald in the same vacuum-extended cell '
            'plus an independent slab correction from a finite three-charge representation of each charged dipole. '
            'This correction includes the intrinsic-dipole second density moment. Source real erfc and reversed '
            'background-virial differences are accounted for separately. Pressure converts source extended '
            'volume to physical volume and includes the correction derivative. No claim of direct source '
            'charged-dipolar-slab compatibility is made.')
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
