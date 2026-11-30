"""Ewald polarization minima, exact real-kernel correction and FFT convergence."""

import argparse
from dataclasses import replace
import json
from math import fsum,pi
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (Cell,DipoleEwald,DipoleField,DipolePPPM,InducedDipoles,NoseHoover,
    PeriodicImages,PolarizableQEq,SpecialBonds,State,TriclinicNPT,evaluate,pressure_tensor)
from matterweave.array_md import periodic_md
from matterweave.rotation import quaternion
from benchmarks.dipoles import reference
from benchmarks.longrange_images import correction
from benchmarks.neural_network import continuation
from benchmarks.charged_dipole_slabs import oracle as finite_charge_slab


def system(slab=False,charged=False,primitive=False):
    cell = (Cell((2.4,2.6,2.8),(.2,.1,-.1)) if primitive else
            Cell((8.,8.,4. if slab else 8.),(.3,0.,0.) if slab else (.3,-.2,.1),(True,True,not slab)))
    positions = ((.2,.3,.4),(1.1,.9,.7)) if primitive else ((2.,2.,1.3),(3.4,2.5,2.7))
    return State((0,1),(1.,2.),positions,((.01,.02,.03),(-.02,.01,.01)),cell,types=(1,2),
        charges=(.2,-.1 if charged else -.2),semiaxes=((.5,.6,.7),(.6,.5,.7)),
        quaternions=(quaternion((.9,.1,.2,.3)),quaternion((.4,.3,.2,.1))),
        angular_momenta=((.01,.02,.03),(-.01,.01,.02)))


def minimum(probe,count,corrected):
    energy = lambda v:probe(v)['corrected_energy' if corrected else 'raw_energy']
    zero = np.zeros(count)
    baseline = energy(zero)
    gradient,matrix,plus = np.zeros(count),np.zeros((count,count)),[]
    for i in range(count):
        v = zero.copy()
        v[i] = 1.
        up,down = energy(v),energy(-v)
        gradient[i] = (up-down)/2
        matrix[i,i] = up+down-2*baseline
        plus.append(up)
    for i in range(count):
        for j in range(i):
            v = zero.copy()
            v[i] = v[j] = 1.
            matrix[i,j] = matrix[j,i] = energy(v)-plus[i]-plus[j]+baseline
    if np.linalg.eigvalsh(matrix)[0] <= 0:
        raise AssertionError('source joint quadratic is not positive')
    return np.linalg.solve(matrix,-gradient),matrix


def compare(args,name,s,base,joint,wrapped=False):
    alpha = ((1,.03,.04,.05),(2,.02,.035,.04))
    field = (.02,-.01,.03)
    alphas,permanent = {r[0]:r[1:] for r in alpha},{r[0]:r[1:] for r in base.dipoles}
    variables = [(i,a,v) for i,t in enumerate(s.types) for a,v in enumerate(alphas[t])]
    target = sum(s.charges)
    count = len(variables)+int(joint)
    probes = {}
    unique = replace(s,types=(1,2))

    def probe(values):
        key = tuple(map(float,values))
        if key in probes:
            return probes[key]
        moments = [list(permanent[t]) for t in s.types]
        for (i,a,_),v in zip(variables,values[:6]):
            moments[i][a] += v
        charges = (values[6],target-values[6]) if joint else s.charges
        state = replace(unique,charges=charges)
        pair = replace(base,dipoles=tuple((i+1,*row) for i,row in enumerate(moments)))
        loading = DipoleField(field,pair.dipoles,virial_mode='position')
        composite = pair.slab_factor is not None and abs(fsum(charges)) > 1e-12
        source_state,source_pair = state,pair
        se,sf,st,sw = 0.,np.zeros((2,3)),np.zeros((2,3)),np.zeros(6)
        if composite:
            source_state = replace(state,cell=Cell((*state.cell.lengths[:2],state.cell.lengths[2]*pair.slab_factor),state.cell.tilts))
            source_pair = replace(pair,slab_factor=None)
            se,sf,st,sw = finite_charge_slab(state,pair)
        with TemporaryDirectory() as tmp:
            rows,atoms,cells = reference(Path(tmp),args.lmp,source_state,source_pair,.0001,0,field=loading,ewald=True)
        de,df,dt,dw = correction(source_state,source_pair)
        if composite:
            background = -pi*fsum(charges)**2/(2*pair.alpha**2*source_state.cell.volume*pair.dielectric)
            dw[:3] += 2*background
        local = sum(.5*v*v/a for (_,_,a),v in zip(variables,values[:6]))
        if joint:
            local += -.3*charges[0]+.3*charges[1]+2*charges[0]**2+2.5*charges[1]**2
        row,atoms,cell = rows[0],atoms[0],cells[0]
        raw_pressure = row[5:11]*cell.volume/s.cell.volume+sw/s.cell.volume
        mechanical = raw_pressure.copy()
        force = np.asarray(charges)[:,None]*field
        work = np.asarray(s.positions).T@force
        mechanical[3:] += np.asarray([work[a,b]-work[b,a] for a,b in ((0,1),(0,2),(1,2))])/s.cell.volume
        conservative = mechanical+dw/s.cell.volume
        if pair.slab_factor is not None and not composite:
            # Source neutral slab correction updates energy/force/torque but
            # omits the global slab virial. Retain that reported difference
            # and independently check conservative work via finite charges.
            conservative = conservative+finite_charge_slab(state,pair)[3]/s.cell.volume
        result = dict(raw_energy=row[1]+se+local,corrected_energy=row[1]+se+local+de,
            raw_force=atoms[:,7:10]+sf,corrected_force=atoms[:,7:10]+sf+df,
            raw_torque=atoms[:,16:19]+st,corrected_torque=atoms[:,16:19]+st+dt,
            raw_pressure=raw_pressure,corrected_pressure=mechanical+dw/s.cell.volume,
            conservative_pressure=conservative)
        probes[key] = result
        return result

    expected,matrix = minimum(probe,count,True)
    raw,_ = minimum(probe,count,False)
    records = []
    for mesh in (None,(16,16,32),(24,24,48),(32,32,64)):
        kernel = base if mesh is None else DipolePPPM(base.cutoff,base.dipoles,alpha=base.alpha,
            mesh=mesh,order=8,special_bonds=base.special_bonds,
            neutralizing_background=base.neutralizing_background,slab_factor=base.slab_factor)
        if wrapped:
            kernel = PeriodicImages(kernel)
        polar = InducedDipoles(alpha,kernel,field=field)
        p = PolarizableQEq(((1,-.3,4.),(2,.3,5.)),polar,total_charge=target) if joint else polar
        charges = p.solve(s).charges if joint else s.charges
        solved = polar.solve(replace(s,charges=charges))
        values = np.asarray([solved.induced_body[i][a] for i,a,_ in variables]+([charges[0]] if joint else []))
        source = probe(values)
        actual = evaluate(s,[p],virial=True)
        raw_errors = [float(np.max(abs(values-raw))),abs(actual.energy-source['raw_energy']),
            float(np.max(abs(np.asarray(actual.forces)-source['raw_force']))),
            float(np.max(abs(np.asarray(actual.torques)-source['raw_torque']))),
            float(np.max(abs(np.asarray(pressure_tensor(s,actual))-source['raw_pressure'])))]
        corrected_errors = [float(np.max(abs(values-expected))),abs(actual.energy-source['corrected_energy']),
            float(np.max(abs(np.asarray(actual.forces)-source['corrected_force']))),
            float(np.max(abs(np.asarray(actual.torques)-source['corrected_torque']))),
            float(np.max(abs(np.asarray(pressure_tensor(s,actual))-source['corrected_pressure'])))]
        tolerance = 3e-9 if mesh is None else 2e-5
        conservative_pressure_error = float(np.max(abs(np.asarray(pressure_tensor(s,actual))-source['conservative_pressure'])))
        if max(*corrected_errors[:4],conservative_pressure_error) > tolerance:
            raise AssertionError((name,joint,mesh,corrected_errors))
        record = dict(case=name+('-joint' if joint else '-fixed')+('-ewald' if mesh is None else '-mesh-'+str(mesh[0])),
            joint=joint,mesh=mesh,source_energy_probes=len(probes),raw_errors=raw_errors,corrected_errors=corrected_errors,
            source_reference='periodic-plus-finite-charge-slab' if base.slab_factor is not None and abs(target) > 1e-12 else 'direct-source-ewald',
            conservative_pressure_error=conservative_pressure_error,
            native_variables=values.tolist(),source_raw_minimum=raw.tolist(),source_corrected_minimum=expected.tolist(),
            native_dipole_residual=solved.residual,native_charge_residual=p.solve(s).residual if joint else None,
            source_minimum_eigenvalue=float(np.linalg.eigvalsh(matrix)[0]))
        records.append(record)
        print(json.dumps(record),flush=True)
    if records[-1]['corrected_errors'][0] > 2e-9:
        raise AssertionError(('fine mesh minimum',name,joint,records[-1]['corrected_errors']))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    dipoles = ((1,.05,.02,.03),(2,-.03,.04,.01))
    special = SpecialBonds(((0,1),),lj=(1.,)*3,coul=(.3,1.,1.))
    for name,slab,charged,molecular,primitive in (('periodic',False,False,False,False),
            ('periodic-molecular',False,False,True,False),('neutral-slab',True,False,False,False),
            ('charged-slab',True,True,False,False),('primitive',False,False,False,True)):
        s = system(slab,charged,primitive)
        base = DipoleEwald(3.1 if primitive else 3.5,dipoles,alpha=.6,kmax=14,
            neutralizing_background=True,special_bonds=special if molecular else None,
            slab_factor=3. if slab else None)
        for joint in (False,True):
            records.extend(compare(args,name,s,base,joint,wrapped=primitive))
    refinements = []
    s = system()
    for mesh in (False,True):
        kernel = (DipolePPPM(3.,dipoles,alpha=.6,mesh=(12,14,16),order=5) if mesh else
                  DipoleEwald(3.,dipoles,alpha=.6,kmax=4))
        for joint in (False,True):
            polar = InducedDipoles(((1,.03,.04,.05),(2,.02,.035,.04)),kernel,field=(.02,-.01,.03))
            p = PolarizableQEq(((1,-.3,4.),(2,.3,5.)),polar) if joint else polar
            for mode,extra in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=TriclinicNPT(.1,.001,.3,1.)))):
                drift = []
                for dt in (.004,.002,.001):
                    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                        semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                        potentials=[p],dt=dt,steps=round(.032/dt),pressure=True,**extra))
                    energies = [f.extended_energy if extra else f.potential_energy+f.kinetic_energy for f in frames]
                    drift.append(max(abs(e-energies[0]) for e in energies))
                if min(drift[i]/drift[i+1] for i in range(2)) < 3.6:
                    raise AssertionError(('long-range relaxed energy refinement',mesh,joint,mode,drift))
                name = ('mesh' if mesh else 'ewald')+('-joint-' if joint else '-fixed-')+mode
                continuation(args.out/(name+'.npz'),frames)
                refinements.append(dict(case=name,timesteps=[.004,.002,.001],duration=.032,energy_drift=drift,exact_restart=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,energy_refinement=refinements,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, KSPACE, DIPOLE, serial',
        error_fields=['minimum_variables','energy','force','torque','pressure'],
        conventions='Independent full quadratics from unchanged source dipolar Ewald plus explicit atomic '
          'and polarization self-energies. Raw values retain the source real-space erfc approximation. '
          'Corrected values add its independently evaluated analytic kernel difference to energies, forces, '
          'torques and work. FFT entries measure convergence toward the same corrected direct source functional. '
          'The source rejects non-neutral dipolar slabs; those use source periodic Ewald in the padded cell '
          'plus an independent finite-charge slab correction, with physical-volume pressure and the source '
          'background-virial correction. Neutral slabs retain direct source comparison and their measured '
          'reported-pressure difference; an additional independent finite-charge slab work correction '
          'checks the omitted source virial in conservative_pressure_error. External-field pressure '
          'transpose is corrected. Source includes '
          'all real images, so native primitive controls wrap PeriodicImages. '
          'Small-cutoff controls compare matched truncated kernels, not absolute material accuracy. '
          'Native energy refinement uses finite reciprocal/mesh resolutions and exact continuation.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
