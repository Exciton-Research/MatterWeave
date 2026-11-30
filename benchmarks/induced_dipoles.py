"""Source quadratic polarization minima and equivalent relaxed dimer dynamics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT,Cell,DipoleCut,DipoleField,DipoleShiftedForce,InducedDipoles,PeriodicImages,TriclinicNPT,NoseHoover,State,SpecialBonds,evaluate
from matterweave.array_md import periodic_md
from matterweave.rotation import to_space
from benchmarks.dipoles import reference as dipole_reference
from benchmarks.native_physics import reference
from benchmarks.neural_network import continuation
from tests.test_induced_dipoles import system,model


def source_minimum(args,name,s,p,charge_model=None):
    base = p.electrostatics.pair if type(p.electrostatics) is PeriodicImages else p.electrostatics
    alphas = {row[0]:row[1:] for row in p.polarizabilities}
    permanent = {row[0]:row[1:] for row in base.dipoles}
    variables = [(i,a,alpha) for i,t in enumerate(s.types) for a,alpha in enumerate(alphas[t]) if alpha]
    charge_indices,charge_rows,baseline_charges = (),{},list(s.charges)
    if charge_model is not None:
        selected = set(s.ids if charge_model.particles is None else charge_model.particles)
        charge_indices = tuple(i for i,pid in enumerate(s.ids) if pid in selected)
        for i in charge_indices:
            baseline_charges[i] = 0.
        baseline_charges[charge_indices[-1]] = charge_model.total_charge
        charge_rows = {row[0]:row[1:] for row in charge_model.coefficients}
    dipole_count = len(variables)
    charge_count = max(0,len(charge_indices)-1)
    unique = replace(s,types=tuple(range(1,len(s.ids)+1)))
    probes = 0

    def probe(values):
        nonlocal probes
        probes += 1
        moments = [list(permanent[t]) for t in s.types]
        for (i,a,_),value in zip(variables,values[:dipole_count]):
            moments[i][a] += value
        charges = list(baseline_charges)
        for i,q in zip(charge_indices[:-1],values[dipole_count:]):
            charges[i] = q
        if charge_indices:
            charges[charge_indices[-1]] -= sum(values[dipole_count:])
        options = {}
        if type(base) is DipoleShiftedForce:
            options['coefficients'] = tuple((i+1,j+1,*base._parameters[s.types[i],s.types[j]])
                for i in range(len(s.ids)) for j in range(i,len(s.ids)))
        pair = replace(base,dipoles=tuple((i+1,*row) for i,row in enumerate(moments)),**options)
        field = DipoleField(p.field,pair.dipoles,virial_mode='position')
        with TemporaryDirectory() as tmp:
            rows,atoms,cells = dipole_reference(Path(tmp),args.lmp,replace(unique,charges=charges),pair,.0001,0,field=field,
                shifted=type(base) is DipoleShiftedForce)
        local = sum(.5*x*x/alpha for (_,_,alpha),x in zip(variables,values[:dipole_count]))
        if charge_model is not None:
            local += sum(charge_rows[t][0]*q+.5*charge_rows[t][1]*q*q for t,q in zip(s.types,charges))
        return rows[0,1]+local,rows[0],atoms[0],cells[0],charges

    count = dipole_count+charge_count
    zero = np.zeros(count)
    baseline = probe(zero)[0]
    gradient = np.zeros(count)
    matrix = np.zeros((count,count))
    plus = []
    for i in range(count):
        v = zero.copy()
        v[i] = 1.
        up,down = probe(v)[0],probe(-v)[0]
        gradient[i] = .5*(up-down)
        matrix[i,i] = up+down-2*baseline
        plus.append(up)
    for i in range(count):
        for j in range(i):
            v = zero.copy()
            v[i] = v[j] = 1.
            matrix[i,j] = matrix[j,i] = probe(v)[0]-plus[i]-plus[j]+baseline
    values = np.linalg.solve(matrix,-gradient) if count else zero
    source_energy,row,atoms,cell,source_charges = probe(values)
    native_charges = charge_model.solve(s).charges if charge_model is not None else s.charges
    solution = p.solve(replace(s,charges=native_charges))
    native_values = np.asarray([solution.induced_body[i][a] for i,a,_ in variables])
    actual = evaluate(s,[charge_model or p],virial=True)
    corrected = row[5:11].copy()
    force = np.asarray(source_charges)[:,None]*p.field
    work = np.asarray(s.positions).T@force
    corrected[3:] += np.asarray([work[a,b]-work[b,a] for a,b in ((0,1),(0,2),(1,2))])/cell.volume
    moment_error = float(np.max(abs(values[:dipole_count]-native_values))) if dipole_count else 0.
    errors = (moment_error,abs(actual.energy-source_energy),float(np.max(abs(np.asarray(actual.forces)-atoms[:,7:10]))),
              float(np.max(abs(np.asarray(actual.torques)-atoms[:,16:19]))),
              float(np.max(abs(np.asarray(actual.virial)/cell.volume-(corrected-
                  np.asarray([sum(m*v[a]*v[b] for m,v in zip(s.masses,s.velocities)) for a,b in
                              ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])/cell.volume)))))
    if max(errors) > 2e-12:
        raise AssertionError((name,errors))
    record = dict(case=name,particles=len(s.ids),source_energy_probes=probes,polarization_dofs=dipole_count,
        source_hessian_minimum_eigenvalue=float(np.linalg.eigvalsh(matrix)[0]) if count else None,
        native_residual=solution.residual,source_induced_body=values[:dipole_count].tolist(),native_induced_body=native_values.tolist(),
        **dict(zip(('max_induced_dipole','max_energy','max_force','max_torque','max_pressure'),errors)),
        raw_source_pressure_difference=float(np.max(abs(np.asarray(actual.virial)/cell.volume+
            np.asarray([sum(m*v[a]*v[b] for m,v in zip(s.masses,s.velocities)) for a,b in
                        ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])/cell.volume-row[5:11]))))
    if charge_model is not None:
        charge_error = float(np.max(abs(np.asarray(source_charges)-native_charges)))
        if charge_error > 2e-12:
            raise AssertionError(('joint charge minimum',name,charge_error))
        record.update(charge_dofs=charge_count,source_charges=source_charges,native_charges=native_charges,
            max_charge=charge_error,native_charge_residual=charge_model.solve(s).residual)
    print(json.dumps(record),flush=True)
    return record


def dimer(args,alpha,dielectric,r,bath):
    q = .3
    p = InducedDipoles(((1,alpha),),DipoleCut(3.,((1,0.,0.,0.),),dielectric=dielectric))
    s = State((0,1),(1.,1.),((3.,3.,3.),(3.+r,3.,3.)),((.01,.02,.03),(-.02,.01,.01)),
        Cell((10.,)*3),charges=(q,-q))
    expression = f'-{q*q:.17g}/({dielectric:.17g}*r)-{alpha*q*q:.17g}/({dielectric*dielectric:.17g}*(r^4-{2*alpha/dielectric:.17g}*r))'
    commands = ['pair_style lepton 3.',f'pair_coeff * * "{expression}"']
    kwargs,fixes = {},[]
    if bath == 'nvt':
        kwargs['nvt'] = NoseHoover(.1,.3,tchain=3)
        fixes = ['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath == 'npt':
        kwargs['npt'] = AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes = ['unfix integrate','fix bath all npt temp .1 .1 .3 x .001 .001 1 y .001 .001 1 '
                 'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,s,{},commands,.0001,10,fixes=fixes,record_cells=True,independent_thermo=True)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,
        potentials=[p],dt=.0001,steps=10,pressure=True,**kwargs))
    errors = np.zeros(5)
    for f,row,a in zip(frames,rows,atoms):
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
    if max(errors) > 3e-12:
        raise AssertionError(('relaxed dimer',alpha,dielectric,r,errors))
    name = f'dimer-a{alpha}-eps{dielectric}-r{r}-{bath}'
    continuation(args.out/(name+'.npz'),frames)
    record = dict(case=name,frames=len(frames),exact_restart=True,alpha=alpha,dielectric=dielectric,separation=r,
        **dict(zip(('max_position','max_force','max_energy','max_kinetic','max_pressure'),map(float,errors))))
    print(json.dumps(record),flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    special = SpecialBonds(((0,1),(1,2)),lj=(1.,1.,1.),coul=(.2,.4,.6))
    statics = [source_minimum(args,'anisotropic-mutual',system(),model()),
        source_minimum(args,'anisotropic-weighted',system(),model(special)),
        source_minimum(args,'anisotropic-no-qq',system(),replace(model(),electrostatics=replace(model().electrostatics,include_charge_charge=False)))]
    primitive = State((0,),(1.,),((.3,.4,.5),),((0.,)*3,),Cell((2.,2.3,2.6)),semiaxes=((.5,)*3,))
    polar = InducedDipoles(((1,.1),),PeriodicImages(DipoleCut(2.2,((1,.01,.02,.03),))),field=(.03,-.02,.01))
    statics.append(source_minimum(args,'primitive-self-images',primitive,polar))
    dynamics = [dimer(args,a,e,r,bath) for a,e in ((.05,1.),(.2,1.),(.2,2.)) for r in (1.,1.6,2.5)
                for bath in ('nve','nvt','npt')]
    s,p = system(),model()
    refinements = []
    for mode,extra in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=TriclinicNPT(.1,.001,.3,1.)))):
        drift = []
        for dt in (.004,.002,.001):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=[p],dt=dt,steps=round(.08/dt),pressure=True,**extra))
            energies = [f.extended_energy if extra else f.potential_energy+f.kinetic_energy for f in frames]
            drift.append(max(abs(e-energies[0]) for e in energies))
        if min(drift[i]/drift[i+1] for i in range(2)) < 3.7:
            raise AssertionError(('relaxed energy refinement',mode,drift))
        continuation(args.out/('manybody-'+mode+'.npz'),frames)
        refinements.append(dict(mode=mode,timesteps=[.004,.002,.001],duration=.08,energy_drift=drift,exact_restart=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        source_minima=statics,source_relaxed_dimers=dynamics,manybody_refinement=refinements,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, DIPOLE, LEPTON, serial',
        conventions='Source fixed-dipole energy probes independently reconstruct each complete quadratic '
          'polarization functional, add explicit local self energy and solve its minimum outside the native solver. '
          'Source forces/torques at that minimum validate relaxed derivatives. External-field shear follows '
          'the documented transpose correction; raw differences are retained. Lepton dimer dynamics use '
          'the exact analytically eliminated isotropic charge-dimer energy, not a fitted AMOEBA model. '
          'Native finite-cutoff point polarization is undamped; instability is rejected.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
