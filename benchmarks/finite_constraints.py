"""Center-constrained rotors versus source RATTLE and independent minima."""

import argparse
from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (DipoleField,GayBerne,MinimizationSettings,NoseHoover,RESquared,evaluate,minimize)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.ellipsoids import reference
from benchmarks.mixed_aspheres import continuation
from tests.test_finite_constraints import system,constraint


def source_state(state):
    if state.radii is None:
        return state
    return replace(state,radii=None,angular_velocities=None,semiaxes=tuple((r,)*3 for r in state.radii),
        angular_momenta=tuple(tuple(.4*m*r*r*w for w in row)
            for m,r,row in zip(state.masses,state.radii,state.angular_velocities)))


def compare(args,name,s,p,dt,bath):
    c=constraint()
    terms=[] if p is None else [p]
    dummy=GayBerne(((1,1,0.,.3,4.),(2,2,0.,.3,4.)),((1,1.,1.,1.),(2,1.,1.,1.)))
    source=source_state(s)
    steps=round(.004/dt)
    kwargs=dict(nvt=NoseHoover(.1,.3)) if bath == 'nvt' else {}
    with TemporaryDirectory() as tmp:
        rows,atoms,cells=reference(Path(tmp),args.lmp,source,p or dummy,dt,steps,return_cells=True,constraints=c,**kwargs)
    shape=(dict(radii=s.radii,angular_velocities=s.angular_velocities) if s.radii is not None else
        dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta))
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=terms,constraints=c,dt=dt,steps=steps,pressure=True,**shape,**kwargs))
    errors=np.zeros(7);force_difference=pressure_difference=after_first_force=0.
    same_torque=0.
    for index,(f,row,a,cell) in enumerate(zip(frames,rows,atoms,cells)):
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.torques-a[:,17:20])),abs(f.potential_energy-row[1]),
            abs(f.translational_kinetic_energy-row[2]),abs(f.rotational_kinetic_energy-row[3]),
            abs(np.linalg.norm(f.positions[0]-f.positions[1])-2.)])
        difference=float(np.max(abs(f.forces+f.constraint_forces-a[:,7:10])))
        force_difference=max(force_difference,difference)
        if index:after_first_force=max(after_first_force,difference)
        pressure_difference=max(pressure_difference,float(np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))))
        orientations=tuple(tuple(q) if any(axes) else (1.,0.,0.,0.) for q,axes in zip(a[:,10:14],source.semiaxes))
        snapshot=replace(source,positions=a[:,1:4],quaternions=orientations,angular_momenta=a[:,14:17])
        result=evaluate(snapshot,terms)
        same_torque=max(same_torque,float(np.max(abs(np.asarray(result.torques)-a[:,17:20]))))
    if max(errors) > 3e-7 or same_torque > 3e-12:
        raise AssertionError(('finite source center constraints',name,bath,dt,errors,same_torque))
    label=name+'-'+bath+'-'+str(dt)
    continuation(args.out/(label+'.npz'),frames)
    record=dict(case=name,bath=bath,dt=dt,frames=len(frames),exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_torque','max_energy','max_translational_kinetic',
                    'max_rotational_kinetic','max_distance_error'),map(float,errors))),
        source_total_force_difference=force_difference,source_force_difference_after_initial=after_first_force,
        source_pressure_difference=pressure_difference,same_state_torque_difference=same_torque)
    print(json.dumps(record),flush=True)
    return record


def analytic_minimum():
    s=replace(system('mixed'),positions=((0.,-1.,0.),(0.,1.,0.)),charges=(1.,-1.),angular_momenta=((0.,)*3,)*2)
    p=DipoleField((1.,0.,0.),((1,0.,.2,0.),(2,0.,0.,0.)),virial_mode='position')
    result=minimize(s,[p],MinimizationSettings(ftol=1e-8,maxiter=1500,dmax=.1,amax=.2),constraints=constraint())
    error=abs(result.evaluation.energy+2.2)
    if not result.converged or error > 2e-13:
        raise AssertionError(('joint center/rotation constrained minimum',result))
    return dict(expected_energy=-2.2,energy_error=error,projected_force_norm=result.force_norm,iterations=result.iterations,
        distance=sqrt(sum(v*v for v in result.state.displacement(0,1))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=((1,1,.3,.35,4.),(1,2,.2,.35,4.),(2,2,.4,.35,4.))
    wells=((1,.8,1.1,.6),(2,1.2,.7,.9))
    gb=GayBerne(rows,wells)
    solvent=replace(gb,well_depths=(wells[0],(2,1.,1.,1.)),mu=1.)
    re2=RESquared(rows,wells)
    cases=[('ellipsoid-free',system(),None),('sphere-free',system('sphere'),None),
        ('mixed-free',system('mixed'),None),('ellipsoid-gb',system(),gb),
        ('mixed-gb',system('mixed'),solvent),('mixed-re2',system('mixed'),re2)]
    records=[compare(args,name,s,p,dt,bath) for name,s,p in cases for dt in (.0002,.0001)
        for bath in (('nve',) if any(not any(a) for a in source_state(s).semiaxes) else ('nve','nvt'))]
    refinements=[]
    for name,s,p in cases[3:]:
        refined_p=replace(p,coefficients=tuple((a,b,1000*amplitude,sigma,cutoff)
            for a,b,amplitude,sigma,cutoff in p.coefficients))
        for mode,kwargs in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3)))):
            drift=[]
            for dt in (.002,.001,.0005):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[refined_p],constraints=constraint(),dt=dt,steps=round(.04/dt),pressure=True,**kwargs))
                energy=[f.extended_energy if kwargs else f.potential_energy+f.kinetic_energy for f in frames]
                drift.append(max(abs(e-energy[0]) for e in energy))
            if min(drift[i]/drift[i+1] for i in range(2)) < 3.5:
                raise AssertionError(('finite constrained energy refinement',name,mode,drift))
            continuation(args.out/(name+'-refinement-'+mode+'.npz'),frames)
            refinements.append(dict(case=name,mode=mode,dt=[.002,.001,.0005],duration=.04,
                energy_drift=drift,potential=potential_spec(refined_p),exact_restart=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial RIGID ASPHERE',
        comparisons=records,energy_refinement=refinements,analytic_minimum=analytic_minimum(),
        conventions='Distances constrain centers while spin evolves independently. Source RATTLE uses hybrid '
        'ellipsoid/bond storage and disjoint point/asphere NVE groups; full-body NVT is also compared. '
        'Native continuous constraint force/work is a completed-state observable, while source reports '
        'finite-step constraint impulses; their force/pressure differences are retained separately. '
        'Native integration caches keep conservative/bath forces and work separate from constraint diagnostics. '
        'Mixed global NVT uses 3N+3N_body-N_constraints DOF. Source mixed GB comparisons use mu=1.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
