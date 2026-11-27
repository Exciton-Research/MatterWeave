"""Material Hertz/DMT, adhesive loading and restitution versus LAMMPS."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import exp,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import MaterialContact,GranularSDS,State,Cell,velocity_verlet,evaluate
from benchmarks.sphere_contacts import compare
from benchmarks.granular_sds import plane_case


def restitution(args):
    state = State(range(2),(1.,2.),((2.,2.,2.),(3.,2.,2.)),((.4,0.,0.),(-.2,0.,0.)),Cell((8.,)*3),radii=(.4,.6))
    controls,measurements = [],[]
    for method,damping,e in product(('hooke','hertz'),('tsuji','coeff_restitution'),(.2,.6,.9)):
        p = GranularSDS(normal_stiffness=1000.,method=method,damping=damping,normal_damping=e,tangential_stiffness=0.)
        name = f'restitution-{method}-{damping}-{e}'
        record = compare(args,name,state,p,.00025,4000)
        record.pop('native_seconds')
        controls.append(record)
        series = []
        for dt in (.001,.0005,.00025):
            end = list(velocity_verlet(state,[p],dt,round(1./dt)))[-1][0]
            if end.positions[1][0]-end.positions[0][0] <= 1.:
                raise AssertionError('collision did not separate')
            actual = (end.velocities[1][0]-end.velocities[0][0])/.6
            series.append(dict(dt=dt,measured=actual,requested_error=abs(actual-e)))
        # Hooke's damped oscillator has an independent exact restitution.
        alpha = p._normal_response(.02,.24,2./3,0.)[-1]/sqrt((2./3)*1000.*(1. if method == 'hooke' else sqrt(.02*.24)))
        predicted = exp(-pi*alpha/sqrt(4.-alpha*alpha)) if method == 'hooke' else None
        if predicted is not None and abs(series[-1]['measured']-predicted) > .002:
            raise AssertionError((name,series,predicted))
        if damping == 'coeff_restitution' and series[-1]['requested_error'] > .002:
            raise AssertionError((name,series))
        measurements.append(dict(method=method,damping=damping,requested=e,hooke_exact=predicted,samples=series))
    return controls,measurements


def adhesion():
    records = []
    for E,nu,gamma,Ri,Rj in product((100.,1000.),(-.2,.25,.45),(.01,.2),(.3,.5),(.4,.6)):
        p = MaterialContact(young_modulus=E,poisson_ratio=nu,surface_energy=gamma,tangential_stiffness=0.)
        R = Ri*Rj/(Ri+Rj)
        pull = 4.*pi*gamma*R
        k = (4./3)*E/(2.*(1.-nu*nu))
        delta = (pull/(k*sqrt(R)))**(2./3)
        state = State(range(2),(1.,2.),((0.,0.,0.),(Ri+Rj-delta,0.,0.)),((0.,)*3,)*2,radii=(Ri,Rj))
        result = evaluate(state,[p],virial=True)
        if abs(result.forces[1][0]) > 1e-10 or abs(result.energy+.6*pull*delta) > 1e-12:
            raise AssertionError((E,nu,gamma,Ri,Rj,result))
        records.append(dict(young_modulus=E,poisson_ratio=nu,surface_energy=gamma,radii=(Ri,Rj),
            equilibrium_overlap=delta,max_force_error=abs(result.forces[1][0]),
            energy_error=abs(result.energy+.6*pull*delta)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    pair = State(range(2),(.8,2.),((2.,2.,2.),(3.,2.1,2.05)),((.5,.3,.1),(-.25,-.1,0.)),Cell((8.,)*3),
        radii=(.45,.56),angular_velocities=((.1,.2,.3),(-.2,.1,-.3)))
    rng = np.random.default_rng(812)
    sites = np.array([(i,j,k) for i in range(4) for j in range(4) for k in range(4)])
    dense = State(range(len(sites)),rng.uniform(.8,2.,len(sites)),
        (sites+.25)*.96+rng.uniform(-.025,.025,sites.shape),rng.normal(0.,.08,sites.shape),Cell((3.84,)*3),
        radii=rng.uniform(.46,.55,len(sites)),angular_velocities=rng.normal(0.,.2,sites.shape))
    records = []
    for gamma,tangential,damping in product((0.,.2),('linear_history','mindlin'),('none','velocity','mass_velocity','viscoelastic')):
        p = MaterialContact(young_modulus=1000.,poisson_ratio=.25,surface_energy=gamma,
            normal_damping=4.,tangential_stiffness=300.,tangential_damping=.5,friction=.4,tangential=tangential,
            damping=damping,rolling=(20.,.2,.04),twisting='marshall')
        name = ('dmt' if gamma else 'hertz-material')+'-'+tangential+'-'+damping
        for system,state,dt,steps in (('impact',pair,.0005,200),('dense',dense,.0002,60)):
            record = compare(args,name+'-'+system,state,p,dt,steps)
            record.pop('native_seconds')
            records.append(record)
    for face,gamma,tangential in product(('xlo','xhi','ylo','yhi','zlo','zhi'),(0.,.2),('linear_history','mindlin')):
        records.append(plane_case(args,face,'hertz',tangential,material=dict(young_modulus=1000.,poisson_ratio=.25,surface_energy=gamma)))
    controls,measurements = restitution(args)
    records.extend(controls)
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        restitution=measurements,adhesive_equilibria=adhesion(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial GRANULAR',
        conventions='Material pair and plane use the source identical-material compliance E/[2*(1-nu^2)]. DMT acts only in geometric overlap and shifts the continuous-at-touch native potential by -Fpull*delta. Cohesive sliding/rolling/twist limits use abs(Felastic+2*Fpull) before damping. Source contact energy is zero; native stored elastic energy is checked independently. Coefficient-restitution e=0 uses a finite native analytic limit, whereas the source log(0) is undefined. Tsuji includes the current source sqrt(2) correction and its fit does not reproduce every requested e exactly.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
