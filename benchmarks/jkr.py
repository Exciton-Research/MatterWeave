"""JKR tensile contact cycles, dynamic pull-off and native/source trajectories."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import pi,sqrt
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import JKRContact,State,Cell,evaluate
from benchmarks.sphere_contacts import compare,write_data,modular_law
from benchmarks.granular_sds import plane_case


def cycle(lmp,E,nu,gamma,radii):
    p = JKRContact(young_modulus=E,poisson_ratio=nu,surface_energy=gamma,tangential_stiffness=0.)
    R = radii[0]*radii[1]/sum(radii)
    gap = p._contact_extension(R)
    a0 = p.contact_radius(0.,R)
    d0 = a0*a0/R
    overlaps = [-.5*gap,0.,.1*d0,.5*d0,d0,.5*d0,.1*d0,0.,-.25*gap,-.75*gap,-.99*gap,
                -1.01*gap,-.9*gap,-.1*gap,0.,.1*d0]
    state = State(range(2),(1.,2.),((2.,2.,2.),(2.+sum(radii)-overlaps[0],2.,2.)),((0.,)*3,)*2,
                  Cell((8.,)*3),radii=radii)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_data(root/'spheres.data',state)
        commands = ['units lj','atom_style sphere','newton off','read_data spheres.data',
            'set atom 1 mass 1','set atom 2 mass 2','comm_modify vel yes','pair_style granular',
            'pair_coeff * * '+modular_law(p),'neighbor .2 bin','neigh_modify every 1 delay 0 check no',
            'fix integrate all nve/sphere','thermo 1']
        for i,delta in enumerate(overlaps):
            commands += [f'set atom 2 x {2.+sum(radii)-delta:.17g}','run 0 post no',
                f'write_dump all custom cycle-{i}.dump id xu yu zu fx fy fz modify sort id format float %.17g']
        (root/'in.run').write_text('\n'.join(commands)+'\n')
        completed = subprocess.run([lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=60)
        if completed.returncode:
            raise RuntimeError(completed.stdout[-5000:]+completed.stderr)
        samples = []
        maximum_force,maximum_residual = 0.,0.
        for i,delta in enumerate(overlaps):
            x = (state.positions[0],(2.+sum(radii)-delta,2.,2.))
            state = replace(state,positions=x)
            result = evaluate(state,[p],virial=True)
            lines = (root/f'cycle-{i}.dump').read_text().splitlines()
            header = next(j for j,line in enumerate(lines) if line.startswith('ITEM: ATOMS'))
            source = np.array([list(map(float,line.split())) for line in lines[header+1:]])[:,4:7]
            difference = float(np.max(abs(np.asarray(result.forces)-source)))
            maximum_force = max(maximum_force,difference)
            active = bool(result.contact_history)
            if active != bool(np.max(abs(source)) > 1e-12):
                raise AssertionError(('cycle contact mismatch',E,nu,gamma,radii,i,delta,result,source))
            if active:
                # Recovered overlap uses actual rounded particle coordinates.
                actual_delta = sum(radii)-(state.positions[1][0]-state.positions[0][0])
                a = p.contact_radius(actual_delta,R)
                residual = abs(a*a/R-2.*sqrt(pi*gamma*a/p._effective_modulus)-actual_delta)
                maximum_residual = max(maximum_residual,residual)
            samples.append(dict(overlap=delta,active=active,native_normal_force=result.forces[1][0],
                source_normal_force=float(source[1,0]),native_branch_energy=result.energy))
            state = replace(state,contact_history=result.contact_history)
    if maximum_force > 1e-9 or maximum_residual > 1e-12:
        raise AssertionError((maximum_force,maximum_residual))
    if [s['active'] for s in samples] != [False,False]+[True]*9+[False]*4+[True]:
        raise AssertionError(samples)
    return dict(young_modulus=E,poisson_ratio=nu,surface_energy=gamma,radii=radii,
        pull_off_gap=gap,max_force_error=maximum_force,max_implicit_overlap_error=maximum_residual,samples=samples)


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
    for gamma,tangential,damping in product((.05,.2),('linear_history','mindlin'),('none','velocity','mass_velocity','viscoelastic')):
        p = JKRContact(young_modulus=1000.,poisson_ratio=.25,surface_energy=gamma,normal_damping=4.,
            tangential_stiffness=300.,tangential_damping=.5,friction=.4,tangential=tangential,damping=damping,
            rolling=(20.,.2,.04),twisting='marshall')
        name = f'jkr-{gamma}-{tangential}-{damping}'
        for system,state,dt,steps in (('impact',pair,.0005,200),('dense',dense,.0002,60)):
            record = compare(args,name+'-'+system,state,p,dt,steps)
            record.pop('native_seconds')
            records.append(record)
    for face,tangential in product(('xlo','xhi','ylo','yhi','zlo','zhi'),('linear_history','mindlin')):
        records.append(plane_case(args,face,'hertz',tangential,jkr=True,
            material=dict(young_modulus=1000.,poisson_ratio=.25,surface_energy=.2)))
    for gamma in (.05,.2):
        p = JKRContact(young_modulus=1000.,poisson_ratio=.25,surface_energy=gamma,tangential_stiffness=0.)
        state = State(range(2),(1.,2.),((2.,2.,2.),(2.998,2.,2.)),((-.1,0.,0.),(.1,0.,0.)),
            Cell((8.,)*3),radii=(.4,.6))
        record = compare(args,f'jkr-{gamma}-complete-pull-off',state,p,.0005,100)
        record.pop('native_seconds')
        records.append(record)
    cycles = [cycle(args.lmp,E,nu,gamma,radii) for E,nu,gamma,radii in product(
        (100.,1000.),(-.2,.25),(.01,.2),((.3,.6),(.5,.5)))]
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,cycles=cycles,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial GRANULAR',
        conventions='Native monotone dimensionless high-radius root solve versus the source closed radical. New contacts require strict positive geometric overlap; existing contacts persist to the source maximum-tensile-force gap, then all spring/contact memory is cleared. The contact flag is the presence of an owning model history row, even when every spring value is zero. The retained branch has an analytic stored energy whose derivative is the elastic force; formation and detachment jump between branches and do not define globally conservative dynamics. Source reports zero contact energy. Material compliance, damping and adhesive friction limits follow the source without force/torque corrections.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
