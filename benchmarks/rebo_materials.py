"""Native REBO molecules, reactive cutoff crossings, graphene and diamond."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import cos,pi,sin,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import REBO,Cell,State,evaluate,NoseHoover,TriclinicNPT
from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2
from benchmarks.meam_materials import DIAMOND,compare


def molecular_state(positions,labels,*,cell=None,velocities=None):
    x = np.array(positions,dtype=float)+5.
    v = np.random.default_rng(318).normal(0.,.05,x.shape) if velocities is None else velocities
    masses = np.array([12.011 if t == 1 else 1.008 for t in labels])*AMU_TO_EV_PS2_PER_A2
    return State(range(len(x)),masses,x,v,cell or Cell([18.]*3),types=labels)


def graphene():
    distance = 1.42
    unit = np.array([sqrt(3.)*distance,3.*distance,12.])
    basis = [(0.,0.,0.),(sqrt(3.)*distance/2.,distance/2.,0.),
             (sqrt(3.)*distance/2.,1.5*distance,0.),(0.,2.*distance,0.)]
    x = np.array([np.array([i*unit[0],j*unit[1],0.])+b+[.1,.1,6.]
                  for i in range(3) for j in range(3) for b in basis])
    x += np.random.default_rng(582).uniform(-.015,.015,x.shape)
    return State(range(len(x)),[12.011*AMU_TO_EV_PS2_PER_A2]*len(x),x,np.zeros_like(x),
                 Cell([3*unit[0],3*unit[1],12.],periodic=(True,True,False)))


def diamond():
    x = np.array([(np.array([i,j,k])+b+.1)*3.57 for i in range(3) for j in range(3)
                  for k in range(3) for b in DIAMOND])
    x += np.random.default_rng(283).uniform(-.01,.01,x.shape)
    cell = Cell([10.71]*3,[.3,-.2,.1])
    x = [cell.cartesian(row/10.71) for row in x]
    return State(range(len(x)),[12.011*AMU_TO_EV_PS2_PER_A2]*len(x),x,np.zeros_like(x),cell)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potential',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.potential.resolve()
    term = REBO.from_file(path)
    cases = [('carbon-dimer',molecular_state([(0,0,0),(1.45,0,0)],[1,1]),4),
        ('methane',molecular_state([(0,0,0),(.63,.63,.63),(.63,-.63,-.63),(-.63,.63,-.63),(-.63,-.63,.63)],[1,2,2,2,2]),8),
        ('ethylene',molecular_state([(-.67,0,0),(.67,0,0),(-1.23,.94,0),(-1.23,-.94,0),(1.23,.94,0),(1.23,-.94,0)],
                                   [1,1,2,2,2,2]),4),
        ('nonplanar-dihedral',molecular_state([(0,0,0),(1.4,0,0),(-.7,1.2,0),(-.7,-1.2,0),(2.1,.8,1.),(2.1,-.8,-1.)],[1]*6),4),
        ('fractional-coordination',molecular_state([(0,0,0),(1.85,.1,0),(-.7,1.7,0),(2.6,1.2,.3),(.5,-1.4,.2)],[1,1,1,2,2]),0),
        ('angular-coordination-switch',molecular_state([(0,0,0),(1.4,0,0),(-1.4,0,0),(0,1.4,0),(0,0,1.4),(0,-1.85,0)],[1]*6),0),
        ('bond-breaking',molecular_state([(0,0,0),(1.999,0,0)],[1,1],velocities=[(-3.,0.,0.),(3.,0.,0.)]),8),
        ('graphene',graphene(),4),('diamond-triclinic',diamond(),4)]
    benzene = [(1.4*cos(i*pi/3.),1.4*sin(i*pi/3.),0.) for i in range(6)]
    benzene += [(2.49*cos(i*pi/3.),2.49*sin(i*pi/3.),0.) for i in range(6)]
    cases.append(('benzene',molecular_state(benzene,[1]*6+[2]*6),4))
    results = []
    for name,state,steps in cases:
        commands = ['pair_style rebo',f'pair_coeff * * "{path}" '+('C H' if max(state.types) == 2 else 'C'),
                    'mass 1 12.011']+(['mass 2 1.008'] if max(state.types) == 2 else [])
        results.append(compare(name,state,term,commands,args.lmp,args.out,steps))
    hydrogen = REBO.from_file(path,type_elements=((1,'H'),))
    state = molecular_state([(0,0,0),(.75,0,0)],[1,1])
    state = replace(state,masses=[1.008*AMU_TO_EV_PS2_PER_A2]*2)
    commands = ['pair_style rebo',f'pair_coeff * * "{path}" H','mass 1 1.008']
    results.append(compare('hydrogen',state,hydrogen,commands,args.lmp,args.out,4))
    state = cases[1][1]
    commands = ['pair_style rebo',f'pair_coeff * * "{path}" C H','mass 1 12.011','mass 2 1.008']
    results.append(compare('methane-nvt',state,term,commands,args.lmp,args.out,4,nvt=NoseHoover(.005,.1)))
    state = diamond()
    commands = ['pair_style rebo',f'pair_coeff * * "{path}" C','mass 1 12.011']
    results.append(compare('diamond-npt',state,term,commands,args.lmp,args.out,4,npt=TriclinicNPT(.005,.0001,.1,1.)))
    # Independent isolated C2 energy from repulsive and attractive radial sums.
    r = 1.45
    c = term.parameters
    expected = c[20]*(1.+c[14]/r)*np.exp(-c[17]*r)-sum(b*np.exp(-beta*r) for b,beta in zip(c[23:26],c[32:35]))
    actual = evaluate(molecular_state([(0,0,0),(r,0,0)],[1,1]),[term]).energy
    if abs(actual-expected) > 1e-12:
        raise AssertionError('isolated carbon dimer radial energy')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='22 Jul 2025 Update 4',comparisons=results,
        analytic_carbon_dimer_energy=actual,expected_carbon_dimer_energy=float(expected),
        potential_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        conventions='Second-generation REBO: angular, coordination, conjugation and dihedral corrections; prescribed knot-based coordination splines; explicit metal-unit conversions. Native forces differentiate the complete energy.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
