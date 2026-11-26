"""Native AIREBO, AIREBO-M and AIREBO-BC switching, materials and trajectories."""

import argparse
from dataclasses import replace
import hashlib
import json
from math import sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import AIREBO,AIREBOMorse,AIREBOBC,Cell,State,evaluate,NoseHoover,TriclinicNPT
from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2
from benchmarks.meam_materials import DIAMOND,compare


def cluster(name):
    labels = None
    if name == 'torsion':
        x = [(0,0,0),(1.4,0,0),(-.7,1.2,0),(-.7,-1.2,0),(2.1,.8,1.),(2.1,-.8,-1.)]
    elif name == 'bond-order-switch':
        x = [(0,0,0),(3.5,0,0),(0,1.4,0),(0,-1.4,0),(3.5,0,1.4),(3.5,0,-1.4)]
    elif name == 'fractional':
        x,labels = [(0,0,0),(1.85,.1,0),(-.7,1.7,0),(2.6,1.2,.3),(.5,-1.4,.2)],[1,1,1,2,2]
    elif name == 'paths':
        x = [(0,0,0),(1.8,0,0),(3.3,.3,0),(5.1,.3,.2)]
    else:
        x = [(0,0,0),(8.2 if name == 'outer-switch' else 4.,0,0)]
    x = np.array(x,dtype=float)+6.
    labels = labels or [1]*len(x)
    mass = np.array([12.011 if t == 1 else 1.008 for t in labels])*AMU_TO_EV_PS2_PER_A2
    v = np.random.default_rng(518).normal(0.,.03,x.shape)
    return State(range(len(x)),mass,x,v,Cell([26.]*3),types=labels)


def bilayer():
    distance = 1.42
    lx,ly = sqrt(3.)*distance,3.*distance
    basis = [(0.,0.,0.),(lx/2.,distance/2.,0.),(lx/2.,1.5*distance,0.),(0.,2.*distance,0.)]
    x = np.array([np.array([i*lx,j*ly,layer*3.35])+b+[.1,.1,5.]
                  for i in range(9) for j in range(5) for layer in range(2) for b in basis])
    x += np.random.default_rng(436).uniform(-.004,.004,x.shape)
    v = np.random.default_rng(318).normal(0.,.02,x.shape)
    return State(range(len(x)),[12.011*AMU_TO_EV_PS2_PER_A2]*len(x),x,v,
                 Cell([9*lx,5*ly,16.],periodic=(True,True,False)))


def nanoparticle():
    x = np.array([(np.array([i,j,k])+b)*3.57+7. for i in range(2) for j in range(2)
                  for k in range(2) for b in DIAMOND])
    x += np.random.default_rng(723).uniform(-.008,.008,x.shape)
    cell = Cell([26.]*3,[.4,-.2,.3])
    x = [cell.cartesian(row/26.) for row in x]
    return State(range(len(x)),[12.011*AMU_TO_EV_PS2_PER_A2]*len(x),x,np.zeros((len(x),3)),cell)


def commands(style,path,state,term):
    return [f'pair_style {style} {term.cutoff_scale:.17g} {int(term.lj)} {int(term.torsion)} {term.cutoff_min:.17g}',
            f'pair_coeff * * "{path}" '+('C H' if max(state.types) == 2 else 'C'),
            'mass 1 12.011']+(['mass 2 1.008'] if max(state.types) == 2 else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    root = args.potentials.resolve()
    results,files,analytic = [],[],{}
    for cls,label,style,filename in ((AIREBO,'airebo','airebo','CH.airebo'),
        (AIREBOMorse,'airebo-morse','airebo/morse','CH.airebo-m'),
        (AIREBOBC,'airebo-bc','airebo/bc','CH.airebo-bc')):
        path = root/filename
        files.append(path)
        for lj,torsion in ((False,False),(False,True),(True,False),(True,True)):
            term = cls.from_file(path,lj=lj,torsion=torsion)
            for case in ('pair','outer-switch','torsion','bond-order-switch','fractional','paths'):
                state = cluster(case)
                name = f'{label}-{case}-lj{int(lj)}-tor{int(torsion)}'
                results.append(compare(name,state,term,commands(style,path,state,term),args.lmp,args.out))
        term = cls.from_file(path)
        state = bilayer()
        results.append(compare(label+'-bilayer',state,term,commands(style,path,state,term),args.lmp,args.out,4))
        state = cluster('fractional')
        results.append(compare(label+'-nvt',state,term,commands(style,path,state,term),args.lmp,args.out,4,
                               nvt=NoseHoover(.005,.1)))
        state = nanoparticle()
        results.append(compare(label+'-nanoparticle-npt',state,term,commands(style,path,state,term),args.lmp,args.out,4,
                               npt=TriclinicNPT(.005,.0001,.1,1.)))
        term = cls.from_file(path,cutoff_scale=2.5)
        state = cluster('outer-switch')
        results.append(compare(label+'-cutoff-2.5',state,term,commands(style,path,state,term),args.lmp,args.out))
        term = cls.from_file(path,cutoff_scale=.8,cutoff_min=.5)
        state = State(range(3),[12.011*AMU_TO_EV_PS2_PER_A2]*3,[(.1,1.,1.),(1.9,1.,1.),(3.7,1.,1.)],
                      np.zeros((3,3)),Cell([6.]*3))
        results.append(compare(label+'-periodic-path-images',state,term,commands(style,path,state,term),args.lmp,args.out))
        term = cls.from_file(path)
        state = cluster('pair')
        actual = evaluate(state,[term]).energy
        c,r = term.parameters,4.
        if cls is AIREBOMorse:
            x = np.exp(-c[68]*(r-c[71]))
            expected = c[65]*x*(x-2.)
        else:
            sixth = (c[59]/r)**6
            expected = 4.*c[56]*sixth*(sixth-1.)
        if abs(actual-expected) > 1e-14:
            raise AssertionError('analytic intermolecular pair energy')
        analytic[label] = dict(native_energy=actual,expected_energy=float(expected))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_reference='13 Nov 2026, revision 06428256f980b63d014d81b9ad973a6141976a1b, serial MANYBODY/MOLECULE',
        comparisons=results,analytic_pairs=analytic,
        potential_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        conventions='Native adaptive screening over coherent one-, two- and three-bond paths; analytic radial forces plus full many-body derivatives; explicit cutoff endpoint/start in both engines; all intermolecular/torsion flag combinations; bond-centric P_CC cross derivatives.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
