"""Thermal wall conditional moments, deterministic limits and native restart."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import ThermalWalls,State,Cell
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference
from benchmarks.reflection import source_boundary,compare,configuration


def expected(p,mass,incident,axis):
    theta = p.temperature/mass
    means,second,fourth = [],[],[]
    for i in range(3):
        alpha = p.accommodation[i] if p.method == 'cll' else p.accommodation
        if i == axis:
            means.append(None)
            if p.method == 'cll':
                retained,noise = (1.-alpha)*incident[i]**2,alpha*theta
                second.append(retained+2*noise)
                fourth.append(retained**2+8*retained*noise+8*noise**2)
            else:
                second.append((1.-alpha)*incident[i]**2+2*alpha*theta)
                fourth.append((1.-alpha)*incident[i]**4+8*alpha*theta**2)
        elif p.method == 'cll':
            mean = (1.-alpha)*incident[i]+alpha*p.velocity[i]
            variance = alpha*(2.-alpha)*theta
            means.append(mean)
            second.append(mean*mean+variance)
            fourth.append(mean**4+6*mean*mean*variance+3*variance*variance)
        else:
            mean = (1.-alpha)*incident[i]+alpha*p.velocity[i]
            means.append(mean)
            second.append((1.-alpha)*incident[i]**2+alpha*(p.velocity[i]**2+theta))
            fourth.append((1.-alpha)*incident[i]**4+alpha*(p.velocity[i]**4+6*p.velocity[i]**2*theta+3*theta**2))
    return means,np.array(second),np.array(fourth)


def distribution(p,lmp,count):
    face,plane = p.walls[0]
    axis = 'xyz'.index(face[0])
    sign = 1. if face.endswith('lo') else -1.
    incident = np.array([.55,-.35,-sign*1.2])
    rng = np.random.default_rng(9821)
    x = rng.uniform(0.,12.,(count,3))
    x[:,axis] = plane+sign*1e-6
    v = np.tile(incident,(count,1))
    types = np.arange(count)%3+1
    mass = np.array((1.,2.,4.))[types-1]
    periodic = [True]*3
    periodic[axis] = False
    cell = Cell((12.,)*3,periodic=periodic)
    state = State(range(count),mass,x,v,cell,types=types)
    native_x,native_v = p.reflect_arrays(x+.001*v,v,cell,masses=mass,step=1)
    commands = ['pair_style zero .001','pair_coeff * *',source_boundary(p)]
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),lmp,state,{},commands,.001,1)
    source_v = atoms[-1][:,4:7]
    groups = []
    maximum_z = 0.
    for label in (1,2,3):
        selected = types == label
        n = int(np.sum(selected))
        m = float(mass[selected][0])
        means,seconds,fourths = expected(p,m,incident,axis)
        observations = {}
        for name,sample in (('native',native_v[selected]),('source',source_v[selected])):
            if np.any(sample[:,axis]*sign <= 0.):
                raise AssertionError('outgoing normal points into wall')
            mean,second = np.mean(sample,axis=0),np.mean(sample*sample,axis=0)
            z_scores = []
            for i in range(3):
                if means[i] is not None:
                    error = np.sqrt(max(0.,seconds[i]-means[i]**2)/n)
                    z_scores.append(abs(mean[i]-means[i])/error if error else 0.)
                error = np.sqrt(max(0.,fourths[i]-seconds[i]**2)/n)
                z_scores.append(abs(second[i]-seconds[i])/error if error else 0.)
            z = float(max(z_scores))
            maximum_z = max(maximum_z,z)
            if z > 8.:
                raise AssertionError((p.method,face,label,name,'conditional moment',z))
            observations[name] = dict(mean=mean.tolist(),second_moment=second.tolist(),max_standard_errors=z)
        groups.append(dict(type=label,mass=m,count=n,expected_tangential_mean=means,
                           expected_second_moment=seconds.tolist(),**observations))
    result = dict(method=p.method,face=face,temperature=p.temperature,velocity=p.velocity,
        accommodation=p.accommodation,particles=count,max_standard_errors=maximum_z,groups=groups,
        convention='Independent random streams: compare conditional moments with analytic standard errors, not seed-matched trajectories.')
    print(json.dumps(result),flush=True)
    return result


def native_restart(out):
    records = []
    for method in ('diffusive','maxwell','cll'):
        p = ThermalWalls((('zlo',1.),('zhi',7.)),temperature=.4,seed=3821,method=method,
            velocity=(.1,-.2,0.),accommodation=1. if method == 'diffusive' else (.3,.7,.8) if method == 'cll' else .4)
        x = np.random.default_rng(823).uniform(2.,6.,(32,3))
        x[:,2] = np.linspace(1.01,6.99,32)
        v = np.random.default_rng(497).normal(0.,.3,(32,3))
        v[:16,2],v[16:,2] = -1.,1.
        frames = list(periodic_md(x,v,Cell((8.,)*3,periodic=(True,True,False)),
                                 potentials=[p],dt=.01,steps=100,pressure=True))
        checkpoint = out/(method+'-native.npz')
        save_checkpoint(checkpoint,frames[3])
        for a,b in zip(restart(checkpoint,steps=97,pressure=True),frames[3:]):
            np.testing.assert_array_equal(a.positions,b.positions)
            np.testing.assert_array_equal(a.velocities,b.velocities)
        records.append(dict(method=method,particles=32,frames=len(frames),exact_restart=True))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--samples',type=int,default=30000)
    args = parser.parse_args()
    if args.samples < 3000 or args.samples%3:
        raise ValueError('sample count must be a multiple of three and at least 3000')
    args.out.mkdir(parents=True,exist_ok=True)
    distributions,trajectories = [],[]
    for face,plane in (('zlo',1.),('zhi',11.)):
        for method,accommodation in (('diffusive',1.),('maxwell',.35),('cll',(.2,.6,.8)),('cll',(1.5,1.7,.8))):
            p = ThermalWalls(((face,plane),),temperature=1.4,seed=98171,method=method,
                            velocity=(.25,-.15,0.),accommodation=accommodation)
            distributions.append(distribution(p,args.lmp,args.samples))
    for face in ('xlo','xhi','ylo','yhi','zlo','zhi'):
        state,hard = configuration(face)
        for method,accommodation,tag in (('maxwell',0.,'maxwell-specular'),('cll',0.,'cll-specular'),
                                        ('cll',tuple(0. if i == 'xyz'.index(face[0]) else 2. for i in range(3)),'cll-retro')):
            p = ThermalWalls(hard.walls,temperature=.4,seed=4831,method=method,accommodation=accommodation)
            for bath in (('nve','nvt','npt') if face.startswith('z') else ('nve','nvt')):
                trajectories.append(compare(face+'-'+tag+'-'+bath,state,p,args.lmp,args.out,bath=bath))
    result = dict(python=platform.python_version(),numpy=np.__version__,distributions=distributions,
        deterministic_trajectories=trajectories,native_continuations=native_restart(args.out),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial EXTRA-FIX',
        conventions='Native scattering uses independent per-step/face/particle-ID streams with the same conditional distributions as the source. Source uses a stateful per-rank RANMAR stream. Compare analytic moments for random events; compare trajectories only at deterministic accommodation endpoints. Canonical native cll maps to source spelling ccl. Tangential CLL coefficients up to two follow the implemented formula, including retroreflection; the manual lists only zero to one. Wall temperature is energy units with kB=1. Separate models supply separate face temperatures/velocities. Collision positions rewind incident flight and advance the outgoing velocity over the remaining time. Zero-temperature native limits are independently tested; source diffuse Rayleigh rejects zero temperature.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
