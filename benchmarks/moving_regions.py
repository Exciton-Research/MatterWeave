"""Rigid region motion, reference trajectories and explicit driving work."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (MovingRegion,RegionWall,PlaneRegion,SphereRegion,BlockRegion,PrismRegion,
                        CylinderRegion,EllipsoidRegion,ConeRegion,OpenRegion,ExpressionWall,State,Cell)
from matterweave.array_md import periodic_md
from benchmarks.region_walls import compare


def configurations():
    bases = (
        ('sphere',SphereRegion((5.,5.,5.),3.),(7.2,5.3,5.2)),
        ('plane',PlaneRegion((4.,4.,4.),(.2,.4,1.)),(5.,5.,4.5)),
        ('block',BlockRegion((3.,7.,3.,7.,3.,7.)),(3.8,6.2,3.7)),
        ('prism',PrismRegion((3.,7.,3.,7.,3.,7.),(.4,.2,-.3)),(4.,5.,4.)),
        ('cylinder',CylinderRegion(center=(5.,5.,5.),radius=2.,lower=2.,upper=8.),(6.3,5.3,5.)),
        ('ellipsoid',EllipsoidRegion((5.,5.,5.),(3.,2.5,2.)),(6.8,5.9,5.7)),
        ('open-cone',OpenRegion(ConeRegion(center=(5.,5.,5.),radii=(3.,1.5),lower=2.,upper=8.),(1,2)),(6.5,5.2,5.)))
    for name,base,point in bases:
        for mode in ('translate','rotate','shake'):
            region = MovingRegion(base,origin=(5.,5.,5.),axis=(1.,2.,3.),
                displacement=('.003*s','-.002*s','.001*s') if mode != 'rotate' else (0.,0.,0.),
                angle='.003*s+.2' if mode == 'rotate' else ('.04*sin(.1*s)+.2' if mode == 'shake' else 0.))
            if mode == 'shake':
                region = MovingRegion(base,origin=(5.,5.,5.),axis=(1.,2.,3.),
                    displacement=('.02*sin(.1*s)','.01*(1-cos(.1*s))',0.),angle='.04*sin(.1*s)+.2')
            rotation,translation,_,_ = region.pose(0)
            relative = np.array(point)-np.array(region.origin)
            world = np.array(region.origin)+np.asarray(rotation)@relative+np.array(translation)
            yield name+'-'+mode,region,tuple(world)


def work():
    errors = []
    for dt in (.004,.002,.001):
        region = MovingRegion(PlaneRegion(),displacement=(0.,0.,'speed*s'),axis=(0.,1.,0.),angle='spin*s',
                              parameters=(('speed',.03*dt),('spin',.02*dt)))
        p = RegionWall(region,ExpressionWall('.2*(r-rc)^2'))
        cell = Cell((12.,)*3)
        frames = list(periodic_md([(2.,3.,1.)],[(.1,.2,.3)],cell,potentials=[p],dt=dt,steps=round(.1/dt)))
        derivatives = [p.driving_derivative(State((0,),(1.,),f.positions,f.velocities,cell,step=f.step)) for f in frames]
        energies = [f.potential_energy+f.kinetic_energy for f in frames]
        accumulated,error = 0.,0.
        for i in range(1,len(frames)):
            accumulated += .5*(derivatives[i-1]+derivatives[i])
            error = max(error,abs(energies[i]-energies[0]-accumulated))
        errors.append(float(error))
    ratios = [errors[i]/errors[i+1] for i in range(2)]
    if min(ratios) < 3.8:
        raise AssertionError(('moving-region work',errors))
    return dict(timesteps=[.004,.002,.001],max_energy_minus_driving_work_error=errors,refinement_ratios=ratios,
        convention='For fixed dt, physical speed/spin are multiplied by dt in the step expressions. Trapezoidal integration of dU/dstep measures actuator work. No bath or changing simulation cell enters this independent NVE work check.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for method in ('lj93','lj126','lj1043','harmonic','morse','colloid'):
        for name,region,point in configurations():
            results.append(compare(name+'-'+method,region,point,method,args.lmp,args.out))
            if method != 'colloid':
                for bath in ('nve','nvt','npt'):
                    results.append(compare(name+'-'+method+'-'+bath,region,point,method,args.lmp,args.out,6,bath))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,work=work(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial',
        conventions='Rigid rotation around a fixed origin followed by translation, driven by global step expressions. Seven primitive/open shapes, linear translation, rotation and sinusoidal shaking, all six radial laws. Region/colloid static comparisons retain the known raw errors and closed-form corrections. Noncolloid NVE/NVT/selected xy NPT trajectories compare the unmodified source motion. Cone caps are open so the source y-cap defect is inactive. Partial xy MTK is off; completed thermo uses independent computes. Native physical work is independently checked with rate parameters scaled by dt.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
