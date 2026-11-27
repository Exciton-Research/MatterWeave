"""Open container reference contacts, passage and conservative surface work."""

import argparse
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (OpenRegion,BlockRegion,PrismRegion,CylinderRegion,ConeRegion,
                        RegionWall,ExpressionWall,State,Cell)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.region_walls import compare,source_region
from benchmarks.native_physics import reference


def configurations():
    values = [
        ('block-inside',OpenRegion(BlockRegion((3.,7.,3.,7.,3.,7.)),(6,)),(3.7,3.8,6.7),True),
        ('block-outside',OpenRegion(BlockRegion((3.,7.,3.,7.,3.,7.)),(6,)),(3.7,3.8,7.3),True),
        ('prism-inside',OpenRegion(PrismRegion((3.,7.,3.,7.,3.,7.),(.4,.2,-.3)),(6,)),(4.,4.,6.7),True),
        ('prism-outside',OpenRegion(PrismRegion((3.,7.,3.,7.,3.,7.),(.4,.2,-.3)),(6,)),(4.,4.,7.3),True)]
    for axis in 'xyz':
        i = 'xyz'.index(axis)
        a,b = (j for j in range(3) if j != i)
        for where in ('inside','outside'):
            point = [5.,5.,5.]
            point[i],point[a],point[b] = (5.,6.3,5.2) if where == 'inside' else (7.3,6.3,5.2)
            region = OpenRegion(CylinderRegion(axis=axis,center=(5.,5.,5.),radius=2.,lower=3.,upper=7.),(1,2))
            values.append((f'cylinder-{axis}-{where}',region,tuple(point),True))
            point[i],point[a],point[b] = (5.,6.5,5.2) if where == 'inside' else (8.3,5.7,5.2)
            region = OpenRegion(ConeRegion(axis=axis,center=(5.,5.,5.),radii=(3.,1.5),lower=2.,upper=8.),(1,2))
            values.append((f'cone-{axis}-{where}',region,tuple(point),True))
    # A removed lateral surface leaves finite cap disks active on both sides.
    values.append(('caps-only',OpenRegion(CylinderRegion(center=(5.,5.,5.),radius=2.,lower=3.,upper=7.),(3,)),(7.3,5.2,6.7),True))
    values.append(('all-removed',OpenRegion(BlockRegion((3.,7.,3.,7.,3.,7.)),(1,2,3,4,5,6)),(1.,1.,1.),False))
    return values


def passage(lmp,out):
    region = OpenRegion(BlockRegion((3.,7.,3.,7.,3.,7.)),(6,))
    p = RegionWall(region,ExpressionWall('.1*(r-rc)^2',cutoff=1.4))
    x,v = [(5.,5.,6.99),(5.1,5.,7.01)],[(0.,0.,.2),(0.,0.,.2)]
    state = State(range(2),(1.,1.),x,v,Cell((12.,)*3))
    frames = list(periodic_md(x,v,state.cell,potentials=[p],dt=.01,steps=10,pressure=True))
    commands = ['pair_style zero 1.4','pair_coeff * *',source_region(region),
                'fix walls all wall/region container harmonic .1 0 1.4','fix_modify walls energy yes virial yes']
    with TemporaryDirectory() as tmp:
        thermo,atoms = reference(Path(tmp),lmp,state,{},commands,.01,10)
    maximum = max(float(np.max(abs(f.positions-s[:,1:4]))) for f,s in zip(frames,atoms))
    if maximum > 1e-13 or frames[-1].positions[0,2] <= 7.:
        raise AssertionError('open-face passage')
    checkpoint = out/'passage.npz'
    save_checkpoint(checkpoint,frames[4])
    for a,b in zip(restart(checkpoint,steps=6,pressure=True),frames[4:]):
        np.testing.assert_array_equal(a.positions,b.positions)
        np.testing.assert_array_equal(a.velocities,b.velocities)
    return dict(frames=11,max_position=maximum,exact_restart=True,crosses_open_face=True)


def work():
    errors = []
    for dt in (.01,.005,.0025):
        p = RegionWall(OpenRegion(BlockRegion((0.,4.,0.,4.,0.,4.)),(6,),mode='sum'),
                       ExpressionWall('.4*(r-rc)^2',cutoff=1.4))
        frames = list(periodic_md([(.6,.7,3.99)],[(0.,0.,.2)],Cell((12.,)*3),potentials=[p],dt=dt,steps=round(.2/dt)))
        energy = [f.potential_energy+f.kinetic_energy for f in frames]
        errors.append(float(max(abs(e-energy[0]) for e in energy)))
    ratios = [errors[i]/errors[i+1] for i in range(2)]
    if min(ratios) < 3.7:
        raise AssertionError(('open sum work',errors))
    return dict(timesteps=[.01,.005,.0025],max_energy_error=errors,refinement_ratios=ratios,
        convention='Sum mode adds a radial energy for every remaining bounded face on both sides. Reference mode instead changes contact count at the opening; an independent test measures the expected energy jump.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for method in ('lj93','lj126','lj1043','harmonic','morse','colloid'):
        for name,region,point,dynamics in configurations():
            results.append(compare(name+'-'+method,region,point,method,args.lmp,args.out))
            if dynamics and method != 'colloid':
                for bath in ('nve','nvt','npt'):
                    results.append(compare(name+'-'+method+'-'+bath,region,point,method,args.lmp,args.out,6,bath))
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,
        passage=passage(args.lmp,args.out),work=work(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial',
        conventions='Open faces disable the volume restriction and act on both sides. Reference mode sums closed interior contacts, then chooses the closest remaining bounded face outside. Source region/colloid static corrections are preserved. All-axis cones have open caps so the known source interior y-cap direction error is inactive. Partial xy MTK is off; independent thermo computes measure completed velocities. Native sum mode is independently checked for conservative passage through the opening.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
