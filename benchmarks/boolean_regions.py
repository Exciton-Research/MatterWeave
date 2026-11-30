"""Boolean source controls, complementary volume checks and moving-wall work."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (Cell,State,RegionWall,PlanarWall,ExpressionWall,UnionRegion,IntersectionRegion,
    SphereRegion,PlaneRegion,BlockRegion,CylinderRegion,OpenRegion,MovingRegion,NoseHoover,AxisNPT,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.region_walls import source_region
from benchmarks.comb import continuation


def complement(region):
    if type(region) in (OpenRegion,MovingRegion):return replace(region,region=complement(region.region))
    return replace(region,side='out' if region.side=='in' else 'in')


def source_regions(region,*,dual=True,retain_zero_rotation=False):
    counter=0;commands=[]
    def emit(region,name):
        nonlocal counter
        if type(region) is UnionRegion and region.side=='out' and dual:
            region=IntersectionRegion(tuple(map(complement,region.regions)))
        if isinstance(region,(UnionRegion,IntersectionRegion)):
            names=[]
            for child in region.regions:
                counter+=1;label='child'+str(counter);emit(child,label);names.append(label)
            commands.append('region '+name+' '+('union' if type(region) is UnionRegion else 'intersect')+' '+
                str(len(names))+' '+' '.join(names)+' side '+region.side+' units box')
        else:
            command=source_region(region).replace('container',name).replace('mw_','mw_'+name+'_')
            if type(region) is MovingRegion and region.angle==0. and not retain_zero_rotation:
                command=command.partition(' rotate ')[0]
            commands.extend(command.splitlines())
    emit(region,'container');return commands


def configurations():
    a=BlockRegion((3.,7.,3.,8.,3.,8.));b=BlockRegion((5.,9.,4.,7.,4.,7.))
    spheres=(SphereRegion((4.,5.,5.),2.5),SphereRegion((6.,5.,5.),2.5))
    yield 'union-spheres',UnionRegion(spheres),(5.,6.7,5.2)
    yield 'intersect-spheres',IntersectionRegion(spheres),(4.8,5.2,5.1)
    yield 'union-blocks',UnionRegion((a,b)),(6.2,5.3,5.2)
    yield 'intersect-blocks',IntersectionRegion((a,b)),(6.2,5.3,5.2)
    yield 'difference',IntersectionRegion((BlockRegion((2.,10.,2.,10.,2.,10.)),
        SphereRegion((6.,6.,6.),1.5,'out'))),(7.8,6.3,6.2)
    yield 'nested',UnionRegion((IntersectionRegion((a,b)),SphereRegion((12.,5.,5.),1.5))),(6.2,5.3,5.2)
    yield 'union-out',UnionRegion((SphereRegion((4.,5.,5.),2.),SphereRegion((10.,5.,5.),2.)),side='out'),(6.2,5.2,5.1)
    yield 'intersect-out',IntersectionRegion((SphereRegion((4.,5.,5.),2.),SphereRegion((6.,5.,5.),2.)),side='out'),(3.8,5.1,5.1)
    yield 'open-union',UnionRegion((OpenRegion(BlockRegion((4.,6.,4.,6.,4.,6.)),(2,)),
        SphereRegion((7.,5.,5.),1.5))),(6.2,5.2,5.3)
    yield 'moving-intersection',IntersectionRegion((
        MovingRegion(PlaneRegion(origin=(3.,3.,3.),normal=(1.,0.,0.)),displacement=('.0002*s',0.,0.)),
        MovingRegion(PlaneRegion(origin=(3.,3.,3.),normal=(0.,1.,0.)),displacement=(0.,'-.0001*s',0.)))),(4.2,4.3,4.1)


def compare(args,name,region,point,method,bath):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=State((0,1),(1.,1.),(point,tuple(x+.015 for x in point)),((.03,-.02,.01),(-.02,.01,-.03)),Cell((20.,)*3))
    law=PlanarWall(method=method,epsilon=.1,sigma=.4,alpha=1.3,length=.9,cutoff=1.8)
    p=RegionWall(region,law)
    dt,steps=.0001,8
    options={};fixes=()
    if bath=='nvt':
        options=dict(nvt=NoseHoover(.2,.2,tchain=1))
        fixes=('unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full')
    elif bath=='npt':
        options=dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False,tchain=1,pchain=1))
        fixes=('unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
            'fix_modify integrate temp full press tensor')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=dt,steps=steps,pressure=True,**options))
    params='.1 1.3 .9 1.8' if method=='morse' else '.1 .4 1.8'
    commands=['pair_style zero 1.8','pair_coeff * *',*source_regions(region),
        'fix walls all wall/region container '+method+' '+params,'fix_modify walls energy yes virial yes']
    thermo,atoms,boxes=reference(root,args.lmp,s,{},commands,dt,steps,fixes=fixes,record_boxes=True,independent_thermo=True)
    maximum=np.zeros(6)
    for f,t,a,box in zip(frames,thermo,atoms,boxes):
        maximum=np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(f.settings.box-box))])
    if max(maximum)>2e-8:raise AssertionError(('Boolean source trajectory',name,maximum))
    continuation(args.out/(name+'.npz'),frames)
    row=dict(case=name,frames=len(frames),exact_restart=True,source_exterior_union_reference='De Morgan intersection',
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_pressure','max_box'),map(float,maximum))))
    print(json.dumps(row),flush=True);return row


def exterior_audit(args):
    root=args.out/'original-source-exterior-union';root.mkdir(parents=True,exist_ok=True)
    region=UnionRegion((SphereRegion((4.,5.,5.),2.),SphereRegion((10.,5.,5.),2.)),side='out')
    s=State((0,),(1.,),((6.2,5.,5.),),((0.,)*3,),Cell((20.,)*3))
    p=RegionWall(region,PlanarWall(method='harmonic',epsilon=1.,cutoff=1.))
    commands=['pair_style zero 1','pair_coeff * *',*source_regions(region,dual=False),
        'fix walls all wall/region container harmonic 1 0 1','fix_modify walls energy yes virial yes']
    rows,atoms=reference(root,args.lmp,s,{},commands,.0001,0)
    actual=evaluate(s,[p],virial=True)
    if abs(actual.energy-.64)>1e-15 or abs(actual.forces[0][0]-1.6)>1e-15:
        raise AssertionError('Boolean union analytic wall reference')
    return dict(native_energy=actual.energy,native_force=actual.forces[0],analytic_energy=.64,analytic_force=(1.6,0.,0.),
        original_source_energy=float(rows[0,1]),original_source_force=atoms[0][:,7:10].tolist(),
        convention='Source RegUnion::surface_exterior flips child sides but rejects a surface if any other '
        'complement matches. The disjoint-sphere control therefore loses its nearby wall. Native uses '
        'the complementary intersection rule. Source trajectories use that explicit intersection as '
        'the independently equivalent reference; original union output remains archived here.')


def work():
    errors=[]
    for dt in (.004,.002,.001):
        children=(MovingRegion(PlaneRegion(normal=(1.,0.,0.)),displacement=('v*s',0.,0.),
                angle='w*s',parameters=(('v',.03*dt),('w',.015*dt))),
            MovingRegion(PlaneRegion(normal=(0.,1.,0.)),displacement=(0.,'v*s',0.),parameters=(('v',-.02*dt),)))
        p=RegionWall(IntersectionRegion(children),ExpressionWall('.2*(r-rc)^2',cutoff=3.))
        frames=list(periodic_md(((2.,2.,1.),),((.1,.2,.3),),Cell((20.,)*3),potentials=[p],dt=dt,steps=round(.1/dt)))
        derivatives=[p.driving_derivative(State((0,),(1.,),f.positions,f.velocities,Cell((20.,)*3),step=f.step)) for f in frames]
        energy=lambda f:f.potential_energy+f.kinetic_energy
        accumulated=maximum=0.
        for i in range(1,len(frames)):
            accumulated+=.5*(derivatives[i-1]+derivatives[i])
            maximum=max(maximum,abs(energy(frames[i])-energy(frames[0])-accumulated))
        errors.append(maximum)
    ratios=[a/b for a,b in zip(errors,errors[1:])]
    if not all(3.8<r<4.2 for r in ratios):raise AssertionError(('Boolean moving-child work refinement',errors,ratios))
    return dict(dt=[.004,.002,.001],duration=.1,energy_minus_driving_work_error=errors,refinement_ratios=ratios)


def moving_audit(args):
    root=args.out/'original-source-child-rotation';root.mkdir(parents=True,exist_ok=True)
    region=next(region for name,region,point in configurations() if name=='moving-intersection')
    s=State((0,),(1.,),((4.2,4.3,4.1),),((0.,)*3,),Cell((20.,)*3))
    p=RegionWall(region,PlanarWall(method='harmonic',epsilon=.1,cutoff=1.8))
    commands=['pair_style zero 1.8','pair_coeff * *',*source_regions(region,retain_zero_rotation=True),
        'fix walls all wall/region container harmonic .1 0 1.8','fix_modify walls energy yes virial yes']
    rows,atoms=reference(root,args.lmp,s,{},commands,.0001,8)
    maximum=energy_error=analytic_error=0.
    for step,(row,a) in enumerate(zip(rows,atoms)):
        actual=evaluate(replace(s,positions=a[:,1:4],velocities=a[:,4:7],step=step),[p])
        expected=(.2*(1.8-(a[0,1]-3.-.0002*step)),.2*(1.8-(a[0,2]-3.+.0001*step)),0.)
        maximum=max(maximum,float(np.max(abs(np.asarray(actual.forces)-a[:,7:10]))))
        energy_error=max(energy_error,abs(actual.energy-row[1]))
        analytic_error=max(analytic_error,max(abs(x-y) for x,y in zip(actual.forces[0],expected)))
    if analytic_error>1e-15 or energy_error>1e-12:raise AssertionError('moving Boolean analytic audit')
    return dict(frames=len(atoms),raw_source_force_difference=maximum,source_energy_difference=energy_error,
        independent_force_error=analytic_error,convention='An explicitly present zero-angle rotate keyword '
        'sets the child rotation flag. Region::surface already transforms child contacts; the Boolean '
        'parent transforms them a second time. This also doubles the translation on that flagged branch. '
        'Native applies each pose once. Matched pure-translation controls omit the unused rotate keyword; '
        'the unchanged original flagged source trajectory is retained separately.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,region,point in configurations():
        for method,bath in product(('harmonic','morse','lj93'),('nve','nvt','npt')):
            rows.append(compare(args,name+'-'+method+'-'+bath,region,point,method,bath))
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=rows,
        exterior_union_audit=exterior_audit(args),driving_work=work(),
        moving_child_audit=moving_audit(args),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial',
        conventions='Boolean allowed volumes with exposed child-surface contacts; membership honors child '
        'sides and open-face geometry. De Morgan exterior unions use explicit source intersections to '
        'avoid the retained original-source exterior-union defect. Static/nested/open/moving-child '
        'controls compare source trajectories in NVE/NVT/selected xy NPT with MTK disabled. Native '
        'moving-child actuator work is checked independently. The child-surface contact construction '
        'does not synthesize composite seam distances and may switch contact energy at clipping boundaries.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
