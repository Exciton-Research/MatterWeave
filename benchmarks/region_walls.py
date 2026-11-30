"""Fixed region walls: primitives, corners, radial laws and source differences."""

import argparse
from dataclasses import replace
import json
from math import fsum,log
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (RegionWall,SphereRegion,CylinderRegion,PlaneRegion,BlockRegion,
                        PlanarWall,State,Cell,NoseHoover,AxisNPT,LennardJones,
                        ConeRegion,PrismRegion,EllipsoidRegion,OpenRegion,MovingRegion)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference
from benchmarks.planar_walls import sphere_data


def geometries():
    records = [
        ('sphere-in',SphereRegion((5.,5.,5.),3.),(7.2,5.3,5.2)),
        ('sphere-out',SphereRegion((5.,5.,5.),3.,'out'),(8.7,5.3,5.2)),
        ('block-in',BlockRegion((4.,7.,4.,7.,4.,7.)),(4.8,6.2,4.7)),
        ('block-out-edge',BlockRegion((4.,7.,4.,7.,4.,7.),'out'),(7.5,7.4,6.1)),
        ('block-out-corner',BlockRegion((4.,7.,4.,7.,4.,7.),'out'),(7.4,7.3,7.5)),
        ('plane-in',PlaneRegion((4.,4.,4.),(.2,.4,1.)),(5.,5.,4.5)),
        ('plane-out',PlaneRegion((4.,4.,4.),(.2,.4,1.),'out'),(4.,4.,3.))]
    for axis in 'xyz':
        i = 'xyz'.index(axis)
        a,b = (j for j in range(3) if j != i)
        for side in ('in','out'):
            point = [0.]*3
            point[i],point[a],point[b] = (3.7,6.3,5.3) if side == 'in' else (7.5,7.4,5.2)
            records.append((f'cylinder-{axis}-{side}',CylinderRegion(axis=axis,center=(5.,5.,5.),
                radius=2.,lower=3.,upper=7.,side=side),tuple(point)))
    records += [('cylinder-infinite',CylinderRegion(center=(5.,5.,5.),radius=2.),(6.3,5.3,5.))]
    return records


def source_region(region,*,shape_rotation=True):
    from matterweave import BreathingRegion
    if type(region) is BreathingRegion:
        variables=[f'variable mw_breath_s equal step-{region.start_step}']
        variables += [f'variable mw_breath_{name} equal {value:.17g}' for name,value in region.parameters]
        names={'s':'v_mw_breath_s',**{name:'v_mw_breath_'+name for name,value in region.parameters},'pi':'PI','e':'exp(1)'}
        expression=(re.sub(r'\b[A-Za-z_][A-Za-z_0-9]*\b',lambda m:names.get(m[0],m[0]),region.radius).replace('**','^') if isinstance(region.radius,str) else f'{region.radius:.17g}')
        variables.append('variable mw_breath_radius equal "'+expression+'"');command=source_region(region.region).split();command[6]='v_mw_breath_radius'
        if shape_rotation:
            variables.append('variable mw_breath_zero equal 0');command.extend('rotate v_mw_breath_zero 0 0 0 0 0 1'.split())
        return '\n'.join(variables+[' '.join(command)])
    if type(region) is MovingRegion:
        variables = [f'variable mw_s equal step-{region.start_step}']
        variables += [f'variable mw_{name} equal {value:.17g}' for name,value in region.parameters]
        names = {'s':'v_mw_s',**{name:'v_mw_'+name for name,value in region.parameters},'pi':'PI','e':'exp(1)'}
        for name,value in zip(('x','y','z','angle'),(*region.displacement,region.angle)):
            expression = (re.sub(r'\b[A-Za-z_][A-Za-z_0-9]*\b',lambda m:names.get(m[0],m[0]),value).replace('**','^')
                          if isinstance(value,str) else f'{value:.17g}')
            variables.append(f'variable mw_{name} equal "{expression}"')
        command = source_region(region.region,shape_rotation=False)+' move v_mw_x v_mw_y v_mw_z rotate v_mw_angle '+\
                  ' '.join(map(str,(*region.origin,*region.axis)))
        return '\n'.join(variables+[command])
    if type(region) is OpenRegion:
        return source_region(region.region)+' '+' '.join('open '+str(i) for i in region.open_faces)
    if type(region) is SphereRegion:
        shape = 'sphere '+' '.join(map(str,(*region.center,region.radius)))
    elif type(region) is PlaneRegion:
        shape = 'plane '+' '.join(map(str,(*region.origin,*region.normal)))
    elif type(region) is BlockRegion:
        shape = 'block '+' '.join(map(str,region.bounds))
    elif type(region) is PrismRegion:
        shape = 'prism '+' '.join(map(str,(*region.bounds,*region.tilts)))
    elif type(region) is EllipsoidRegion:
        shape = 'ellipsoid '+' '.join(map(str,(*region.center,*region.semiaxes)))
    elif type(region) is ConeRegion:
        center = [a for i,a in enumerate(region.center) if i != 'xyz'.index(region.axis)]
        shape = 'cone '+region.axis+' '+' '.join(map(str,(*center,*region.radii,region.lower,region.upper)))
    else:
        center = [a for i,a in enumerate(region.center) if i != 'xyz'.index(region.axis)]
        shape = 'cylinder '+region.axis+' '+' '.join(map(str,(*center,region.radius)))+' '+\
                ('INF' if region.lower is None else str(region.lower))+' '+('INF' if region.upper is None else str(region.upper))
    return 'region container '+shape+' side '+region.side+' units box'


def bare_colloid(r,radius,epsilon,sigma):
    gap = r-radius
    attraction = epsilon/6.*(2*radius*r/(r*r-radius*radius)+log(gap/(r+radius)))
    repulsion = epsilon*sigma**6/7560.*((6*radius-gap)/gap**7+(gap+8*radius)/(gap+2*radius)**7)
    return repulsion-attraction,attraction


def compare(name,region,point,method,lmp,out,steps=0,bath='nve',selected=False,translated=False,diagnostic=False):
    colloid = method == 'colloid'
    x = np.array(point)+np.random.default_rng(843).uniform(-.025,.025,(5,3))
    if translated:
        x += (12.,-12.,12.)
    v = np.random.default_rng(821).normal(0.,.05,(5,3)) if steps else np.zeros((5,3))
    radii = np.linspace(.08,.16,5) if colloid else None
    state = State(range(5),[1.]*5,x,v,Cell((12.,)*3),radii=radii)
    wall = PlanarWall(method=method,epsilon=.1,sigma=.4,alpha=1.3,length=.9,cutoff=1.4)
    p = RegionWall(region,wall,particles=(0,2,4) if selected else None)
    options = dict(nvt=NoseHoover(.2,.2)) if bath == 'nvt' else (
        dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)) if bath == 'npt' else {})
    frames = list(periodic_md(x,v,state.cell,potentials=[p],radii=radii,dt=.0001,steps=steps,pressure=True,**options))
    group = 'selected' if selected else 'all'
    params = '.1 1.3 .9 1.4' if method == 'morse' else '.1 .4 1.4'
    commands = ['pair_style zero 1.4','pair_coeff * *',source_region(region)]
    if selected:
        commands += ['group selected id 1 3 5']
    commands += [f'fix walls {group} wall/region container {method} {params}','fix_modify walls energy yes virial yes']
    fixes = []
    if bath == 'nvt':
        fixes = ['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full']
    elif bath == 'npt':
        fixes = ['unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
                 'fix_modify integrate temp full press tensor']
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = None
        if colloid:
            data = root/'spheres.data'
            sphere_data(data,state)
        thermo,atoms,boxes = reference(root,lmp,state,{},commands,.0001,steps,fixes=fixes,record_boxes=True,
            independent_thermo=True,data_file=data,atom_style='sphere' if colloid else 'full')
    maximum = np.zeros(7)
    raw_energy,raw_force,raw_pressure = 0.,0.,0.
    for f,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        energy,force,pressure = row[1],snapshot[:,7:10],np.array(row[5:11])
        raw_energy = max(raw_energy,abs(f.potential_energy-energy))
        raw_force = max(raw_force,float(np.max(abs(f.forces-force))))
        raw_pressure = max(raw_pressure,float(np.max(abs(np.array(f.pressure_tensor)-pressure))))
        if colloid and not diagnostic:
            # Source region/colloid uses the opposite force, a positive
            # attractive energy term and a radius-independent cutoff offset.
            # Static-only comparison: zero kinetic tensor, so pressure flips.
            force,pressure = -force,-pressure
            offset = wall.epsilon*wall.sigma**6/(7560.*wall.cutoff**9)-wall.epsilon/(6.*wall.cutoff**3)
            correction = []
            for i,position in enumerate(x):
                if selected and i not in (0,2,4):
                    continue
                point_primary = tuple(a%12. for a in position)
                for distance,normal in region.contacts(point_primary):
                    if distance < wall.cutoff:
                        cutoff_energy,_ = bare_colloid(wall.cutoff,float(radii[i]),wall.epsilon,wall.sigma)
                        _,attraction = bare_colloid(distance,float(radii[i]),wall.epsilon,wall.sigma)
                        correction.append(offset-cutoff_energy-2*attraction)
            energy += fsum(correction)
        if type(region) is ConeRegion and region.axis == 'y' and region.side == 'in':
            # Source interior y-cone caps put their force/displacement on z.
            # Use static cap comparisons; midpoint trajectories have no cap
            # inside cutoff. Preserve raw results before this correction.
            force = np.array(force,copy=True)
            for i,position in enumerate(f.positions):
                if selected and i not in (0,2,4):
                    continue
                coordinate = float(position[1])%float(box[1])
                for end,sign in ((region.lower,1.),(region.upper,-1.)):
                    distance = sign*(coordinate-end)
                    if distance < wall.cutoff:
                        _,radial = wall.energy_force(distance,radius=float(radii[i]) if colloid else None)
                        force[i,1] += sign*radial
                        force[i,2] -= sign*radial
                        pressure[1] += distance*radial/np.prod(box)
                        pressure[2] -= distance*radial/np.prod(box)
        maximum = np.maximum(maximum,[np.max(abs(f.positions-snapshot[:,1:4])),np.max(abs(f.velocities-snapshot[:,4:7])),
            np.max(abs(f.forces-force)),abs(f.potential_energy-energy),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.array(f.pressure_tensor)-pressure)),np.max(abs(f.settings.box-box))])
    if max(maximum) > 1e-10 and not diagnostic:
        raise AssertionError((name,maximum))
    exact = None
    if steps:
        checkpoint = out/(name+'.npz')
        save_checkpoint(checkpoint,frames[steps//2])
        for a,b in zip(restart(checkpoint,steps=steps-steps//2,pressure=True),frames[steps//2:]):
            for key in ('positions','velocities','forces','npt_rates'):
                if getattr(a,key) is not None:
                    np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            if a.potential_energy != b.potential_energy or a.extended_energy != b.extended_energy:
                raise AssertionError('inexact region continuation')
        exact = True
    result = dict(case=name,method=method,frames=len(frames),exact_restart=exact,
        raw_energy_difference=raw_energy,raw_force_difference=raw_force,raw_pressure_difference=raw_pressure,
        **{key:float(value) for key,value in zip(('max_position','max_velocity','max_force_corrected','max_energy_corrected',
                    'max_kinetic_energy','max_pressure_corrected','max_cell'),maximum)})
    if diagnostic:
        result['reference_diagnostic'] = 'The source zero-radius cone cap divides by zero in point_on_line_segment, then drops the NaN contact. No corrections are applied to this omitted-contact comparison.'
    print(json.dumps(result),flush=True)
    return result


def fluid(lmp,out,npt):
    x = [(9.+1.2*i,9.+1.2*j,9.+1.2*k) for i in range(-3,4) for j in range(-3,4) for k in range(-3,4)]
    v = np.random.default_rng(419).normal(0.,.05,(len(x),3))
    cell = Cell((18.,)*3)
    state = State(range(len(x)),[1.]*len(x),x,v,cell)
    p = RegionWall(SphereRegion((9.,9.,9.),7.),PlanarWall(epsilon=.2,sigma=.8))
    bath = dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy',mtk=False)) if npt else {}
    frames = list(periodic_md(x,v,cell,model=LennardJones(cutoff=2.5),potentials=[p],dt=.0001,steps=6,pressure=True,**bath))
    commands = ['pair_style lj/cut 2.5','pair_coeff * * 1 1','pair_modify shift yes',
                'region container sphere 9 9 9 7 units box','fix walls all wall/region container lj93 .2 .8 2.5',
                'fix_modify walls energy yes virial yes']
    fixes = (['unfix integrate','fix integrate all npt temp .2 .2 .2 x .001 .001 1 y .001 .001 1 couple xy mtk no tchain 1 pchain 1 fixedpoint 0 0 0',
              'fix_modify integrate temp full press tensor'] if npt else [])
    with TemporaryDirectory() as tmp:
        thermo,atoms,boxes = reference(Path(tmp),lmp,state,{},commands,.0001,6,fixes=fixes,record_boxes=True,independent_thermo=True)
    maximum = np.zeros(7)
    for f,row,snapshot,box in zip(frames,thermo,atoms,boxes):
        maximum = np.maximum(maximum,[np.max(abs(f.positions-snapshot[:,1:4])),np.max(abs(f.velocities-snapshot[:,4:7])),
            np.max(abs(f.forces-snapshot[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(f.settings.box-box))])
    if max(maximum) > 1e-8:
        raise AssertionError('confined spherical fluid '+str(maximum))
    name = 'confined-fluid-343-'+('npt' if npt else 'nve')
    checkpoint = out/(name+'.npz')
    save_checkpoint(checkpoint,frames[3])
    for a,b in zip(restart(checkpoint,steps=3,pressure=True),frames[3:]):
        for key in ('positions','velocities','forces','npt_rates'):
            if getattr(a,key) is not None:
                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.potential_energy != b.potential_energy or a.extended_energy != b.extended_energy:
            raise AssertionError('confined spherical fluid continuation')
    result = dict(case=name,method='lj93',frames=len(frames),exact_restart=True,particles=len(x),
        **{key:float(value) for key,value in zip(('max_position','max_velocity','max_force_corrected','max_energy_corrected',
                    'max_kinetic_energy','max_pressure_corrected','max_cell'),maximum)})
    print(json.dumps(result),flush=True)
    return result


def colloid_work():
    p = RegionWall(SphereRegion((5.,5.,5.),3.),PlanarWall(method='colloid',epsilon=.5,sigma=.8,cutoff=1.4))
    errors = []
    for dt in (.01,.005,.0025):
        frames = list(periodic_md([(7.4,5.2,5.1)],[(.05,.02,.01)],Cell((12.,)*3),potentials=[p],
                                  radii=[.2],dt=dt,steps=round(.5/dt)))
        energy = [f.kinetic_energy+f.potential_energy for f in frames]
        errors.append(float(max(abs(a-energy[0]) for a in energy)))
    ratios = [errors[i]/errors[i+1] for i in range(2)]
    if min(ratios) < 3.8:
        raise AssertionError('native colloid region work')
    return dict(timesteps=[.01,.005,.0025],max_energy_error=errors,refinement_ratios=ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for method in ('lj93','lj126','lj1043','harmonic','morse','colloid'):
        for name,region,point in geometries():
            results.append(compare(name+'-'+method,region,point,method,args.lmp,args.out))
        name,region,point = geometries()[0]
        results.append(compare('selected-'+method,region,point,method,args.lmp,args.out,selected=True))
        results.append(compare('translated-'+method,region,point,method,args.lmp,args.out,translated=True))
        if method != 'colloid':
            for name,region,point in (geometries()[0],geometries()[2],geometries()[5],geometries()[11]):
                for bath in ('nve','nvt','npt'):
                    results.append(compare(name+'-'+method+'-'+bath,region,point,method,args.lmp,args.out,6,bath))
    results += [fluid(args.lmp,args.out,npt) for npt in (False,True)]
    result = dict(python=platform.python_version(),numpy=np.__version__,comparisons=results,colloid_work=colloid_work(),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial COLLOID',
        conventions='Fixed sphere, arbitrary plane, block and all-axis finite/infinite cylinder regions on both sides. Interior multiface contacts and exterior edge/corner nearest points. All six analytic wall laws. Region/colloid source has opposite force, positive rather than negative attractive energy, and radius-independent cutoff offset. Those cases are static only; raw results and closed-form corrections are retained. Other laws have no correction. Pressure uses wall-distance traction; position-based work and nested user wall laws are independently tested. Partial xy MTK is off for matching source trajectories; independent thermo computes measure completed velocities.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
