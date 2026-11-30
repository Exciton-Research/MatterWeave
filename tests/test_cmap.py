"""CMAP periodic surfaces, conservative gradients, import and full continuation."""

from dataclasses import replace
from itertools import product
import json
from math import sin,cos,pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CMAP,State,Cell,evaluate,read_lammps_data
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate

try:
    import numpy as np
except ImportError:
    np=None


def function(phi,psi):
    return .3+cos(phi)+.3*sin(psi)+.2*sin(phi)*cos(psi)


def grid():
    return tuple(tuple(function(i*pi/12-pi,j*pi/12-pi) for j in range(24)) for i in range(24))


def model():return CMAP(((0,1,2,3,4,1),),((1,grid()),))


def system(phi=-1.1,psi=.7):
    fourth=(1.,cos(phi),sin(phi))
    fifth=(fourth[0]-cos(psi),fourth[1]-sin(phi)*sin(psi)+.3*cos(phi),
        fourth[2]+cos(phi)*sin(psi)+.3*sin(phi))
    positions=tuple(tuple(v+5. for v in row) for row in ((0.,1.,0.),(0.,0.,0.),(1.,0.,0.),fourth,fifth))
    return State(range(5),(1.,1.2,.8,1.1,.9),positions,
        ((.03,.01,-.02),(-.01,.02,.01),(.02,-.01,.01),(-.02,.01,-.01),(.01,-.02,.02)),Cell((16.,)*3))


def write_map(path,values=None):
    values=grid() if values is None else values
    path.write_text('# Synthetic CMAP test energies\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in values)+'\n')


def write_data(path,state=None,header='crossterms'):
    s=system() if state is None else state
    path.write_text('CMAP import test\n\n5 atoms\n1 atom types\n1 '+header+'\n\n'+
        '0 16 xlo xhi\n0 16 ylo yhi\n0 16 zlo zhi\n\nMasses\n\n1 1\n\nAtoms # full\n\n'+
        '\n'.join(f'{i+11} 1 1 0 '+' '.join(format(v,'.17g') for v in row) for i,row in enumerate(s.positions))+
        '\n\nCMAP\n\n1 1 11 12 13 14 15\n')


class CMAPPhysics(TestCase):
    def test_independent_map_nodes_seams_and_interpolation_accuracy(self):
        m=model()
        for i,j in product(range(24),repeat=2):
            phi,psi=i*pi/12-pi,j*pi/12-pi
            energy,dx,dy=m.surface(1,phi,psi)
            self.assertAlmostEqual(energy,function(phi,psi),delta=3e-15)
            self.assertAlmostEqual(dx,-sin(phi)+.2*cos(phi)*cos(psi),delta=4e-5)
            self.assertAlmostEqual(dy,.3*cos(psi)-.2*sin(phi)*sin(psi),delta=4e-5)
        for phi,psi in ((-.83,.23),(2.83,-2.52),(-pi+.01,pi-.02)):
            energy,dx,dy=m.surface(1,phi,psi)
            self.assertAlmostEqual(energy,function(phi,psi),delta=3e-5)
            self.assertEqual(m.surface(1,phi,psi),m.surface(1,phi+2*pi,psi))
            for axis,derivative in enumerate((dx,dy)):
                plus=[phi,psi];minus=[phi,psi];plus[axis]+=1e-6;minus[axis]-=1e-6
                finite=(m.surface(1,*plus)[0]-m.surface(1,*minus)[0])/2e-6
                self.assertAlmostEqual(derivative,finite,delta=2e-9)
        for a,b in zip(m.surface(1,-pi,.37),m.surface(1,pi,.37)):
            self.assertEqual(a,b)
        m=CMAP(((0,1,2,3,4,1),),((1,((.7,)*24,)*24),),energy_scale=2.)
        result=evaluate(system(),(m,),virial=True)
        self.assertAlmostEqual(result.energy,1.4,delta=3e-16)
        self.assertEqual(result.forces,((0.,)*3,)*5)

    def test_cartesian_all_affine_derivatives_and_chain_order(self):
        s=system();m=model();result=evaluate(s,(m,),virial=True);h=1e-6
        self.assertAlmostEqual(result.energy,m.surface(1,-1.1,.7)[0],delta=5e-15)
        for i,axis in product(range(5),range(3)):
            values=[]
            for sign in (-1,1):
                positions=[list(v) for v in s.positions];positions[i][axis]+=sign*h
                values.append(evaluate(replace(s,positions=positions),(m,)).energy)
            self.assertAlmostEqual(result.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-9)
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for a,b in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                positions=tuple(rotate(rotation,transform(row)) for row in s.positions)
                values.append(evaluate(replace(s,positions=positions,cell=cell),(m,)).energy)
            self.assertAlmostEqual(result.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=4e-9)
        for axis in range(3):self.assertAlmostEqual(sum(row[axis] for row in result.forces),0.,delta=2e-16)
        from matterweave.potentials import _cross
        moments=tuple(_cross(x,f) for x,f in zip(s.positions,result.forces))
        for axis in range(3):self.assertAlmostEqual(sum(row[axis] for row in moments),0.,delta=4e-15)
        reverse=replace(m,crossterms=((4,3,2,1,0,1),))
        self.assertAlmostEqual(evaluate(s,(reverse,)).energy,m.surface(1,.7,-1.1)[0],delta=5e-15)
        self.assertNotAlmostEqual(result.energy,evaluate(s,(reverse,)).energy)

    def test_periodic_images_particle_ids_and_surface_scaling(self):
        s=system();m=model();result=evaluate(s,(m,),virial=True)
        shifts=((16,0,0),(0,-16,0),(16,0,16),(0,16,0),(-16,0,0))
        shifted=replace(s,positions=tuple(tuple(x+d for x,d in zip(row,shift)) for row,shift in zip(s.positions,shifts)))
        other=evaluate(shifted,(m,),virial=True)
        self.assertAlmostEqual(result.energy,other.energy,delta=1e-14)
        for a,b in zip(result.forces,other.forces):
            for v,w in zip(a,b):self.assertAlmostEqual(v,w,delta=2e-14)
        labels=(7,11,19,23,51);order=(3,0,4,1,2)
        alias=replace(m,crossterms=((*labels,1),))
        state=replace(s,ids=tuple(labels[i] for i in order),masses=tuple(s.masses[i] for i in order),
            positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order))
        other=evaluate(state,(alias,))
        self.assertEqual(other.energy,result.energy)
        self.assertEqual(other.forces,tuple(result.forces[i] for i in order))
        self.assertAlmostEqual(evaluate(s,(replace(m,energy_scale=-2.),)).energy,-2*result.energy,delta=2e-15)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_map_file_data_import_validation_and_disabled_terms(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);coefficient=root/'map.cmap';data=root/'molecule.data'
            write_map(coefficient)
            self.assertEqual(CMAP.from_file(coefficient,crossterms=model().crossterms),model())
            for header in ('crossterms','cmap crossterms'):
                write_data(data,header=header);imported=read_lammps_data(data)
                self.assertEqual(imported.topology['CMAP'],((11,12,13,14,15,1),))
                self.assertEqual(imported.rows('CMAP'),model().crossterms)
                self.assertEqual(imported.rows('CMAP',types=[1]),model().crossterms)
                self.assertEqual(imported.rows('CMAP',types=[0]),())
            text=data.read_text()
            for invalid in (text.replace('1 cmap crossterms','2 cmap crossterms'),
                    text.replace('1 1 11 12 13 14 15','1 1 11 12 13 14 14'),
                    text.replace('1 1 11 12 13 14 15','1 X 11 12 13 14 15')):
                data.write_text(invalid)
                with self.assertRaises(ValueError):read_lammps_data(data)
            data.write_text(text.replace('1 1 11 12 13 14 15','1 0 11 12 13 14 15'))
            self.assertEqual(read_lammps_data(data).rows('CMAP',types=[0]),((0,1,2,3,4,0),))
            for text in ('','1 2 3','nan '*576,'0 '*4032):
                coefficient.write_text(text)
                with self.assertRaises(ValueError):CMAP.from_file(coefficient,crossterms=model().crossterms)
        m=model()
        for kwargs in (dict(crossterms=((0,1,2,3,3,1),)),dict(crossterms=((0,1,2,3,4,2),)),
            dict(crossterms=m.crossterms*2),dict(maps=((1,((0.,)*24,)*23),)),
            dict(maps=((1,((True,)*24,)*24),)),dict(energy_scale=float('inf'))):
            with self.assertRaises(ValueError):replace(m,**kwargs)
        with self.assertRaisesRegex(ValueError,'unknown'):evaluate(replace(system(),ids=(7,8,9,10,11)),(m,))
        s=replace(system(),positions=((0.,0.,0.),(1.,0.,0.),(2.,0.,0.),(3.,0.,0.),(4.,0.,0.)))
        with self.assertRaisesRegex(ValueError,'plane'):evaluate(s,(m,))
        self.assertEqual(evaluate(s,(replace(m,crossterms=((0,1,2,3,4,0),)),)).forces,((0.,)*3,)*5)
        self.assertEqual(evaluate(s,(replace(m,energy_scale=0.),)).energy,0.)


@skipUnless(np is not None,'requires arrays extra')
class CMAPRuns(TestCase):
    def test_point_sphere_body_all_baths_exact_continuation(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();m=model()
        with TemporaryDirectory() as tmp:
            for geometry in ({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)):
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),
                        dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(m,),
                        dt=.0005,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);actual=list(restart(path,steps=5,pressure=True))
                    self.assertEqual(len(actual),len(frames)-3)
                    for a,b in zip(actual,frames[3:]):
                        for name in ('positions','velocities','forces','angular_velocities','quaternions','angular_momenta'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_system_and_maps_embedded_staged_protocol(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';coefficient=root/'map.cmap';source=root/'run.json'
                write_data(data);write_map(coefficient)
                params=dict(file=coefficient.name,topology='system')
                potentials=dict(cmap=params) if dictionary else [dict(params,style='cmap')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name,atom_style='full'),
                    potentials=potentials,dt=.0005,stages=[dict(name='free',steps=4),
                        dict(name='bath',steps=4,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertEqual(run.potentials[0],model())
                self.assertEqual(set(map(Path,run.source_paths)),{source,data,coefficient})
                data.unlink();coefficient.unlink();source.unlink()
                frames=list(run_protocol(run,pressure=True));path=root/'restart.npz';save_checkpoint(path,frames[2])
                actual=list(restart(path,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-2)
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.extended_energy,b.extended_energy)
