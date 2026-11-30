"""Signed funcfl charge products, mixed grids and self-contained alloys."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import EAM,PeriodicImages,State,Cell,evaluate
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np=None


PARAMETERS=(('X',.1,.1,.02,.1,.3,2.),('Y',.15,.2,-.03,.2,.5,3.),('Z',.2,.15,.04,.15,.4,4.))


def write_files(root,count=2):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);files=[]
    for index,(element,dr,drho,z,beta,k,mass) in enumerate(PARAMETERS[:count],1):
        nr=round(6/dr)+1;nrho=round(24/drho)+1;r=[i*dr for i in range(nr)]
        path=root/(element+'.eam')
        with path.open('w',encoding='ascii') as stream:
            stream.write('Explicit synthetic funcfl grid and signed charge control\n')
            stream.write(f'{index} {mass:.17g} 1 FCC\n{nrho} {drho:.17g} {nr} {dr:.17g} 3.5\n')
            for row in (tuple(k*(i*drho)**2 for i in range(nrho)),tuple(z*x for x in r),tuple(beta*(4-x)**2 for x in r)):
                stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        files.append((element,path))
    return tuple(files)


def dimer(r=1.37):
    return State((7,19),(1.,2.),((2.,2.,2.),(2.+r,2.,2.)),((.01,.02,.03),(-.02,.01,.01)),Cell((12.,)*3),types=(1,2))


def dimer_reference(r):
    _,_,_,zx,bx,kx,_=PARAMETERS[0];_,_,_,zy,by,ky,_=PARAMETERS[1]
    factor=kx*by*by+ky*bx*bx;pair=27.2*.529*zx*zy
    return factor*(4-r)**4+pair*r,-4*factor*(4-r)**3+pair


class FuncflAlloy(TestCase):
    def test_independent_signed_cross_pairs_density_embedding_force_and_work(self):
        with TemporaryDirectory() as tmp:p=EAM.from_funcfl_alloy(write_files(tmp))
        self.assertEqual(p.elements,('X','Y'));self.assertEqual(p.masses,(2.,3.))
        self.assertEqual(p.dr,.15);self.assertEqual(p.drho,.2)
        self.assertEqual(len(p.pair[0]),40);self.assertEqual(len(p.embedding[0]),120)
        for r in (.73,1.37,2.11,2.51):
            actual=evaluate(dimer(r),[p],virial=True);energy,slope=dimer_reference(r)
            self.assertAlmostEqual(actual.energy,energy,delta=8e-14)
            self.assertAlmostEqual(actual.forces[1][0],-slope,delta=9e-14)
            self.assertAlmostEqual(actual.virial[0],-r*slope,delta=1.3e-13)
        self.assertLess(p.pair[1][10],0.)

    def test_common_grid_resampling_polynomial_and_shorter_table_end_clamp(self):
        with TemporaryDirectory() as tmp:
            files=write_files(tmp,3);p=EAM.from_funcfl_alloy(files)
            for i,(_,_,_,z,beta,k,_) in enumerate(PARAMETERS):
                for j in (0,1,7,20):
                    r=j*p.dr
                    self.assertAlmostEqual(p.density[i][j],beta*(4-r)**2,delta=3e-15)
                    self.assertAlmostEqual(p.embedding[i][j],k*(j*p.drho)**2,delta=3e-14)
            # Make X's radial extent shorter. Source resampling retains its
            # last value after the four-point end stencil reaches p=2.
            path=files[0][1];lines=path.read_text().splitlines();grid=lines[2].split();grid[2]='11';grid[4]='1'
            lines[2]=' '.join(grid);lines[4]=' '.join(lines[4].split()[:11]);lines[5]=' '.join(lines[5].split()[:11])
            path.write_text('\n'.join(lines)+'\n');short=EAM.from_funcfl_alloy(files)
            self.assertAlmostEqual(short.density[0][-1],.1*3**2,delta=2e-15)
            self.assertAlmostEqual(short.pair[0][-1],27.2*.529*.02**2,delta=2e-18)

    def test_alias_null_mapping_safe_specification_and_dependency_paths(self):
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp);files=write_files(root);mapping=((1,'X'),(2,'Y'),(3,'X'),(4,None))
            spec=dict(style='eam',format='funcfl_alloy',files=[(element,path.name) for element,path in files],type_elements=mapping)
            p=potential_from_spec(spec,base_directory=root)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            s=dimer();extra=State((7,19,41),(1.,2.,3.),s.positions+(s.positions[1],),s.velocities+((0.,)*3,),s.cell,types=(3,2,4))
            result=evaluate(extra,[p]);expected=evaluate(s,[p])
            self.assertEqual(result.energy,expected.energy);self.assertEqual(result.forces[:2],expected.forces)
            for form in ([spec],{'eam':{k:v for k,v in spec.items() if k!='style'}}):
                path=root/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,
                    masses=s.masses,types=s.types,box=s.cell.lengths,potentials=form,dt=.001,steps=2)))
                run=read_run(path)
                self.assertEqual(run.potentials,(p,))
                for _,f in files:self.assertIn(f.resolve(),run.source_paths)

    def test_invalid_files_mappings_and_grids(self):
        with TemporaryDirectory() as tmp:
            files=write_files(tmp)
            for rows in ((),(files[0],files[0]),(('X',),),('X',)):
                with self.assertRaises(ValueError):EAM.from_funcfl_alloy(rows)
            with self.assertRaisesRegex(ValueError,'active'):EAM.from_funcfl_alloy(files,type_elements=((1,'X'),))
            for mapping in (((1,'X'),(2,[])),((1,'X'),(2,'Y','extra'))):
                with self.assertRaises(ValueError):EAM.from_funcfl_alloy(files,type_elements=mapping)
            path=files[0][1];text=path.read_text();lines=text.splitlines()
            for change in (text+' 99\n',text.replace('0.10000000000000001','nan',1),text[:100]):
                path.write_text(change)
                with self.assertRaises((ValueError,IndexError)):EAM.from_funcfl_alloy(files)
            path.write_text(text)
            for spec in (dict(style='eam',format='funcfl_alloy',files='X.eam'),
                    dict(style='eam',format='funcfl_alloy',files=[['X',7]]),
                    dict(style='eam',format='funcfl_alloy',files=[['X','X.eam']],file='X.eam')):
                with self.assertRaises(ValueError):potential_from_spec(spec,base_directory=tmp)


@skipUnless(np is not None,'requires arrays extra')
class FuncflAlloyRuns(TestCase):
    def test_primitive_point_finite_ensembles_and_deleted_files_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=replace(dimer(),ids=(0,1),cell=Cell((3.2,3.4,3.6)))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);files=write_files(root);p=PeriodicImages(EAM.from_funcfl_alloy(files))
            for geometry in ({},dict(radii=(.2,.3)),dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2)):
                for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                        potentials=[p],dt=.0001,steps=4,pressure=True,**geometry,**bath))
                    path=root/'saved.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=2,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.extended_energy,b.extended_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            path=root/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,
                masses=s.masses,types=s.types,box=s.cell.lengths,dt=.0001,potentials=[dict(style='periodic_images',
                    pair=dict(style='eam',format='funcfl_alloy',files=[(element,f.name) for element,f in files]))],
                stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(path)
            for _,f in files:f.unlink()
            path.unlink();frames=list(run_protocol(run,pressure=True));path=root/'restart.npz';save_checkpoint(path,frames[2])
            actual=list(restart(path,steps=None,pressure=True));self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.extended_energy,b.extended_energy)
