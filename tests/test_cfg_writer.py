"""CFG geometry, identity, display expansion, bounds and array snapshots."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,CFGWriter,write_cfg

try:
    import numpy as np
except ImportError:
    np=None


def parse(path):
    lines=Path(path).read_text().splitlines();n=int(lines[0].split('=')[1]);scale=float(lines[1].split('=')[1].split()[0]);matrix=tuple(tuple(float(lines[2+3*i+j].split('=')[1].split()[0]) for j in range(3)) for i in range(3));assert lines[11]=='.NO_VELOCITY.';width=int(lines[12].split('=')[1]);names=tuple(lines[13+i].split('=')[1].strip() for i in range(width-3));start=13+width-3;owners=[]
    for i in range(n):
        mass=float(lines[start+3*i]);element=lines[start+3*i+1].strip();values=tuple(map(float,lines[start+3*i+2].split()));assert len(values)==width;owners.append(dict(mass=mass,element=element,fractional=values[:3],auxiliary=dict(zip(names,values[3:]))))
    assert len(lines)==start+3*n
    return scale,matrix,names,owners


def frame_cell(frame):
    cell=getattr(frame,'cell',None) or getattr(getattr(frame,'settings',None),'cell',None)
    return cell if cell is not None else Cell(tuple(frame.settings.box))


def state(skew=True,partial=False):
    cell=Cell((3.,4.,5.),(.3,-.2,.1) if skew else (0.,)*3,(True,False,True) if partial else (True,)*3);fractions=((-1.25,1.2,2.3),(.2,.3,.4));return State((7,3),(12.011,1.008),tuple(cell.cartesian(row) for row in fractions),((.1,.2,.3),(-.2,.3,.1)),cell,step=17,types=(2,1),charges=(.2,-.2))


class CFGFormat(TestCase):
    def test_scaled_geometry_auxiliary_fields_and_explicit_elements(self):
        s=state(partial=True)
        with TemporaryDirectory() as tmp:
            with CFGWriter(Path(tmp)/'frame.cfg',type_elements={1:'H',2:'C'},preserve_ids=True,auxiliary=('id','type','mass','vx','vy','vz','q','fx','fy','fz')) as writer:writer.write(s,forces=((1.,2.,3.),(-1.,-2.,-3.)))
            scale,matrix,names,owners=parse(Path(tmp)/'frame.cfg');self.assertEqual(scale,1.);self.assertEqual(matrix,s.cell.vectors);self.assertEqual([row['element'] for row in owners],['C','H']);self.assertEqual([row['auxiliary']['id'] for row in owners],[7.,3.]);self.assertEqual(owners[0]['mass'],12.011)
            for row,expected in zip(owners,((.75,1.2,.3),(.2,.3,.4))):
                for a,b in zip(row['fractional'],expected):self.assertAlmostEqual(a,b,delta=5e-16)
            self.assertEqual(owners[1]['auxiliary']['fy'],-2.)

    def test_source_unwrapped_display_expansion_and_default_carbon_placeholder(self):
        s=state()
        with TemporaryDirectory() as tmp:
            write_cfg(Path(tmp)/'out.cfg',[s],unwrap=True,auxiliary=());scale,matrix,names,owners=parse(Path(tmp)/'out.cfg');self.assertEqual(scale,10.);self.assertEqual(names,());self.assertTrue(all(row['element']=='C' for row in owners))
            for row,position in zip(owners,s.positions):
                fraction=tuple(10*v-4.5 for v in row['fractional']);actual=s.cell.cartesian(fraction)
                for a,b in zip(actual,position):self.assertAlmostEqual(a,b,delta=4e-14)

    def test_exclusive_ordinal_files_preserve_duplicate_steps_and_validation_before_create(self):
        s=state()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);pattern=root/'frame.*.cfg'
            with CFGWriter(pattern) as writer:
                self.assertEqual(writer.write(s),root/'frame.0.cfg');self.assertEqual(writer.write(s),root/'frame.1.cfg')
            with self.assertRaises(ValueError):writer.write(s)
            before=(root/'frame.0.cfg').read_bytes()
            with self.assertRaises(FileExistsError):write_cfg(pattern,[s])
            self.assertEqual((root/'frame.0.cfg').read_bytes(),before)
            with self.assertRaises(ValueError):write_cfg(root/'single.cfg',[s,s])
            for kwargs,frame in [({'max_atoms':1},s),({'max_values':2},s),({'max_bytes':10},s),({'preserve_ids':True},replace(s,ids=(0,1))),({'type_elements':{1:'H'}},s),({'auxiliary':('fx',)},s),({},replace(s,cell=None))]:
                path=root/'invalid.cfg'
                with self.assertRaises(ValueError):write_cfg(path,[frame],**kwargs)
                self.assertFalse(path.exists())
            with self.assertRaises(ValueError):write_cfg(root/'empty.cfg',[])
            for kwargs in ({'unwrap':1},{'preserve_ids':1},{'auxiliary':'id'},{'auxiliary':('id','id')},{'auxiliary':('unknown',)},{'max_atoms':0},{'type_elements':((1,'C'),(1,'H'))}):
                with self.assertRaises(ValueError):CFGWriter(root/'invalid.cfg',**kwargs)
            for pattern in ('frame.*.*.cfg','*/frame.cfg'):
                with self.assertRaises(ValueError):CFGWriter(root/pattern)

    def test_body_sphere_and_charge_velocity_columns_and_bad_force_rows(self):
        s=replace(state(),semiaxes=((.1,.2,.3),(.2,.3,.4)),quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((1.,2.,3.),)*2,charge_velocities=(.03,-.02))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'body.cfg';write_cfg(path,[s],auxiliary=('shapex','shapey','shapez','quatw','angmomz','qvelocity'));owners=parse(path)[3];self.assertEqual(owners[0]['auxiliary'],dict(shapex=.2,shapey=.4,shapez=.6,quatw=1.,angmomz=3.,qvelocity=.03))
            sphere=replace(state(),radii=(.2,.3),angular_velocities=((.1,.2,.3),)*2);write_cfg(Path(tmp)/'sphere.cfg',[sphere],auxiliary=('radius','omegaz'));self.assertEqual(parse(Path(tmp)/'sphere.cfg')[3][1]['auxiliary'],dict(radius=.3,omegaz=.3))
            for forces in (((1.,),),((float('nan'),0.,0.),)*2,((1.,0.,0.),)):
                path=Path(tmp)/'bad.cfg'
                with self.assertRaises(ValueError):
                    with CFGWriter(path,auxiliary=('fx',)) as writer:writer.write(s,forces=forces)
                self.assertFalse(path.exists())

    def test_cli_filename_guard_sampling_and_last_snapshot(self):
        import json,os,subprocess,sys
        import matterweave
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=[[1.,2.,3.]],velocities=[[.1,.2,.3]],masses=[1.008],types=[1],box=[8.,8.,8.],potentials=[],dt=.001,steps=3)));env=dict(os.environ);env['PYTHONPATH']=str(Path(matterweave.__file__).resolve().parent.parent)+os.pathsep+env.get('PYTHONPATH','');common=[sys.executable,'-m','matterweave','--input',str(source),'--backend','python','--dump-format','cfg','--dump-every','2','--dump-elements','H'];done=subprocess.run([*common,'--dump',str(root/'snapshot.*.cfg')],cwd=root,env=env,capture_output=True,text=True,timeout=60);self.assertEqual(done.returncode,0,done.stderr);self.assertEqual(len(list(root.glob('snapshot.*.cfg'))),3);last=parse(root/'snapshot.2.cfg')[3][0];self.assertEqual(last['element'],'H');self.assertAlmostEqual(last['fractional'][0],(1.+.0003)/8,delta=5e-16)
            done=subprocess.run([*common,'--dump',str(root/'invalid.cfg')],cwd=root,env=env,capture_output=True,text=True,timeout=60);self.assertNotEqual(done.returncode,0);self.assertFalse((root/'invalid.cfg').exists())


@skipUnless(np is not None,'NumPy is optional')
class CFGArrayFrames(TestCase):
    def test_native_point_and_body_frames_include_forces_and_current_npt_cell(self):
        from matterweave import IsotropicNPT,ZeroPair
        from matterweave.array_md import periodic_md
        for body in (False,True):
            s=state(False);geometry=dict(semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2) if body else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[ZeroPair(1.)],dt=.001,steps=2,npt=IsotropicNPT(.02,.001,.3,1.),**geometry))
            with TemporaryDirectory() as tmp:
                write_cfg(Path(tmp)/'frame.*.cfg',frames,auxiliary=('fx','fy','fz','shapex') if body else ('fx','fy','fz'));scale,matrix,names,owners=parse(Path(tmp)/'frame.2.cfg');self.assertEqual(matrix,frame_cell(frames[-1]).vectors);self.assertTrue(all(row['auxiliary']['fx']==0. for row in owners));self.assertNotEqual(matrix,s.cell.vectors)
