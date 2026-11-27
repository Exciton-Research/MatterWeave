"""Conservative wall tables, independent reference modes and embedded input."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import TabulatedWall,State,Cell,evaluate
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def cubic(r):
    return 1.+r*(.2+r*(-.4+.3*r)),-(.2+r*(-.8+.9*r))


def table(**options):
    x = (.2,.45,.9,1.7,2.5)
    e,f = zip(*(cubic(r) for r in x))
    return TabulatedWall(x,e,f,**options)


def write_table(path):
    lines = ['# Wall table','UNUSED','N 2','','1 .2 1 0','2 3 1 0','','CUBIC','N 5 FP .44 -3.7','']
    for i,r in enumerate((.2,.45,.9,1.7,2.5),1):
        e,f = cubic(r)
        lines.append(f'{i} {r:.17g} {e:.17g} {f:.17g}')
    path.write_text('\n'.join(lines)+'\n',encoding='ascii')


class WallTables(TestCase):
    def test_cubic_oracle_and_stable_cutoff_limits(self):
        for cutoff,mode in product((1.7,2.13,2.5),('none','energy_shift','force_shift')):
            wall = table(cutoff=cutoff,cutoff_mode=mode)
            for r in (.2,.3,.45,.8,.9,1.1,cutoff*(1.-1e-8),cutoff*(1.-1e-15)):
                with localcontext() as context:
                    context.prec = 80
                    rd,rc = Decimal.from_float(r),Decimal.from_float(cutoff)
                    def energy(x):
                        return 1+x*(Decimal('.2')+x*(Decimal('-.4')+Decimal('.3')*x))
                    def gradient(x):
                        return Decimal('.2')+x*(Decimal('-.8')+Decimal('.9')*x)
                    e,f = energy(rd),-gradient(rd)
                    if mode != 'none':
                        e -= energy(rc)
                    if mode == 'force_shift':
                        e -= (rd-rc)*gradient(rc)
                        f += gradient(rc)
                    expected = (float(e),float(f))
                for a,b in zip(wall.energy_force(r),expected):
                    self.assertAlmostEqual(a,b,delta=max(abs(b)*2e-12,1e-30),msg=str((cutoff,mode,r,a,b)))
            self.assertEqual(wall.energy_force(cutoff),(0.,0.))
            self.assertEqual(wall.energy_force(cutoff+1),(0.,0.))

    def test_reference_interpolation_and_offset_conventions(self):
        # Quadratic energy, linear force: splines reproduce each exactly.
        x = (.2,.7,1.4,2.5)
        e = tuple(.4*(r-2.5)**2 for r in x)
        f = tuple(.8*(2.5-r) for r in x)
        for interpolation,resolution in product(('linear','spline'),(2,7,31)):
            wall = TabulatedWall(x,e,f,interpolation=interpolation,resolution=resolution,cutoff=2.13)
            grid = tuple(.2+i*(2.3/(resolution-1)) for i in range(resolution))
            def linear_energy(r):
                i = min(resolution-2,max(j for j,a in enumerate(grid) if a <= r))
                t = (r-grid[i])/(grid[i+1]-grid[i])
                return (1-t)*.4*(grid[i]-2.5)**2+t*.4*(grid[i+1]-2.5)**2
            for r in (.2,.3,.7,1.4,2.129999999):
                u,force = wall.energy_force(r)
                raw = linear_energy(r) if interpolation == 'linear' else .4*(r-2.5)**2
                self.assertAlmostEqual(u,raw-linear_energy(2.13),places=13)
                self.assertAlmostEqual(force,.8*(2.5-r),places=13)
        # Independent force interpolation is deliberately distinguishable.
        wall = TabulatedWall((.2,1.,2.5),(1.,.3,0.),(0.,0.,0.),interpolation='linear')
        self.assertEqual(wall.energy_force(.6)[1],0.)
        self.assertNotEqual(wall.energy_force(.6)[0],wall.energy_force(.61)[0])

    def test_geometry_selection_and_nine_work_derivatives(self):
        s = State((7,19),(1.,2.),((1.,2.,.6),(2.,1.,1.1)),((0.,)*3,)*2)
        p = table(particles=(7,),virial_mode='position')
        result = evaluate(s,[p],virial=True)
        self.assertEqual(result.forces[1],(0.,)*3)
        self.assertAlmostEqual(result.forces[0][2],cubic(.6)[1],places=13)
        self.assertEqual(p.reaction_force(s),tuple(-v for v in result.forces[0]))
        self.assertAlmostEqual(result.virial[4],s.positions[0][0]*result.forces[0][2],places=13)
        self.assertEqual(result.virial_lower,(0.,)*3)
        h = 1e-5
        for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
            energies = []
            for sign in (-1,1):
                x = [list(row) for row in s.positions]
                for row in x:
                    row[b] += sign*h*row[a]
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
            self.assertAlmostEqual(-(energies[1]-energies[0])/(2*h),(result.virial+result.virial_lower)[k],delta=2e-9)
        with self.assertRaisesRegex(ValueError,'periodic'):
            evaluate(replace(s,cell=Cell((8.,)*3)),[p])

    def test_files_validation_and_embedded_spec(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'wall.dat'
            write_table(path)
            p = TabulatedWall.from_file(path,section='CUBIC',interpolation='spline',resolution=23)
            spec = potential_spec(p)
            self.assertNotIn('file',spec)
            self.assertEqual(potential_from_spec(spec),p)
            self.assertEqual(potential_from_spec(dict(style='tabulated_wall',file='wall.dat',section='CUBIC'),base_directory=tmp),table(force_derivatives=(.44,-3.7)))
            path.unlink()
            self.assertEqual(potential_from_spec(spec).energy_force(.7),p.energy_force(.7))
            for text in ('CUBIC\nN 2 FP 1\n','CUBIC\nN 3\n1 .2 1 1\n',
                         'CUBIC\nN 2\n2 .2 1 1\n2 2 0 0\n','CUBIC\nN 2\n1 .2 nan 1\n2 2 0 0\n'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    TabulatedWall.from_file(path,section='CUBIC')
        for options in (dict(face='bad'),dict(distances=(.2,.2,.9,1.7,2.5)),dict(forces=(1.,)),
                        dict(cutoff=.2),dict(cutoff=3.),dict(resolution=1),dict(resolution=3),
                        dict(interpolation='bad'),dict(force_derivatives=(1.,)),dict(particles=()),
                        dict(interpolation='linear',cutoff_mode='force_shift')):
            with self.assertRaises(ValueError):
                replace(table(),**options)
        with self.assertRaisesRegex(ValueError,'inner cutoff'):
            table().energy_force(.1)
        p = TabulatedWall.at_edge(Cell((8.,9.,10.)),'zhi',distances=(.2,2.),energies=(1.,0.),forces=(1.,0.))
        self.assertEqual(p.position,10.)


@skipUnless(np is not None,'requires arrays extra')
class WallTableRuns(TestCase):
    def test_composition_scalar_array_and_exact_pressure_restart(self):
        from matterweave import NoseHoover,AxisNPT,velocity_verlet
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x,v = [(2.,2.,.6),(3.,3.,1.1)],[(.1,.2,.3),(-.2,.1,-.1)]
        cell = Cell((8.,8.,4.),periodic=(True,True,False))
        for interpolation in ('hermite','linear','spline'):
            walls = [table(interpolation=interpolation),table(face='zhi',position=3.,interpolation=interpolation)]
            for bath in ({},dict(nvt=NoseHoover(.2,.2)),dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy'))):
                frames = list(periodic_md(x,v,cell,potentials=walls,dt=.0001,steps=6,pressure=True,**bath))
                if not bath:
                    state = State(range(2),(1.,1.),x,v,cell)
                    for (s,result),frame in zip(velocity_verlet(state,walls,.0001,6),frames):
                        np.testing.assert_allclose(s.positions,frame.positions,atol=1e-15,rtol=0.)
                        self.assertAlmostEqual(result.energy,frame.potential_energy,places=13)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','npt_rates'):
                            if getattr(a,name) is not None:
                                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_file_run_protocol_survives_deleted_sources(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        data = dict(version=1,positions=[(2.,2.,.6),(3.,3.,1.1)],velocities=[(.1,0.,0.),(0.,.1,0.)],
            box=[8.,8.,4.],periodic=[True,True,False],dt=.0001,
            potentials=[dict(style='tabulated_wall',file='wall.dat',section='CUBIC')],
            stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.2)),
                    dict(name='pressure',steps=3,npt=dict(mode='axes',axes=['x','y'],couple='xy',temperature=.1,pressure=.001,tdamp=.2,pdamp=1.))])
        with TemporaryDirectory() as tmp:
            source,wall,checkpoint = Path(tmp)/'run.json',Path(tmp)/'wall.dat',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            write_table(wall)
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(checkpoint,frames[2])
            source.unlink()
            wall.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)
