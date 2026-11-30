"""Clamped ramp geometry and full tilted-cell affine velocity fields."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ramp_velocity_bias,deformation_velocity_bias,kinetic_analysis
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def affine_oracle(s,rates,origin=(0.,0.,0.)):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;lx,ly,lz=map(D,s.cell.lengths);xy,xz,yz=map(D,s.cell.tilts);xx,yy,zz,dxy,dxz,dyz=map(D,rates);ox,oy,oz=map(D,origin);rows=[]
        for px,py,pz in s.positions:
            z=D(pz)/lz;y=(D(py)-yz*z)/ly;x=(D(px)-xy*y-xz*z)/lx;rows.append(tuple(map(float,(xx*x+dxy*y+dxz*z+ox,yy*y+dyz*z+oy,zz*z+oz))))
        return tuple(rows)


class VelocityBiasPhysics(TestCase):
    def test_closed_ramp_clamps_reverse_endpoints_and_lattice_scaling(self):
        s=State(range(5),(1.,)*5,tuple((0.,y,0.) for y in (-1.,0.,1.,2.,3.)),((0.,)*3,)*5);r=ramp_velocity_bias(s,'x',(-2.,4.),'y',(0.,2.));self.assertEqual(tuple(row[0] for row in r),(-2.,-2.,1.,4.,4.));self.assertEqual(r,ramp_velocity_bias(s,0,(4.,-2.),1,(2.,0.)));self.assertEqual(ramp_velocity_bias(s,'x',(1.,2.),'y',(0.,1.),lattice=(2.,2.,3.)),ramp_velocity_bias(s,'x',(2.,4.),'y',(0.,2.)))
        self.assertEqual(ramp_velocity_bias(s,'x',(1.,2.),'y',(0.,1.),ids=(2,))[0],(0.,)*3)
        extreme=State(range(3),(1.,)*3,((-1e308,0.,0.),(0.,)*3,(1e308,0.,0.)),((0.,)*3,)*3);self.assertEqual(tuple(row[0] for row in ramp_velocity_bias(extreme,'x',(-1e308,1e308),'x',(-1e308,1e308))),(-1e308,0.,1e308))

    def test_affine_tilted_cell_literal_100_digit_coordinates(self):
        s=system();rates=(.1,-.04,.02,.03,-.01,.02);origin=(-.05,.02,-.01);expected=affine_oracle(s,rates,origin);actual=deformation_velocity_bias(s,rates,origin_velocity=origin,wrapped=False)
        for a,b in zip(actual,expected):
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=1e-17)
        selected=deformation_velocity_bias(s,rates,ids=(0,2));self.assertEqual(selected[1],(0.,)*3);self.assertEqual(selected[3],(0.,)*3)

    def test_wrapped_images_and_partly_periodic_coordinates(self):
        s=system();moved=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)));rates=(.1,-.04,.02,.03,-.01,.02)
        for f,args in ((deformation_velocity_bias,(rates,)),(ramp_velocity_bias,('x',(-.1,.2),'y',(1.,4.)))):
            a=f(s,*args);b=f(moved,*args)
            for x,y in zip(a,b):
                for first,second in zip(x,y):self.assertAlmostEqual(first,second,delta=5e-16)
            self.assertNotEqual(a,f(moved,*args,wrapped=False))
        cell=Cell((2.,3.,4.),periodic=(True,False,True));s=State((0,),(1.,),((3.,-6.,9.),),((0.,)*3,),cell);self.assertEqual(deformation_velocity_bias(s,(2.,3.,4.,0.,0.,0.)),((1.,-6.,1.),))

    def test_remove_prescribed_field_without_mutating_state(self):
        s=system();rates=(.1,-.04,.02,.03,-.01,.02);bias=deformation_velocity_bias(s,rates);streamed=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,shift)) for row,shift in zip(s.velocities,bias)));r=kinetic_analysis(streamed,bias=deformation_velocity_bias(streamed,rates));expected=kinetic_analysis(s)
        for a,b in zip(r.tensor,expected.tensor):self.assertAlmostEqual(a,b,delta=2e-18)
        self.assertEqual(s.velocities,system().velocities)
        pure=replace(s,velocities=bias);self.assertEqual(kinetic_analysis(pure,bias=bias).energy,0.)

    def test_invalid_zero_width_groups_and_resources(self):
        s=system()
        for args,kwargs in ((('bad',(0.,1.),'x',(0.,1.)),{}),(('x',(0.,1.),'x',(1.,1.)),{}),(('x',(0.,1.),'x',(0.,1.)),dict(lattice=(1.,0.,1.))),(('x',(0.,1.),'x',(0.,1.)),dict(ids=(999,))),(('x',(0.,1.),'x',(0.,1.)),dict(max_atoms=1)),(('x',(0.,1.),'x',(0.,1.)),dict(wrapped=1))):
            with self.assertRaises(ValueError):ramp_velocity_bias(s,*args,**kwargs)
        for state,rates,kwargs in ((replace(s,cell=None),(0.,)*6,{}),(s,(0.,)*5,{}),(s,(float('nan'),)*6,{}),(s,(0.,)*6,dict(max_atoms=1)),(s,(0.,)*6,dict(ids=(0,0)))):
            with self.assertRaises(ValueError):deformation_velocity_bias(state,rates,**kwargs)
        self.assertEqual(deformation_velocity_bias(s,(0.,)*6,ids=()),((0.,)*3,)*4)


@skipUnless(np is not None,'requires arrays extra')
class VelocityBiasContinuation(TestCase):
    def test_prescribed_fields_after_exact_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));biases=(deformation_velocity_bias(current,(.1,-.04,.02,.03,-.01,.02)),ramp_velocity_bias(current,'x',(-.1,.2),'y',(1.,4.)));return tuple((bias,kinetic_analysis(current,bias=bias,axes=axes,remove_com=com)) for bias,axes,com in product(biases,((1,1,1),(1,0,1)),(False,True)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))
