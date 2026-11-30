"""General data-file lattices, all native atom styles and body orientations."""

from dataclasses import replace
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import read_lammps_data
from matterweave.rotation import matrix,multiply,quaternion,to_space
from tests.test_dump_import import sample
from tests import test_general_dump

try:
    import numpy as np
except ImportError:
    np = None


def data_text(state,style,basis=(.72,-.21,.43,.13),origin=(.3,-.7,1.1)):
    qbasis=quaternion(basis)
    molecular=style in ('molecular','full','bond','angle')
    lines=['General triclinic fixture','',f'{len(state.ids)} atoms',f'{max(state.types)} atom types']
    if molecular:lines+=['1 bonds','1 bond types']
    if style=='ellipsoid':lines+=[str(sum(any(a) for a in state.semiaxes))+' ellipsoids']
    lines += [' '.join(format(v,'.17g') for v in to_space(qbasis,row))+' '+name
        for row,name in zip(state.cell.vectors,('avec','bvec','cvec'))]
    lines += [' '.join(map(str,origin))+' abc origin']
    if style not in ('sphere','ellipsoid'):
        lines += ['','Masses','']+[str(t)+' '+format(m,'.17g') for t,m in zip(state.types,state.masses)]
    lines += ['','Atoms # '+style,'']
    for i,pid in enumerate(state.ids):
        images=(2,-1,1) if i==0 else (0,0,0)
        shift=state.cell.cartesian(images)
        native=tuple(a-b for a,b in zip(state.positions[i],shift))
        position=tuple(a+b for a,b in zip(to_space(qbasis,native),origin))
        row=[pid,9,state.types[i]] if molecular else [pid,state.types[i]]
        if style in ('full','charge'):row.append(state.charges[i])
        if style=='sphere':row += [2*state.radii[i],state.masses[i]/((4*pi/3)*state.radii[i]**3)]
        if style=='ellipsoid':
            a,b,c=state.semiaxes[i];flag=int(any((a,b,c)))
            row += [flag,state.masses[i]/((4*pi/3)*a*b*c) if flag else state.masses[i]]
        lines.append(' '.join(map(str,(*row,*position,*images))))
    if style=='ellipsoid' and any(any(a) for a in state.semiaxes):
        lines += ['','Ellipsoids','']
        for pid,axes,q in zip(state.ids,state.semiaxes,state.quaternions):
            if any(axes):lines.append(' '.join(map(str,(pid,*(2*a for a in axes),*multiply(qbasis,q)))))
    lines += ['','Velocities','']
    for i,pid in enumerate(state.ids):
        row=[pid,*to_space(qbasis,state.velocities[i])]
        if style=='sphere':row += to_space(qbasis,state.angular_velocities[i])
        if style=='ellipsoid':row += to_space(qbasis,state.angular_momenta[i])
        lines.append(' '.join(map(str,row)))
    if molecular:lines += ['','Bonds','','1 1 '+str(state.ids[0])+' '+str(state.ids[1]),'','Bond Coeffs','','1 2. 1.5']
    return '\n'.join(lines)+'\n'


def state_for(style):
    if style=='sphere':return replace(sample('sphere'),charges=(0.,0.))
    if style in ('ellipsoid','mixed'):
        s=replace(sample('ellipsoid'),charges=(0.,0.))
        return (replace(s,semiaxes=(s.semiaxes[0],(0.,)*3),angular_momenta=(s.angular_momenta[0],(0.,)*3))
            if style=='mixed' else s)
    return sample() if style in ('charge','full') else replace(sample(),charges=(0.,0.))


class GeneralDataFiles(TestCase):
    assert_vectors_close = test_general_dump.GeneralTriclinicSnapshots.assert_vectors_close

    def test_every_native_atom_style_and_explicit_images(self):
        for kind in ('atomic','charge','molecular','full','bond','angle','sphere','ellipsoid','mixed'):
            s=state_for(kind);style='ellipsoid' if kind=='mixed' else kind
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'general.data';path.write_text(data_text(s,style))
                imported=read_lammps_data(path)
            actual=imported.state
            self.assert_vectors_close(actual.positions,s.positions)
            self.assert_vectors_close(actual.velocities,s.velocities)
            self.assert_vectors_close(actual.cell.vectors,s.cell.vectors)
            self.assert_vectors_close(imported.source_to_native,tuple(zip(*matrix(quaternion((.72,-.21,.43,.13))))))
            for a,b in zip(actual.masses,s.masses):self.assertAlmostEqual(a,b,delta=2e-15)
            self.assertEqual(actual.charges,s.charges)
            if style in ('molecular','full','bond','angle'):
                self.assertEqual(imported.topology['Bonds'],((1,2,1),))
                self.assertEqual(imported.coefficients['Bond Coeffs'],(('1','2.','1.5'),))
                self.assertEqual(imported.molecule_ids,(9,9))
            if style=='sphere':self.assert_vectors_close(actual.angular_velocities,s.angular_velocities)
            if style=='ellipsoid':
                self.assertEqual(actual.semiaxes,s.semiaxes)
                self.assert_vectors_close(actual.angular_momenta,s.angular_momenta)
                for q,r,axes in zip(actual.quaternions,s.quaternions,s.semiaxes):
                    if any(axes):self.assert_vectors_close(matrix(q),matrix(r))

    def test_general_header_defaults_and_rejected_mixed_cells(self):
        base='Defaults\n\n1 atoms\n1 atom types\n{header}\n\nMasses\n\n1 1.\n\nAtoms # atomic\n\n1 1 .4 -.5 1.4\n'
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'default.data';path.write_text(base.format(header='.3 -.7 1.1 abc origin'))
            actual=read_lammps_data(path).state
            self.assertEqual(actual.cell.lengths,(1.,1.,1.))
            for x,y in zip(actual.positions[0],(.1,.2,.3)):self.assertAlmostEqual(x,y)
            for header in ('.3 -.7 1.1 abc origin\n0 1 xlo xhi',
                '1 0 0 avec\n2 0 0 bvec','1 0 0 avec\n0 1 0 bvec\n0 0 -1 cvec',
                '1 0 0 avec\n1 0 0 avec'):
                path.write_text(base.format(header=header))
                with self.assertRaises(ValueError):read_lammps_data(path)

    @skipUnless(np is not None,'requires arrays extra')
    def test_protocol_embeds_general_data_without_input(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s=state_for('mixed')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'general.data';source=root/'run.json'
            data.write_text(data_text(s,'ellipsoid'))
            source.write_text(json.dumps(dict(version=1,system=dict(file='general.data'),potentials=[],dt=.0001,
                stages=[dict(name='first',steps=3),dict(name='thermalize',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            full=list(run_protocol(read_run(source)));checkpoint=root/'restart.npz';save_checkpoint(checkpoint,full[1])
            data.unlink();source.unlink()
            for a,b in zip(restart(checkpoint,steps=5),full[1:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.quaternions,b.quaternions)
                np.testing.assert_array_equal(a.angular_momenta,b.angular_momenta)


if __name__=='__main__':
    import unittest
    unittest.main()
