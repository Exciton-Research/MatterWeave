"""Pinned LAMMPS DCD output, independent record decoding and ballistic paths."""

import argparse
from dataclasses import replace
import json
from math import floor
from pathlib import Path
import platform
import struct

import numpy as np

from matterweave import (Cell, State, DCDWriter, iter_dcd, read_dcd_header,
                        LennardJones, NoseHoover, IsotropicNPT, TriclinicNPT)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference, write_data
from benchmarks.particle_expressions import continuation
from tests.test_mie import system


def decode(path):
    """Decode source records independently of the package reader/writer."""
    raw = path.read_bytes()
    endian = '<' if raw[:4] == b'\x54\x00\x00\x00' else '>'
    offset, records = 0, []
    while offset < len(raw):
        length = struct.unpack_from(endian+'I', raw, offset)[0]
        end = offset+4+length
        if raw[offset:offset+4] != raw[end:end+4]:
            raise AssertionError('mismatched independent DCD markers')
        records.append(raw[offset+4:end]); offset = end+4
    if offset != len(raw) or records[0][:4] != b'CORD':
        raise AssertionError('incomplete independent DCD file')
    words = struct.unpack(endian+'9if10i', records[0][4:])
    count = struct.unpack(endian+'i', records[2])[0]
    frames = []
    width = 4 if words[10] else 3
    for i in range(3, len(records), width):
        axes = records[i+1:i+4] if words[10] else records[i:i+3]
        xyz = np.array([struct.unpack(endian+str(count)+'f', axis) for axis in axes]).T
        frame = dict(positions=xyz, axes=axes)
        if words[10]:
            frame['cell'] = struct.unpack(endian+'6d', records[i])
        frames.append(frame)
    if len(frames) != words[0]:
        raise AssertionError('independent frame count mismatch')
    return words, frames


def compare(args, geometry, bath, unwrap, interval, ballistic=False, origin=(0.,)*3):
    label = f'{geometry}-{bath}-'+('unwrapped' if unwrap else 'wrapped')+f'-every-{interval}'
    if ballistic:label += '-ballistic'
    if any(origin):label += '-shifted-origin'
    root = args.out/label; root.mkdir(parents=True, exist_ok=True)
    s = system()
    if geometry != 'orthogonal':
        s = replace(s, cell=Cell((10.,)*3, (.8, -.4, .6), (True, geometry != 'partial', True)))
    s = replace(s, positions=tuple(tuple(a+b for a,b in zip(p, (8.9, 0., 0.))) for p in s.positions),
                velocities=tuple(tuple(a+b for a,b in zip(v, (.5, 0., 0.))) for v in s.velocities))
    dt = .0005
    potential = LennardJones(epsilon=.4, cutoff=3.)
    commands = ['pair_style zero 3', 'pair_coeff * *'] if ballistic else ['pair_style lj/cut 3', 'pair_coeff * * .4 1']
    fixes, controls = [], {}
    if bath == 'nvt':
        controls['nvt'] = NoseHoover(.1, .3, tchain=3)
        fixes = ['unfix integrate', 'fix bath all nvt temp .1 .1 .3 tchain 3', 'fix_modify bath temp full']
    elif bath == 'npt':
        controls['npt'] = (IsotropicNPT if geometry == 'orthogonal' else TriclinicNPT)(
            .1, .001, .3, 1., mtk=False, tchain=3, pchain=3)
        target = 'iso' if geometry == 'orthogonal' else 'tri'
        fixes = ['unfix integrate', f'fix bath all npt temp .1 .1 .3 {target} .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0 flip no',
                 'fix_modify bath temp full press tensor']
    commands += [f'dump binary all dcd {interval} source.dcd',
                 'dump_modify binary unwrap '+('yes' if unwrap else 'no')]
    data_file = None
    if any(origin):
        data_file = root/'origin.data'
        write_data(data_file, replace(s, positions=tuple(tuple(a+b for a,b in zip(p, origin)) for p in s.positions)), {})
        text = data_file.read_text()
        for axis, length, offset in zip('xyz', s.cell.lengths, origin):
            text = text.replace(f'0 {length:.17g} {axis}lo {axis}hi', f'{offset:.17g} {offset+length:.17g} {axis}lo {axis}hi')
        data_file.write_text(text)
    rows, atoms, cells = reference(root, args.lmp, s, {}, commands, dt, 8,
                                  fixes=fixes, record_cells=True, independent_thermo=True, data_file=data_file)
    decoded_header, decoded = decode(root/'source.dcd')
    imported = list(iter_dcd(root/'source.dcd', template=s, origin=origin))
    header = read_dcd_header(root/'source.dcd')
    expected_steps = list(range(0, 9, interval))
    if (header.start, header.interval, header.last_step, header.frame_count) != (0, interval, expected_steps[-1], len(expected_steps)):
        raise AssertionError((label, header))
    source_states = [State(tuple(range(1, len(s.ids)+1)), s.masses, tuple(map(tuple, a[:,1:4])),
                           tuple(map(tuple, a[:,4:7])), cell, step=step, types=s.types, charges=s.charges)
                     for step, a, cell in zip(expected_steps, atoms[::interval], cells[::interval])]
    (root/'native.dcd').unlink(missing_ok=True)
    with DCDWriter(root/'native.dcd', dt=dt, interval=interval, unwrap=unwrap) as writer:
        for state in source_states:
            writer.write(state)
    native_header, native_decoded = decode(root/'native.dcd')
    for i in (0, 1, 2, 3, 8, 9, 10, 19):
        if native_header[i] != decoded_header[i]:raise AssertionError((label, 'control word', i))
    cell_error, angle_error, analytic_error = 0., 0., 0.
    for step, data, actual, native, original in zip(expected_steps, imported, decoded, native_decoded, source_states):
        expected = np.asarray(original.positions)
        if not unwrap:
            expected = np.asarray([original.cell.cartesian(tuple(v-floor(v) if flag else v for v, flag in
                zip(original.cell.fractional(p), original.cell.periodic))) for p in expected])
        np.testing.assert_array_equal(data.state.positions, actual['positions']-origin)
        np.testing.assert_array_equal(data.state.positions, expected.astype(np.float32).astype(float)-origin)
        if native['axes'] != actual['axes']:
            raise AssertionError((label, 'coordinate bytes differ from LAMMPS', step))
        cell_error = max(cell_error, float(np.max(abs(np.array(data.state.cell.vectors)-original.cell.vectors))))
        angle_error = max(angle_error, float(np.max(abs(np.array(native['cell'])-actual['cell']))))
        if ballistic:
            exact = np.array(s.positions)+step*dt*np.array(s.velocities)
            if not unwrap:
                exact = np.asarray([s.cell.cartesian(tuple(v-floor(v) if flag else v for v,flag in
                    zip(s.cell.fractional(p), s.cell.periodic))) for p in exact])
            error = float(np.max(abs(actual['positions']-exact.astype(np.float32).astype(float))))
            if error:raise AssertionError((label, 'analytic float32 ballistic coordinates', error))
            analytic_error = max(analytic_error, error)
    if max(cell_error, angle_error) > 2e-13:raise AssertionError((label, cell_error, angle_error))
    native_frames = list(periodic_md(s.positions, s.velocities, s.cell, masses=s.masses, types=s.types,
        potentials=() if ballistic else (potential,), dt=dt, steps=8, pressure=True, **controls))
    error = max(float(np.max(abs(f.positions-(a[:,1:4]-origin)))) for f,a in zip(native_frames, atoms))
    # Triclinic piston splitting is intentionally different; coordinate I/O
    # above still requires identical source coordinate bytes at every frame.
    if error > (5e-6 if geometry == 'triclinic' and bath == 'npt' else 3e-12):
        raise AssertionError((label, 'MD coordinates', error))
    continuation(root/'restart.npz', native_frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    result = dict(case=label, frames=len(imported), coordinate_bytes_equal=True, exact_restart=True,
                  max_cell_error=cell_error, max_cell_record_error=angle_error, max_md_position_error=error)
    if ballistic:result['analytic_ballistic_float32_error'] = analytic_error
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for geometry in ('orthogonal', 'triclinic', 'partial'):
        for bath in ('nve', 'nvt', 'npt') if geometry != 'partial' else ('nve', 'nvt'):
            for unwrap in (False, True):
                for interval in (1, 3):
                    records.append(compare(args, geometry, bath, unwrap, interval))
        for unwrap in (False, True):
            records.append(compare(args, geometry, 'nve', unwrap, 1, ballistic=True))
        if geometry != 'partial':
            for interval in (1, 3):
                records.append(compare(args, geometry, 'nve', True, interval, origin=(2., -3., .5)))
    report = dict(python=platform.python_version(), numpy=np.__version__,
                  reference_commit='06428256f980b63d014d81b9ad973a6141976a1b',
                  controls=len(records), frames=sum(r['frames'] for r in records),
                  coordinate_bytes_equal=all(r['coordinate_bytes_equal'] for r in records),
                  exact_restarts=sum(r['exact_restart'] for r in records), records=records)
    (args.out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
