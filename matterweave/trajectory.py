"""Write one cell snapshot in LAMMPS custom dump format."""


def write_dump_frame(stream, state, forces, box):
    stream.write(f"ITEM: TIMESTEP\n{state.step}\nITEM: NUMBER OF ATOMS\n{len(forces)}\n")
    cell = getattr(state, 'cell', None) or getattr(getattr(state, 'settings', None), 'cell', None)
    boundaries = ' '.join('pp' if p else 'ff' for p in cell.periodic) if cell else 'pp pp pp'
    if cell is not None and any(cell.tilts):
        lx, ly, lz = cell.lengths
        xy, xz, yz = cell.tilts
        stream.write(f'ITEM: BOX BOUNDS xy xz yz {boundaries}\n')
        for low, high, tilt in ((min(0.,xy,xz,xy+xz), lx+max(0.,xy,xz,xy+xz), xy),
                                (min(0.,yz), ly+max(0.,yz), xz), (0.,lz,yz)):
            stream.write(f'{low:.17g} {high:.17g} {tilt:.17g}\n')
    else:
        stream.write(f'ITEM: BOX BOUNDS {boundaries}\n')
        for length in box:
            stream.write(f"0 {length:.17g}\n")
    charges = getattr(state, 'charges', None)
    charged = charges is not None and any(charges)
    radii = getattr(state,'radii',None)
    spin = getattr(state,'angular_velocities',None)
    axes = getattr(state,'semiaxes',None)
    stream.write("ITEM: ATOMS id type xu yu zu vx vy vz fx fy fz" + (' q' if charged else '') +
                 (' radius omegax omegay omegaz' if radii is not None else '') +
                 (' shapex shapey shapez quatw quati quatj quatk angmomx angmomy angmomz' if axes is not None else '') + '\n')
    types = state.types if state.types is not None else (1,) * len(forces)
    rows = zip(types, state.positions, state.velocities, forces, strict=True)
    for atom_id, (atom_type, x, v, f) in enumerate(rows, 1):
        values = " ".join(format(value, ".17g") for value in (*x, *v, *f))
        suffix = f' {charges[atom_id-1]:.17g}' if charged else ''
        if radii is not None:
            suffix += ' '+' '.join(format(v,'.17g') for v in (radii[atom_id-1],*spin[atom_id-1]))
        if axes is not None:
            suffix += ' '+' '.join(format(v,'.17g') for v in
                (*(2*a for a in axes[atom_id-1]),*state.quaternions[atom_id-1],*state.angular_momenta[atom_id-1]))
        stream.write(f"{atom_id} {atom_type} {values}{suffix}\n")
    stream.flush()
