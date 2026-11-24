"""Write one orthorhombic periodic snapshot in LAMMPS custom dump format."""


def write_dump_frame(stream, state, forces, box):
    stream.write(f"ITEM: TIMESTEP\n{state.step}\nITEM: NUMBER OF ATOMS\n{len(forces)}\n")
    stream.write("ITEM: BOX BOUNDS pp pp pp\n")
    for length in box:
        stream.write(f"0 {length:.17g}\n")
    stream.write("ITEM: ATOMS id type xu yu zu vx vy vz fx fy fz\n")
    types = state.types if state.types is not None else (1,) * len(forces)
    rows = zip(types, state.positions, state.velocities, forces, strict=True)
    for atom_id, (atom_type, x, v, f) in enumerate(rows, 1):
        values = " ".join(format(value, ".17g") for value in (*x, *v, *f))
        stream.write(f"{atom_id} {atom_type} {values}\n")
    stream.flush()
