"""Locate optional upstream LAMMPS data independently of the engine checkout."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def lammps_source(engine_root=ROOT):
    override = os.environ.get('LAMMPS_SOURCE')
    if override:
        return Path(override).expanduser().resolve()
    parents = Path(engine_root).resolve().parents
    workspace_reference = (parents[1]/'lammps',) if parents[0].name == 'modules' else ()
    for candidate in (*workspace_reference, *parents):
        if (candidate/'src/lammps.cpp').is_file() and (candidate/'potentials').is_dir():
            return candidate.resolve()
    # Retain the legacy default for CLI help and direct path overrides.
    return parents[0]


def lammps_potentials():
    return lammps_source()/'potentials'
