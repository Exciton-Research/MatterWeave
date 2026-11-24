"""Read a single-node simulation in reduced units from a versioned JSON file."""

import json
from dataclasses import dataclass
from math import isfinite

from .nhchains import NoseHoover
from .npt import IsotropicNPT
from .core import Cell, State
from .minimization import MinimizationSettings
from .potentials import (FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones,
                         LennardJonesMixture, TabulatedPair)
from .special_bonds import SpecialBonds
from .thermostat import Langevin


@dataclass(frozen=True)
class Run:
    state: State
    potentials: tuple
    dt: float
    steps: int
    thermostat: Langevin | None = None
    minimize: MinimizationSettings | None = None
    npt: IsotropicNPT | None = None
    nvt: NoseHoover | None = None
    protocol: dict | None = None


def _unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate field {name!r}")
        fields[name] = value
    return fields


def _numbers(value, name):
    if isinstance(value, list):
        for item in value:
            _numbers(item, name)
    elif type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"{name} requires finite numbers")


def _parse(data):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("expected a run file with version 1")
    unknown = data.keys() - {"version", "positions", "velocities", "masses", "types", "box",
                             "potentials", "dt", "steps", "thermostat", "special_bonds", "minimize", "npt", "nvt", "stages"}
    if unknown:
        raise ValueError(f"unknown run field {min(unknown)!r}")
    if "stages" in data:
        from .protocol import parse_stages
        parse_stages(data)
        base = {k: v for k, v in data.items() if k != "stages"}
        from dataclasses import replace
        return replace(_parse(base), protocol=data)
    for name in ("positions", "velocities", "masses", "types", "box", "dt"):
        if name in data:
            _numbers(data[name], name)
    x = data.get("positions")
    if not isinstance(x, list) or not x:
        raise ValueError("positions must contain at least one particle")
    n = len(x)
    masses = data.get("masses", 1.)
    if not isinstance(masses, list):
        masses = (masses,) * n
    cell = Cell(data["box"]) if "box" in data else None
    if "types" in data and not isinstance(data["types"], list):
        raise ValueError("types must be an array with one type per particle")
    state = State(range(n), masses, x, data.get("velocities", ((0., 0., 0.),) * n), cell,
                  types=data.get("types"))
    dt, steps = data.get("dt", .002), data.get("steps", 20)
    if type(dt) not in (float, int) or dt <= 0 or type(steps) is not int or steps < 0:
        raise ValueError("dt must be positive and steps must be a nonnegative integer")

    models = {"lennard_jones": LennardJones, "lennard_jones_mixture": LennardJonesMixture,
              "tabulated_pair": TabulatedPair, "bonds": HarmonicBonds,
              "angles": HarmonicAngles, "dihedrals": FourierDihedrals}
    specs = data.get("potentials")
    if not isinstance(specs, dict):
        raise ValueError("potentials must be an object containing the named interactions")
    special = None
    if "special_bonds" in data:
        spec = data["special_bonds"]
        if not isinstance(spec, dict) or "lj" not in spec or spec.keys() - {"lj", "bonds"}:
            raise ValueError("special_bonds requires lj weights and optional additional bonds")
        spring = specs.get("bonds", {})
        if not isinstance(spring, dict):
            raise ValueError("expected parameters for bonds")
        edges = [*spring.get("bonds", []), *spec.get("bonds", [])]
        special = SpecialBonds(edges, spec["lj"])
        special._validate_ids(range(n))
        if not any(key in specs for key in ("lennard_jones", "lennard_jones_mixture", "tabulated_pair")):
            raise ValueError("special_bonds requires a nonbonded pair potential")
    terms = []
    for name, settings in specs.items():
        if name not in models or not isinstance(settings, dict):
            raise ValueError(f"expected parameters for a supported potential, got {name!r}")
        for field, value in settings.items():
            if name in ("lennard_jones", "lennard_jones_mixture", "tabulated_pair") and field == "search":
                if value not in ("all", "cell", "auto"):
                    raise ValueError("search must be all, cell, or auto")
            elif name == "lennard_jones_mixture" and field == "mix":
                continue  # Validated by the model.
            else:
                _numbers(value, f"{name}.{field}")
        try:
            if name in ("lennard_jones", "lennard_jones_mixture", "tabulated_pair"):
                term = models[name](**settings, special_bonds=special)
            else:
                term = models[name](**settings)
            if name in ("bonds", "angles", "dihedrals"):
                for group in getattr(term, name):
                    if any(type(i) is not int or not 0 <= i < n for i in group):
                        raise ValueError(f"particle rows must be integers from 0 through {n-1}")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        terms.append(term)
    thermostat = None
    if "thermostat" in data:
        spec = data["thermostat"]
        if not isinstance(spec, dict) or spec.get("style") != "langevin":
            raise ValueError("thermostat requires style 'langevin'")
        thermostat = Langevin(**{key: value for key, value in spec.items() if key != "style"})
    minimization = None
    if "minimize" in data:
        if not isinstance(data["minimize"], dict):
            raise ValueError("minimize must be an object containing convergence and search settings")
        minimization = MinimizationSettings(**data["minimize"])
    npt = None
    if "npt" in data:
        if not isinstance(data["npt"], dict) or cell is None or thermostat is not None:
            raise ValueError("npt requires a settings object, a periodic box, and its own thermostat")
        npt = IsotropicNPT(**data["npt"])
    nvt = None
    if "nvt" in data:
        if not isinstance(data["nvt"], dict) or cell is None or thermostat is not None or npt is not None:
            raise ValueError("nvt requires a settings object, a periodic box, and its own thermostat")
        nvt = NoseHoover(**data["nvt"])
    return Run(state, tuple(terms), dt, steps, thermostat, minimization, npt, nvt)


def read_run(path):
    try:
        with open(path, encoding="utf-8") as stream:
            return _parse(json.load(stream, object_pairs_hook=_unique_fields))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
