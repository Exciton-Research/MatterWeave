"""User-defined integration hooks for the single-node NumPy engine."""

from dataclasses import dataclass, field
import json
from typing import Callable


def _encode_state(state):
    """Freeze callback state as portable JSON, rejecting nonfinite values."""
    try:
        return json.dumps(state, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("integrator state must be finite JSON data") from exc


@dataclass(frozen=True)
class IntegrationContext:
    """Read-only arrays and the absolute destination step for an integration hook.

    Masses have shape (N, 1). Coordinates are unwrapped. The initial hook sees
    the previous completed frame; the final hook sees updated forces and the
    positions and intermediate velocities returned by the initial hook.
    """

    positions: object
    velocities: object
    forces: object
    masses: object
    box: object
    dt: float
    step: int


@dataclass(frozen=True)
class CustomIntegrator:
    """Two fixed-cell integration hooks and their initial JSON-compatible state.

    initial_integrate(context, state) returns positions, velocities, state.
    final_integrate(context, state) returns velocities, state. The engine
    evaluates forces between the hooks. Use a stable name identifying the
    algorithm, its version, and any parameters captured by its functions.
    All evolving information must be in the returned state.
    """

    name: str
    initial_integrate: Callable
    final_integrate: Callable
    initial_state: object = None
    _initial_json: str = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("custom integrator requires a nonempty name")
        if not callable(self.initial_integrate) or not callable(self.final_integrate):
            raise ValueError("custom integrator requires two callable hooks")
        object.__setattr__(self, "_initial_json", _encode_state(self.initial_state))
