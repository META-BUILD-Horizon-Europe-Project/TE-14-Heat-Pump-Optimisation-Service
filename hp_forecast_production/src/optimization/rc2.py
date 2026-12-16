"""Air and fabric thermal network, K/kW and kWh/K, with exact 15-minute dynamics."""
from dataclasses import dataclass, astuple
from functools import lru_cache

import numpy as np
from scipy.linalg import expm, toeplitz


@dataclass(frozen=True)
class RC2Params:
    r_out: float
    r_mass: float
    c_air: float
    c_mass: float
    gains_kw: float
    cop: float = 3.0

    def validate(self):
        values = np.asarray(astuple(self), dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("2R2C parameters must be finite and positive")
        return self

    def matrices(self):
        return dynamics(self)


@lru_cache(maxsize=256)
def dynamics(p):
    """x_next = A x + B [Tout, electric kW, 1]. Both states start at Tin."""
    p.validate()
    outside = 1 / (p.r_out * p.c_air)
    coupling = 1 / (p.r_mass * p.c_air)
    mass = 1 / (p.r_mass * p.c_mass)
    generator = np.zeros((5, 5))
    generator[0] = [-outside-coupling, coupling, outside, p.cop/p.c_air, p.gains_kw/p.c_air]
    generator[1, :2] = [mass, -mass]
    step = expm(.25 * generator)
    step.setflags(write=False)
    return step[:2, :2], step[:2, 2:]


@lru_cache(maxsize=128)
def responses(p, n):
    """Affine open-loop response matrices used by the optimiser."""
    a, b = dynamics(p)
    row = np.array([1., 0.])
    initial = np.zeros(n)
    impulse = np.zeros((n, 3))
    for k in range(n):
        impulse[k] = row @ b
        row = row @ a
        initial[k] = row.sum()
    matrices = [toeplitz(col, np.zeros(n)) for col in impulse.T]
    for arr in [initial, *matrices]:
        arr.setflags(write=False)
    return initial, *matrices
