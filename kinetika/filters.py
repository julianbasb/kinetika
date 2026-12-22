"""Filtro One-Euro para suavizado de baja latencia de articulaciones 2D/3D."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(dt, 1e-6)
    return r / (r + 1.0)


class OneEuroFilter1D:
    """Filtro adaptativo One-Euro (Casiez et al., 2012) para evitar vibración del esqueleto."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 0.025, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, timestamp: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._t_prev = timestamp
            self._dx_prev = 0.0
            return value

        dt = timestamp - self._t_prev
        if dt <= 1e-6:
            return self._x_prev

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (value - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * value + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat


class PoseSmoother:
    """Aplica filtrado One-Euro a una secuencia de poses (33 x 4: x, y, z, visibility)."""

    def __init__(
        self,
        num_landmarks: int = 33,
        min_cutoff: float = 1.6,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
        min_visibility: float = 0.25,
    ) -> None:
        self.num_landmarks = num_landmarks
        self.min_visibility = min_visibility
        self._filters = [
            [OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff) for _ in range(3)]
            for _ in range(num_landmarks)
        ]

    def reset(self) -> None:
        for row in self._filters:
            for flt in row:
                flt.reset()

    def smooth(self, landmarks: np.ndarray, timestamp: float) -> np.ndarray:
        """Suaviza una pose (33, 4) preservando la visibilidad."""
        out = landmarks.copy().astype(np.float64)
        for i in range(min(self.num_landmarks, out.shape[0])):
            vis = float(out[i, 3]) if out.shape[1] >= 4 else 1.0
            if vis < self.min_visibility:
                # Si la visibilidad es baja, mantenemos el último valor filtrado cuando exista
                if self._filters[i][0]._x_prev is not None:
                    out[i, 0] = self._filters[i][0]._x_prev
                    out[i, 1] = self._filters[i][1]._x_prev
                    out[i, 2] = self._filters[i][2]._x_prev
                continue
            for c in range(3):
                out[i, c] = self._filters[i][c].filter(float(out[i, c]), timestamp)
        return out
