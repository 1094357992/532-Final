"""Deterministic failure injection on raw sensor signals (applied before features)."""
from __future__ import annotations

import numpy as np

MODES = ("dropout", "stuck", "offset", "gain", "time_shift", "spike", "drift")


def inject(signals: dict, mode: str, sensor: str, scale: dict, rng: np.random.Generator, params: dict):
    out = dict(signals)
    x = signals[sensor].astype(np.float32).copy()
    n, T = x.shape
    if mode == "dropout":
        x[:] = np.nan
    elif mode == "stuck":
        x[:] = x[:, :1]
    elif mode == "offset":
        x += float(params.get("offset_sd", 3.0)) * scale[sensor]
    elif mode == "gain":
        x *= 1.0 + float(params.get("gain", 0.05))
    elif mode == "time_shift":
        x = np.roll(x, int(T * float(params.get("shift_frac", 0.1))), axis=1)
    elif mode == "spike":
        k = max(1, T // 100)
        rng_range = float(np.nanmax(x) - np.nanmin(x)) or 1.0
        for i in range(n):
            pos = rng.choice(T, size=k, replace=False)
            x[i, pos] += float(params.get("spike_mag", 0.5)) * rng_range * rng.choice([-1, 1], size=k)
    elif mode == "drift":  # slow drift: offset grows linearly over consecutive cycles, 0 -> drift_sd
        x += (np.linspace(0.0, 1.0, n)[:, None] * float(params.get("drift_sd", 3.0)) * scale[sensor]).astype(np.float32)
    elif mode.startswith("adv_offset"):
        x += float(params["k"]) * scale[sensor]
    else:
        raise ValueError(mode)
    out[sensor] = x
    return out
