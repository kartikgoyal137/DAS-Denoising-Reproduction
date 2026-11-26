"""Synthetic test records: synthetic arrivals added to a real event-free FORGE record.

The noise is a whole event-free record (mic-105), so its horizontal and vertical noise
structure is real. Arrivals are Ricker wavelets with peak frequencies of 30-90 Hz, the
band where FORGE events stand above the noise floor.
"""
import numpy as np

from dasdip.data import FORGE_DT

F_BAND = (30.0, 90.0)


def _ricker(t, f):
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def make_clean(nt, nx, n_events=6, seed=0, dt=FORGE_DT):
    rng = np.random.default_rng(seed)
    t = np.arange(nt)[:, None] * dt
    x = np.arange(nx)[None, :]
    clean = np.zeros((nt, nx))
    for i in range(n_events):
        f = rng.uniform(*F_BAND)
        amp = rng.uniform(0.3, 1.0) * rng.choice([-1, 1])
        if i < n_events - 2:
            x0 = rng.uniform(0, nx)
            r = rng.uniform(50, 400)
            v = rng.uniform(1500, 6000)  # traces per second (distances are in traces)
            t0 = rng.uniform(0.05, 0.75)
            tt = t0 + np.sqrt(r ** 2 + (x - x0) ** 2) / v
        else:
            t0 = rng.uniform(0.05, 0.8)
            p = rng.uniform(-1, 1) / rng.uniform(2000, 8000)
            tt = t0 + p * x
        clean += amp * _ricker(t - tt, f)
    return clean


def make_synth(noise, n_events, snr_db):
    clean = make_clean(*noise.shape, n_events=n_events, seed=100 + n_events)
    k = np.sqrt(np.sum(noise ** 2) / np.sum(clean ** 2) * 10 ** (snr_db / 10))
    clean = clean * k
    return clean.astype(np.float32), (clean + noise).astype(np.float32)
