import numpy as np
import pandas as pd


def transit_model(time, period, t0, depth, duration_hours, ingress_fraction=0.2):
    """A trapezoid dip: sloped entry, flat bottom, sloped exit."""
    dur = duration_hours / 24
    half = dur / 2
    ingress = dur * ingress_fraction
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    d = np.abs(phase)

    flux = np.ones_like(time)
    flux[d <= half - ingress] = 1 - depth
    slope = (d > half - ingress) & (d < half)
    flux[slope] = 1 - depth * (half - d[slope]) / ingress
    return flux


def make_lightcurve(period, depth, noise=0.0003, days=90, cadence_min=30,
                    drift=True, seed=None):
    """Fake Kepler-like star with one planted planet.
    noise = scatter of each point (0.0003 = 300 parts per million)."""
    rng = np.random.default_rng(seed)
    time = np.arange(0, days, cadence_min / 1440)

    # Realistic duration: longer orbits have longer transits
    duration_hours = 2.6 * (period / 3.0) ** (1 / 3)
    t0 = rng.uniform(0, period)

    flux = transit_model(time, period, t0, depth, duration_hours)
    flux = flux + rng.normal(0, noise, size=len(time))
    if drift:  # slow brightness wobble, like a real star
        flux = flux * (1 + 0.002 * np.sin(2 * np.pi * time / rng.uniform(10, 30)))

    df = pd.DataFrame({"time": time, "flux": flux, "flux_err": np.full(len(time), noise)})
    truth = {"period": period, "t0": t0, "depth": depth, "duration_hours": duration_hours}
    return df, truth