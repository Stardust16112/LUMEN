import numpy as np
from astropy.timeseries import BoxLeastSquares


def run_bls(df, min_period=0.5, max_period=15.0, frequency_factor=0.5):
    """Search for repeating box-shaped dips. Returns the best candidate."""
    durations = np.arange(0.04, 0.22, 0.02)
    time = df["time"].values
    flux = df["flux"].values
    err = df["flux_err"].values

    bls = BoxLeastSquares(time, flux, dy=err)
    periods = bls.autoperiod(
        durations,
        minimum_period=min_period,
        maximum_period=max_period,
        frequency_factor=frequency_factor,  # finer search grid
    )
    result = bls.power(periods, durations)

    best = int(np.argmax(result.power))
    stats = bls.compute_stats(result.period[best], result.duration[best],
                              result.transit_time[best])
    return {
        "period": float(result.period[best]),
        "t0": float(result.transit_time[best]),
        "duration_hours": float(result.duration[best] * 24),
        "depth_percent": float(result.depth[best] * 100),
        "depth_odd": float(stats["depth_odd"][0] * 100),
        "depth_even": float(stats["depth_even"][0] * 100),
        "snr": float(result.depth_snr[best]),
        "periods": result.period,
        "power": result.power,
    }
def peak_depth_percent(df, period, t0, half_width_hours=0.3):
    """Depth at the very centre of the transit (comparable to NASA's number)."""
    phase = ((df["time"] - t0 + 0.5 * period) % period) - 0.5 * period
    core = df[np.abs(phase) * 24 < half_width_hours]
    return float((1 - core["flux"].median()) * 100)
def in_transit_points(df, period, t0, duration_hours, pad=1.5):
    """Points that fall inside the predicted transit windows."""
    phase = ((df["time"] - t0 + 0.5 * period) % period) - 0.5 * period
    half_window = (duration_hours / 24) * pad / 2
    return df[np.abs(phase) < half_window]