import numpy as np


def odd_even_test(df, period, t0, duration_hours):
    """Compare the depth of odd and even transits. A planet gives similar depths."""
    time = df["time"].values
    flux = df["flux"].values
    half_width = (duration_hours / 24) / 4  # use the deepest, central part

    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    n = np.round((time - t0) / period).astype(int)
    in_transit = np.abs(phase) < half_width

    odd = flux[in_transit & (n % 2 == 1)]
    even = flux[in_transit & (n % 2 == 0)]

    depth_odd = 1 - odd.mean()
    depth_even = 1 - even.mean()
    err = np.sqrt(odd.std() ** 2 / len(odd) + even.std() ** 2 / len(even))
    sigma = abs(depth_odd - depth_even) / err

    return {
        "depth_odd_percent": depth_odd * 100,
        "depth_even_percent": depth_even * 100,
        "difference_sigma": sigma,
        "passed": sigma < 3,
    }