import numpy as np
from astropy.timeseries import BoxLeastSquares
from src.preprocessing import robust_std


def _phase(time, period, t0):
    """Time from the nearest predicted transit centre (days)."""
    return ((time - t0 + 0.5 * period) % period) - 0.5 * period


def _safe_div(a, b):
    return float(a / b) if b not in (0, 0.0) and np.isfinite(a) and np.isfinite(b) else np.nan


def extract_features(df, result):
    """Turn a cleaned light curve + BLS result into numbers describing the signal."""
    period, t0 = result["period"], result["t0"]
    dur = result["duration_hours"] / 24            # days
    time = df["time"].values
    flux = df["flux"].values
    err = df["flux_err"].values

    bls = BoxLeastSquares(time, flux, dy=err)
    stats = bls.compute_stats(period, dur, t0)
    depth, depth_err = stats["depth"]

    # 1. Odd vs even depth: planets give the same depth, eclipsing binaries often don't
    d_odd, e_odd = stats["depth_odd"]
    d_even, e_even = stats["depth_even"]
    oe_sigma = _safe_div(abs(d_odd - d_even), np.hypot(e_odd, e_even))
    oe_rel = _safe_div(abs(d_odd - d_even), depth)

    # 2. Secondary eclipse at phase 0.5: a second dip points to two stars
    d_sec, e_sec = stats["depth_phased"]
    sec_ratio = max(_safe_div(d_sec, depth), 0.0)   # only a dip counts as an eclipse
    sec_sigma = max(_safe_div(d_sec, e_sec), 0.0)

    # 3. Number of separate transits actually observed
    n_transits = int(np.sum(np.asarray(stats["per_transit_count"]) > 0))

    # 4. Transit shape: how much deeper is the centre than the shoulders?
    phase = _phase(time, period, t0)
    x = np.abs(phase) / (dur / 2)                  # 0 = centre, 1 = edge of box
    centre = flux[x < 0.25]
    shoulder = flux[(x > 0.5) & (x < 1.0)]
    if len(centre) >= 3 and len(shoulder) >= 3:
        shape = _safe_div(1 - np.median(centre), 1 - np.median(shoulder))
    else:
        shape = np.nan

    # 5. How much does the depth change from one transit to the next?
    epoch = np.round((time - t0) / period).astype(int)
    inside = np.abs(phase) < dur / 2
    depths = []
    for e in np.unique(epoch[inside]):
        m = inside & (epoch == e)
        if m.sum() >= 3:
            depths.append(1 - np.mean(flux[m]))
    if len(depths) >= 3 and np.mean(depths) > 0:
        scatter = float(np.std(depths) / np.mean(depths))
    else:
        scatter = np.nan

    noise_ppm = robust_std(flux) * 1e6
    snr = result.get("snr")
    if snr is None:
        snr = _safe_div(depth, depth_err)

    return {
        "log_period": float(np.log10(period)),
        "log_duration_h": float(np.log10(result["duration_hours"])),
        "log_depth_ppm": float(np.log10(max(depth * 1e6, 1.0))),
        "log_snr": float(np.log10(max(snr, 1e-3))),
        "oe_sigma": oe_sigma,
        "oe_rel": oe_rel,
        "sec_ratio": sec_ratio,
        "sec_sigma": sec_sigma,
        "n_transits": n_transits,
        "shape_ratio": shape,
        "depth_scatter": scatter,
        "noise_ppm": float(noise_ppm),
    }