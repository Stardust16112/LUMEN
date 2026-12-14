import numpy as np


def normalize(df):
    """Divide by the median so a normal star = 1.0."""
    df = df.copy()
    med = df["flux"].median()
    df["flux"] = df["flux"] / med
    df["flux_err"] = df["flux_err"] / med
    return df


def flatten(df, window=73):
    """Remove slow drift using a rolling median (~1.5 days)."""
    df = df.copy()
    trend = df["flux"].rolling(window, center=True, min_periods=1).median()
    df["flux"] = df["flux"] / trend
    return df


def robust_std(flux):
    """Noise level that isn't fooled by the dips."""
    return 1.4826 * np.median(np.abs(flux - np.median(flux)))


def clip_upper_outliers(df, sigma=4):
    """Remove spikes upward only. Never remove downward points: those are the dips."""
    limit = 1 + sigma * robust_std(df["flux"])
    return df[df["flux"] < limit].reset_index(drop=True)


def find_dips(df, sigma=3):
    """Points that are unusually dim."""
    limit = 1 - sigma * robust_std(df["flux"])
    return df[df["flux"] < limit]