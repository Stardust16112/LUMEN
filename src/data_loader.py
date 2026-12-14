import numpy as np
import pandas as pd
import lightkurve as lk


def download_lightcurve(target="KIC 11446443", quarter=2):
    """Download a Kepler light curve from NASA's MAST archive."""
    results = lk.search_lightcurve(target, author="Kepler", cadence="long", quarter=quarter)
    return results[0].download()


def to_dataframe(lc):
    """Turn a lightkurve object into a plain table: time, flux, flux_err."""
    lc = lc.remove_nans()
    return pd.DataFrame({
        "time": np.asarray(lc.time.value),
        "flux": np.asarray(lc.flux.value),
        "flux_err": np.asarray(lc.flux_err.value),
    })


def load_csv(path):
    """Load your own light curve from a CSV with time, flux columns."""
    df = pd.read_csv(path)
    return df.dropna(subset=["time", "flux"])