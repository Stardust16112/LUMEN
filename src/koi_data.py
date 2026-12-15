from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KOI_PATH = ROOT / "data" / "koi_cumulative.csv"
KOI_URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
           "?query=select+*+from+cumulative&format=csv")


def download_koi(force=False):
    """Get NASA's Kepler KOI table. Downloads once, then reuses the saved copy."""
    if KOI_PATH.exists() and not force:
        return pd.read_csv(KOI_PATH)
    df = pd.read_csv(KOI_URL)
    KOI_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(KOI_PATH, index=False)
    return df