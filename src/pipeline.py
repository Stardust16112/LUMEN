from src.preprocessing import normalize, flatten, clip_upper_outliers
from src.transit_detector import run_bls


def analyze(df, **bls_kwargs):
    """Clean a light curve and search it for transits."""
    df = clip_upper_outliers(flatten(normalize(df)))
    return df, run_bls(df, **bls_kwargs)