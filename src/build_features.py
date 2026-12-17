import sys
import time
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import lightkurve as lk

from src.koi_data import download_koi
from src.data_loader import to_dataframe
from src.preprocessing import normalize, flatten, clip_upper_outliers
from src.features import extract_features

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "lumen_features.csv"
QUARTERS = [2, 3, 4, 5]          # four Kepler quarters: ~1 year, enough transits
NEEDED = ["koi_period", "koi_duration", "koi_depth", "koi_model_snr", "koi_impact",
          "koi_prad", "koi_steff", "koi_slogg", "koi_srad", "koi_time0bk"]
META = ["kepoi_name", "kepid", "label", "status"]
FEATURE_COLS = ["log_period", "log_duration_h", "log_depth_ppm", "log_snr",
                "oe_sigma", "oe_rel", "sec_ratio", "sec_sigma",
                "n_transits", "shape_ratio", "depth_scatter", "noise_ppm"]
COLUMNS = META + FEATURE_COLS


def load_targets():
    koi = download_koi()
    koi = koi[koi["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]
    return koi.dropna(subset=NEEDED)        # same rows as Phase 2


def already_done():
    if OUT.exists():
        return set(pd.read_csv(OUT)["kepoi_name"])
    return set()


def save_row(row):
    pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(
        OUT, mode="a", header=not OUT.exists(), index=False)


def get_star_lightcurve(kepid):
    """Download a few quarters, stitch them, copy into memory, delete the files."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        search = lk.search_lightcurve(f"KIC {kepid}", author="Kepler",
                                      cadence="long", quarter=QUARTERS)
        if len(search) == 0:
            return None
        lcs = search.download_all(download_dir=tmp)
        if lcs is None or len(lcs) == 0:
            return None
        raw = to_dataframe(lcs.stitch())
        return pd.DataFrame(raw.to_numpy(dtype=float, copy=True), columns=raw.columns)


def process_star(kepid, rows):
    try:
        df = get_star_lightcurve(kepid)
        err = "no_data"
    except Exception as e:
        df, err = None, f"download_failed: {type(e).__name__}"

    if df is not None:
        df = clip_upper_outliers(flatten(normalize(df)))

    out = []
    for _, r in rows.iterrows():
        row = {"kepoi_name": r["kepoi_name"], "kepid": kepid,
               "label": int(r["koi_disposition"] == "CONFIRMED")}
        if df is None:
            row["status"] = err
        elif r["koi_duration"] / 24 >= r["koi_period"]:
            row["status"] = "bad_ephemeris"
        else:
            try:
                res = {"period": r["koi_period"], "t0": r["koi_time0bk"],
                       "duration_hours": r["koi_duration"]}
                row.update(extract_features(df, res))
                row["status"] = "ok"
            except Exception as e:
                row["status"] = f"feature_error: {type(e).__name__}"
        out.append(row)
    return out


def main(n_stars):
    koi = load_targets()
    stars = koi["kepid"].unique()
    np.random.default_rng(42).shuffle(stars)      # fixed order, so reruns extend the same list
    stars = stars[:n_stars]
    done = already_done()
    t_start = time.time()

    for i, kepid in enumerate(stars, 1):
        rows = koi[(koi["kepid"] == kepid) & ~koi["kepoi_name"].isin(done)]
        if rows.empty:
            continue
        t = time.time()
        results = process_star(kepid, rows)
        for row in results:
            if row["status"].startswith("download_failed"):
                continue                           # network hiccup: retry on the next run
            save_row(row)
        statuses = ",".join(r["status"] for r in results)
        print(f"[{i}/{len(stars)}] KIC {kepid}: {statuses} "
              f"({time.time() - t:.0f}s, {(time.time() - t_start) / 60:.1f} min total)",
              flush=True)
    print("Done.")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)