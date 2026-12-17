import pandas as pd
from src.koi_data import download_koi
from src.build_features import get_star_lightcurve
from src.preprocessing import normalize, flatten, clip_upper_outliers
from src.transit_detector import run_bls
from src.features import extract_features
from src.classifier import predict_planet_probability

KEPID = 11446443   # TrES-2 / Kepler-1

koi = download_koi()
row = koi[koi["kepid"] == KEPID].iloc[0]
print("catalogue:", row["koi_period"], row["koi_duration"], row["koi_disposition"])

raw = get_star_lightcurve(KEPID)                      # same 4 quarters as training
df = clip_upper_outliers(flatten(normalize(raw)))

catalogue_mode = {"period": row["koi_period"], "t0": row["koi_time0bk"],
                  "duration_hours": row["koi_duration"]}
blind_mode = run_bls(df, frequency_factor=1.0)

out = {}
for name, res in [("catalogue ephemeris", catalogue_mode), ("blind BLS", blind_mode)]:
    feats = extract_features(df, res)
    feats["PLANET PROBABILITY"] = predict_planet_probability(feats)
    out[name] = feats

print(pd.DataFrame(out).round(4))