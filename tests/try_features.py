from src.data_loader import load_csv
from src.pipeline import analyze
from src.features import extract_features

df = load_csv("data/sample_lightcurve.csv")
df, result = analyze(df)
feats = extract_features(df, result)

for k, v in feats.items():
    print(f"{k:<16} {v:.4f}" if isinstance(v, float) else f"{k:<16} {v}")