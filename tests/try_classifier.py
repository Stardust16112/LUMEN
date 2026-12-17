from src.data_loader import load_csv
from src.pipeline import analyze
from src.features import extract_features
from src.classifier import predict_planet_probability

df, result = analyze(load_csv("data/sample_lightcurve.csv"))
feats = extract_features(df, result)
print("Planet probability:", round(predict_planet_probability(feats), 3))