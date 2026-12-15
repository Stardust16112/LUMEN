import matplotlib.pyplot as plt
from src.data_loader import load_csv
from src.preprocessing import normalize, flatten, clip_upper_outliers, find_dips
from src.transit_detector import run_bls, peak_depth_percent, in_transit_points
from src.validation import compare
from src.visualization import plot_lightcurve, plot_periodogram, plot_folded

df = load_csv("data/sample_lightcurve.csv")
df = normalize(df)
df = flatten(df)
df = clip_upper_outliers(df)
dips = find_dips(df)

result = run_bls(df)
peak = peak_depth_percent(df, result["period"], result["t0"])

print("--- LUMEN candidate ---")
print(f"Period:   {result['period']:.5f} days")
print(f"Duration: {result['duration_hours']:.2f} hours")
print(f"SNR:      {result['snr']:.1f}")
print(f"Odd-transit depth:  {result['depth_odd']:.2f} %")
print(f"Even-transit depth: {result['depth_even']:.2f} %")

print("\n--- Validation vs NASA (TrES-2 b) ---")
print(f"{'':<18}{'LUMEN':>12}{'NASA':>12}{'error':>12}")
compare("Period (days)", result["period"], 2.470613)
compare("Depth, box (%)", result["depth_percent"], 1.60)
compare("Depth, peak (%)", peak, 1.60)

transits = in_transit_points(df, result["period"], result["t0"], result["duration_hours"])
n_transits = len(set(((transits["time"] - result["t0"]) / result["period"]).round()))
print(f"\nTransits observed: {n_transits}")
plot_lightcurve(df, transits, "Cleaned light curve with detected transits")
plot_periodogram(result["periods"], result["power"], result["period"])
plot_folded(df, result["period"], result["t0"])
plt.show()