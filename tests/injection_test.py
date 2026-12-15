import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.synthetic import make_lightcurve
from src.pipeline import analyze

DEPTHS = [0.0001, 0.0002, 0.0005, 0.001, 0.005]   # 0.01% ... 0.5%
TRIALS = 15                                        # fake planets per depth

rng = np.random.default_rng(42)
rows = []

for depth in DEPTHS:
    found = 0
    for _ in range(TRIALS):
        period = rng.uniform(1, 10)
        df, truth = make_lightcurve(period, depth, seed=int(rng.integers(1_000_000_000)))
        _, res = analyze(df, frequency_factor=1.0)
        # Success = found the true period to within 1%
        if abs(res["period"] - truth["period"]) / truth["period"] < 0.01:
            found += 1
    rate = 100 * found / TRIALS
    rows.append({"depth_percent": depth * 100, "recovered": found,
                 "trials": TRIALS, "recovery_rate_percent": rate})
    print(f"depth {depth*100:.3f}%  ->  found {found}/{TRIALS}  ({rate:.0f}%)")

os.makedirs("reports", exist_ok=True)
table = pd.DataFrame(rows)
table.to_csv("reports/injection_results.csv", index=False)

plt.figure(figsize=(7, 4))
plt.semilogx(table["depth_percent"], table["recovery_rate_percent"], "o-")
plt.xlabel("Planted transit depth (%)")
plt.ylabel("Recovered (%)")
plt.title("LUMEN recovery curve (noise = 300 ppm per point)")
plt.ylim(-5, 105)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/recovery_curve.png", dpi=150)
plt.show()