import matplotlib.pyplot as plt


def plot_lightcurve(df, dips=None, title="LUMEN light curve"):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["time"], df["flux"], ".", markersize=2, label="brightness")
    if dips is not None:
        ax.plot(dips["time"], dips["flux"], "r.", markersize=4, label="possible dips")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Relative brightness")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig

def plot_periodogram(periods, power, best_period):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(periods, power, lw=0.8)
    ax.axvline(best_period, color="red", ls="--", label=f"best = {best_period:.4f} d")
    ax.set_xlabel("Trial period (days)")
    ax.set_ylabel("BLS power")
    ax.set_title("Periodogram: which period fits best?")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_folded(df, period, t0):
    """Stack every transit on top of each other."""
    phase = ((df["time"] - t0 + 0.5 * period) % period) - 0.5 * period
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(phase * 24, df["flux"], ".", markersize=3)
    ax.set_xlabel("Hours from transit centre")
    ax.set_ylabel("Relative brightness")
    ax.set_title(f"Folded at {period:.4f} days")
    fig.tight_layout()
    return fig