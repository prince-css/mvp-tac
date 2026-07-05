import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.signal import savgol_filter

# =========================
# Load & Filter
# =========================


CUSTOM_COLORS = [
    "#1f77b4",  # deep blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
]

mpl.rcParams.update({
    "axes.prop_cycle": mpl.cycler(color=CUSTOM_COLORS),
    "figure.figsize": (6, 5),
    "axes.grid": True,
    "grid.alpha": 0.2,
    "grid.linestyle": "--",
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "lines.linewidth": 2,
    "lines.markersize": 7,
})
df = pd.read_csv("hysteresis_results_hi_both_2n.csv")

df = df[(df["force_gt"] >= 0) & (df["force_gt"] <= 2)]
df = df[df["cycle"] <= 5]

df["force_step"] = df["force_gt"].round(1)

# =========================
# Average predicted force per trial per GT step
# =========================
trial_avg = (
    df.groupby(["cycle", "direction", "force_step"])["force_pred"]
    .mean()
    .reset_index()
)

# =========================
# Compute mean & std across trials
# =========================
stats = (
    trial_avg.groupby(["direction", "force_step"])["force_pred"]
    .agg(["mean", "std"])
    .reset_index()
)

loading = stats[stats["direction"]=="LOADING"].sort_values("force_step")
unloading = stats[stats["direction"]=="UNLOADING"].sort_values("force_step")

x_load = loading["force_step"].values
y_load = loading["mean"].values
std_load = loading["std"].values

x_unload = unloading["force_step"].values
y_unload = unloading["mean"].values
std_unload = unloading["std"].values

# =========================
# Smooth mean curves
# =========================
def smooth(y):
    if len(y) >= 7:
        return savgol_filter(y, 11, 2)
    return y

y_load_s = smooth(y_load)
y_unload_s = smooth(y_unload)

# =========================
# Plot
# =========================
plt.figure(figsize=(6,6))

# --- Bands ---
plt.fill_between(
    x_load,
    y_load_s - std_load,
    y_load_s + std_load,
    color="#4C72B0",
    alpha=0.2,
)

plt.fill_between(
    x_unload,
    y_unload_s - std_unload,
    y_unload_s + std_unload,
    color="#31D7EC",
    alpha=0.2,
)

# --- Mean curves ---
plt.plot(x_load, y_load_s, color="#2A4E8A", linewidth=2.5, label="Loading Avg")
plt.plot(x_unload, y_unload_s, color="#31D7EC", linewidth=2.5, label="Unloading Avg")

# --- Distinct colored trial points ---
colors = plt.cm.tab10.colors

for i, cycle in enumerate(sorted(trial_avg["cycle"].unique())):
    trial_data = trial_avg[trial_avg["cycle"] == cycle]

    load_data = trial_data[trial_data["direction"] == "LOADING"]
    unload_data = trial_data[trial_data["direction"] == "UNLOADING"]

    # Loading → higher opacity
    plt.scatter(load_data["force_step"],
                load_data["force_pred"],
                s=20,
                color=colors[i],
                alpha=0.85,
                edgecolors="white",
                linewidth=0.2,
                label=f"Trial {cycle}")

    # Unloading → lower opacity
    plt.scatter(unload_data["force_step"],
                unload_data["force_pred"],
                s=20,
                color=colors[i],
                alpha=0.30,
                edgecolors="white",
                linewidth=0.2)

plt.xlabel("Ground Truth Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("Force Repeatability and Hysteresis")
plt.legend(frameon=False)
plt.tight_layout()
plt.show()