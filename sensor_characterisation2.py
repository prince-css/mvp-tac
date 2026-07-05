import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

df = pd.read_csv("hysteresis_results2.csv")

# Keep only valid force range
df = df[(df["force_gt"] >= 0) & (df["force_gt"] <= 3)]

# Bin force into 0.1N steps
df["force_step"] = df["force_gt"].round(1)

# =========================
# Average per cycle per step
# =========================
cycle_avg = (
    df.groupby(["cycle", "direction", "force_step"])["force_pred"]
    .mean()
    .reset_index()
)

# =========================
# Average across cycles
# =========================
overall_avg = (
    cycle_avg.groupby(["direction", "force_step"])["force_pred"]
    .mean()
    .reset_index()
)

# Separate loading & unloading
loading = overall_avg[overall_avg["direction"] == "LOADING"].sort_values("force_step")
unloading = overall_avg[overall_avg["direction"] == "UNLOADING"].sort_values("force_step")

x_load = loading["force_step"].values
y_load = loading["force_pred"].values

x_unload = unloading["force_step"].values
y_unload = unloading["force_pred"].values

# =========================
# Smooth curves
# =========================
def smooth_curve(y):
    if len(y) >= 5:
        return savgol_filter(y, window_length=5, polyorder=2)
    return y

y_load_smooth = smooth_curve(y_load)
y_unload_smooth = smooth_curve(y_unload)

# =========================
# Plot
# =========================
plt.figure(figsize=(7,5))

# Raw dots (very light)
plt.scatter(df[df["direction"]=="LOADING"]["force_gt"],
            df[df["direction"]=="LOADING"]["force_pred"],
            color="blue", alpha=0.15, s=10)

plt.scatter(df[df["direction"]=="UNLOADING"]["force_gt"],
            df[df["direction"]=="UNLOADING"]["force_pred"],
            color="green", alpha=0.15, s=10)

# Smoothed average curves
plt.plot(x_load, y_load_smooth, color="blue", linewidth=3, label="Loading (Avg)")
plt.plot(x_unload, y_unload_smooth, color="green", linewidth=3, label="Unloading (Avg)")

plt.xlabel("Ground Truth Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("Force Hysteresis Curve (Smoothed Average)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()