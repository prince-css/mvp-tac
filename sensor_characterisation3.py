import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

# =========================
# Load Data
# =========================
df = pd.read_csv("hysteresis_results2.csv")

df = df[(df["force_gt"] >= 0) & (df["force_gt"] <= 3.0)]
df = df[df["cycle"] <= 5]

df["force_step"] = df["force_gt"].round(1)

# =========================
# One value per trial per force step
# =========================
trial_avg = (
    df.groupby(["cycle", "direction", "force_step"])["force_pred"]
    .mean()
    .reset_index()
)

# =========================
# Overall average curves
# =========================
overall_avg = (
    trial_avg.groupby(["direction", "force_step"])["force_pred"]
    .mean()
    .reset_index()
)

loading = overall_avg[overall_avg["direction"]=="LOADING"].sort_values("force_step")
unloading = overall_avg[overall_avg["direction"]=="UNLOADING"].sort_values("force_step")

x_load = loading["force_step"].values
y_load = loading["force_pred"].values

x_unload = unloading["force_step"].values
y_unload = unloading["force_pred"].values

# =========================
# Smooth curves
# =========================
def smooth_curve(y):
    if len(y) >= 9:
        return savgol_filter(y, window_length=11, polyorder=2)
    return y

y_load_s = smooth_curve(y_load)
y_unload_s = smooth_curve(y_unload)

# =========================
# Plot
# =========================
from matplotlib.lines import Line2D

plt.figure(figsize=(7,5))
colors = plt.cm.tab10.colors

# -------------------------
# Plot trial dots
# -------------------------
for i, cycle in enumerate(sorted(trial_avg["cycle"].unique())):

    trial_data = trial_avg[trial_avg["cycle"] == cycle]

    load_data = trial_data[trial_data["direction"]=="LOADING"]
    unload_data = trial_data[trial_data["direction"]=="UNLOADING"]

    # Loading (solid)
    plt.scatter(load_data["force_step"],
                load_data["force_pred"],
                color=colors[i],
                s=45,
                alpha=0.9,
                edgecolors="white",
                linewidth=0.6,
                zorder=2)

    # Unloading (transparent)
    plt.scatter(unload_data["force_step"],
                unload_data["force_pred"],
                color=colors[i],
                s=45,
                alpha=0.35,
                edgecolors="white",
                linewidth=0.6,
                zorder=2)

# -------------------------
# Smoothed curves (foreground)
# -------------------------
plt.plot(x_load, y_load_s,
         color="black",
         linewidth=3,
         zorder=3)

plt.plot(x_unload, y_unload_s,
         color="gray",
         linewidth=3,
         zorder=3)

# -------------------------
# Custom Legend
# -------------------------
legend_elements = []

# Trial color legend
for i, cycle in enumerate(sorted(trial_avg["cycle"].unique())):
    legend_elements.append(
        Line2D([0], [0],
               marker='o',
               color='w',
               label=f'Trial {cycle}',
               markerfacecolor=colors[i],
               markersize=8)
    )

# Loading / Unloading style legend
legend_elements.append(
    Line2D([0], [0], marker='o', color='black',
           label='Loading',
           markerfacecolor='black',
           markersize=8,
           alpha=0.9)
)

legend_elements.append(
    Line2D([0], [0], marker='o', color='black',
           label='Unloading',
           markerfacecolor='black',
           markersize=8,
           alpha=0.35)
)

# # Smoothed curves legend
# legend_elements.append(
#     Line2D([0], [0], color='black', lw=3, label='Loading Avg')
# )

# legend_elements.append(
#     Line2D([0], [0], color='gray', lw=3, label='Unloading Avg')
# )

plt.legend(handles=legend_elements, frameon=False, loc="best")

plt.xlabel("Ground Truth Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("Force Repeatability & Hysteresis (First 5 Trials)")
plt.tight_layout()
plt.show()