import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("hysteresis_results_hi_both_2n.csv")

# Keep only valid range
df = df[(df["force_gt"] >= 0) & (df["force_gt"] <= 2.0)]

F_M = 2.0

# =========================
# COLOR MAP FOR CYCLES
# =========================
cycles = sorted(df["cycle"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(cycles)))

plt.figure(figsize=(7,5))

# =========================
# PLOT DOTS PER CYCLE
# =========================
for i, cycle in enumerate(cycles):
    df_c = df[df["cycle"] == cycle]

    plt.scatter(
        df_c["force_gt"],
        df_c["force_pred"],
        s=25,
        color=colors[i],
        label=f"Trial {cycle}",
        alpha=0.9
    )

plt.xlabel("Ground Truth Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("Force Measurement Repeatability & Hysteresis")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# =========================
# ROBUST REPEATABILITY (paper-style)
#   max spread across trials at same step
# =========================
repeat_diffs = []

for step in np.arange(0, F_M + 0.1, 0.1):
    step_means = []

    for cycle in cycles:
        df_cs = df[(df["cycle"] == cycle) &
                   (df["direction"] == "LOADING") &          # recommended for repeatability
                   (df["force_gt"] >= step - 0.05) &
                   (df["force_gt"] <= step + 0.05)]

        if len(df_cs) > 0:
            step_means.append(df_cs["force_pred"].mean())

    if len(step_means) >= 2:
        repeat_diffs.append(np.max(step_means) - np.min(step_means))

if len(repeat_diffs) > 0:
    delta_FtM = np.max(repeat_diffs)
    repeatability_percent = (delta_FtM / F_M) * 100
else:
    delta_FtM = np.nan
    repeatability_percent = np.nan


# =========================
# ROBUST HYSTERESIS (paper-style)
#   max difference between loading and unloading at same step
# =========================
hyst_diffs = []

for step in np.arange(0, F_M + 0.1, 0.1):
    load_means = []
    unload_means = []

    for cycle in cycles:
        df_load = df[(df["cycle"] == cycle) &
                     (df["direction"] == "LOADING") &
                     (df["force_gt"] >= step - 0.05) &
                     (df["force_gt"] <= step + 0.05)]
        df_unload = df[(df["cycle"] == cycle) &
                       (df["direction"] == "UNLOADING") &
                       (df["force_gt"] >= step - 0.05) &
                       (df["force_gt"] <= step + 0.05)]

        if len(df_load) > 0 and len(df_unload) > 0:
            load_means.append(df_load["force_pred"].mean())
            unload_means.append(df_unload["force_pred"].mean())

    if len(load_means) > 0 and len(unload_means) > 0:
        # paper compares the two processes; averaging over trials makes it robust
        hyst_diffs.append(abs(np.mean(load_means) - np.mean(unload_means)))

if len(hyst_diffs) > 0:
    delta_FpM = np.max(hyst_diffs)
    hysteresis_percent = (delta_FpM / F_M) * 100
else:
    delta_FpM = np.nan
    hysteresis_percent = np.nan

print("\n=== Sensor Characterization ===")
print(f"Repeatability ΔFtM: {delta_FtM:.4f} N")
print(f"Repeatability r: {repeatability_percent:.2f} %")
print(f"Hysteresis ΔFpM: {delta_FpM:.4f} N")
print(f"Hysteresis h: {hysteresis_percent:.2f} %")