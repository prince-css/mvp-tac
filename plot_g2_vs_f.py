import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import re
from pathlib import Path
CUSTOM_COLORS = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
]

mpl.rcParams.update({
    "axes.prop_cycle": mpl.cycler(color=CUSTOM_COLORS),
    "figure.figsize": (7, 5),
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "lines.linewidth": 2,
})

# =========================
# Settings
# =========================
CSV_PATH = "results_from_cropped5/g2_force.csv"  # <-- change if needed
FORCE_MIN = 0.2

# Marker mapping for versions
VERSION_MARKERS = {
    1: "o",  # circle
    2: "^",  # triangle
    3: "s",  # square
}
DEFAULT_MARKER = "o"  # for v4+


# =========================
# Helpers
# =========================
def extract_version(filename: str) -> int:
    # expects "..._v3" at the end of stem; otherwise v0
    stem = Path(filename).stem
    m = re.search(r"_v(\d+)$", stem)
    return int(m.group(1)) if m else 0


def extract_series(filename: str) -> str:
    """
    Remove trailing _vK and trailing force token.
    Examples:
      cylinder1_1p0n_v3.png -> cylinder1
      cylinder_0p5n.png     -> cylinder
    """
    stem = Path(filename).stem
    stem = re.sub(r"_v\d+$", "", stem)  # drop version suffix
    stem = re.sub(r"[_\-]?\d+(?:[p\.]\d+)?[nN].*$", "", stem)  # drop force token
    return stem


# =========================
# Load + clean
# =========================
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["force_n", "g_square_mean"])
df = df[df["force_n"] >= FORCE_MIN].copy()
df = df[df["force_n"] <= 2].copy()

df["version"] = df["filename"].apply(extract_version)
df["series"] = df["filename"].apply(extract_series)

# =========================
# Keep only latest version per (series, force)
# =========================
df = (
    df.sort_values("version")
      .groupby(["series", "force_n"], as_index=False)
      .tail(1)
      .copy()
)

# =========================
# Plot 1: series colored, version marker-coded
# =========================
plt.figure(figsize=(8, 5))

for series, g_series in df.groupby("series"):
    # plot each version separately so marker style works cleanly
    for v, g_v in g_series.groupby("version"):
        marker = VERSION_MARKERS.get(int(v), DEFAULT_MARKER)
        g_v = g_v.sort_values("force_n")
        plt.scatter(
            g_v["force_n"],
            g_v["g_square_mean"],
            s=70,
            marker=marker,
            label=f"{series} (v{int(v)})"
        )
        # optional connecting line per series (ignores marker)
        # comment out if you don't want lines
    g_line = g_series.sort_values("force_n")
    plt.plot(g_line["force_n"], g_line["g_square_mean"], alpha=0.35)

plt.xlabel("Applied Force (N)", fontsize=16)
plt.ylabel(r"Mean $|\nabla I|^2$ (G$^2$)", fontsize=16)
plt.title(f"G² vs Force by Probe Location", fontsize=18)
plt.grid(True, linestyle="--", alpha=0.2)
plt.legend(fontsize=6, ncols=2, title="Series (version)")
plt.tight_layout()
plt.show()

# =========================
# Collapse locations: average + std
# =========================
avg_stats = (
    df.groupby("force_n", as_index=False)
      .agg(
          g2_mean=("g_square_mean", "mean"),
          g2_std=("g_square_mean", "std")
      )
      .sort_values("force_n")
)

x = avg_stats["force_n"].to_numpy(dtype=float)
y_mean = avg_stats["g2_mean"].to_numpy(dtype=float)
y_std = avg_stats["g2_std"].to_numpy(dtype=float)

# Replace NaN std (if only 1 sample exists at a force)
y_std = np.nan_to_num(y_std, nan=0.0)

# =========================
# Linear fit on mean curve
# =========================
m, b = np.polyfit(x, y_mean, 1)
y_fit = m * x + b

# R^2
ss_res = np.sum((y_mean - y_fit) ** 2)
ss_tot = np.sum((y_mean - np.mean(y_mean)) ** 2) if len(y_mean) > 1 else np.nan
r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else np.nan

# =========================
# Plot 2: mean + shaded std + fit
# =========================
plt.figure(figsize=(6,6))

# Mean curve
plt.plot(x, y_mean, linewidth=2, label="Mean across locations")

# Shaded std region
plt.fill_between(
    x,
    y_mean - y_std,
    y_mean + y_std,
    alpha=0.25,
    label="Standard Deviation"
)

# Linear fit
plt.plot(
    x,
    y_fit,
    linewidth=2,
    linestyle="--",
    color="purple",
    label=f"Linear fit: y={m:.3e}x + {b:.3e}  (R²={r2:.4f})"
)

plt.scatter(x, y_mean, s=50,color="#34AFF7",alpha=0.7)

plt.xlabel("Applied Force (N)")
plt.ylabel(r"Mean $|\nabla I|^2$ (G$^2$)")
plt.title("Average G² and Applied Force")
plt.grid(True, linestyle="--", alpha=0.2)
plt.legend()
plt.tight_layout()
plt.show()

print("\nAveraged response (mean ± std):")
print(avg_stats.to_string(index=False))