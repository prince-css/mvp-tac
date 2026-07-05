import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib as mpl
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
    "axes.grid": False,
    "grid.alpha": 0.0001,
    
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "legend.fontsize": 15,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 2,
    "lines.markersize": 7,
})
# -----------------------------
# User settings
# -----------------------------
CSV_PATH = r"C:\Users\rakib\Downloads\cad_models\cad_models\material\g_square\vision_reconstruction\20260304_180001\records.csv"          # <-- change
USE_COL_PREFIX = "ext_ee"           # "ext_ee" or "tcp"
SAVE_FIG = True
OUT_PNG = "eef_trajectory_cw_ccw.png"
OUT_PDF = "eef_trajectory_cw_ccw.pdf"
DPI = 600

# How many arrows to draw (lower => fewer, cleaner)
N_ARROWS = 18

# -----------------------------
# Helpers
# -----------------------------
def fit_circle_least_squares(x, y):
    """
    Robust circle fit in least squares sense:
    (x - cx)^2 + (y - cy)^2 = r^2
    Returns cx, cy, r
    """
    x = np.asarray(x)
    y = np.asarray(y)
    A = np.column_stack([2*x, 2*y, np.ones_like(x)])
    b = x**2 + y**2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r = np.sqrt(max(c + cx**2 + cy**2, 0.0))
    return cx, cy, r

def segment_by_sign(sign_array):
    """
    Given sign_array length N-1 describing segment sign between i -> i+1,
    return list of (start_idx, end_idx, sign) in terms of point indices.
    """
    sign_array = np.asarray(sign_array)
    nseg = len(sign_array)
    segments = []
    if nseg == 0:
        return segments

    start = 0
    cur = sign_array[0]
    for i in range(1, nseg):
        if sign_array[i] != cur:
            segments.append((start, i, cur))  # segment covers points [start .. i]
            start = i
            cur = sign_array[i]
    segments.append((start, nseg, cur))       # covers points [start .. nseg]
    return segments

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(CSV_PATH)

xcol = f"{USE_COL_PREFIX}_x"
ycol = f"{USE_COL_PREFIX}_y"
zcol = f"{USE_COL_PREFIX}_z"

for c in [xcol, ycol, zcol]:
    if c not in df.columns:
        raise ValueError(f"Column '{c}' not found. Check USE_COL_PREFIX and CSV headers.")

x = df[xcol].to_numpy(dtype=float)
y = df[ycol].to_numpy(dtype=float)
z = df[zcol].to_numpy(dtype=float)

# -----------------------------
# Determine CW vs CCW around fitted XY center
# -----------------------------
cx, cy, r = fit_circle_least_squares(x, y)

theta = np.arctan2(y - cy, x - cx)
theta_u = np.unwrap(theta)                 # continuous angle
dtheta = np.diff(theta_u)                  # segment-wise rotation

# Threshold tiny jitters to "no-change"
eps = np.percentile(np.abs(dtheta), 25) * 0.2 + 1e-12
sgn = np.sign(dtheta)
sgn[np.abs(dtheta) < eps] = 0

# If you want to force a binary CW/CCW (no zeros), uncomment:
# sgn[sgn == 0] = 1

# By convention with atan2, increasing theta corresponds to CCW in XY plane.
# So: dtheta > 0 => CCW, dtheta < 0 => CW
segments = segment_by_sign(sgn)

# Colors (explicitly different as you asked)
COL_CCW = "#4C72B0"  # blue
COL_CW  = "#31D7EC"  # red
COL_ZERO = "#ff7f0e" # gray

# -----------------------------
# Plot
# -----------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
})

fig = plt.figure(figsize=(6.2, 4.8))
ax = fig.add_subplot(111, projection="3d")

# Draw segmented trajectory
for (s, e, signv) in segments:
    # segment points are [s .. e+1] because sign index i corresponds to i->i+1
    p0 = s
    p1 = e + 1
    xs, ys, zs = x[p0:p1], y[p0:p1], z[p0:p1]

    if signv > 0:
        col = COL_CCW
        lab = "CCW"
    elif signv < 0:
        col = COL_CW
        lab = "CW"
    else:
        col = COL_ZERO
        lab = "No rotation"

    ax.plot(xs, ys, zs, linewidth=2.0, color=col, alpha=0.95)

# Start/end markers
ax.scatter([x[0]], [y[0]], [z[0]], s=35, color="black", marker="o", label="Start")
ax.scatter([x[-1]], [y[-1]], [z[-1]], s=45, color="black", marker="^", label="End")

# Add sparse direction arrows (quiver) along the path
N = len(x)
if N > 2:
    idx = np.linspace(0, N - 2, min(N_ARROWS, N - 1), dtype=int)
    u = x[idx + 1] - x[idx]
    v = y[idx + 1] - y[idx]
    w = z[idx + 1] - z[idx]

    # Normalize for consistent arrow lengths
    mag = np.sqrt(u*u + v*v + w*w) + 1e-12
    u, v, w = u/mag, v/mag, w/mag

    ax.quiver(
        x[idx], y[idx], z[idx],
        u, v, w,
        length=0.02 * (np.max([np.ptp(x), np.ptp(y), np.ptp(z)]) + 1e-12),
        normalize=False,
        color="k",
        linewidth=0.7,
        arrow_length_ratio=0.25,
        alpha=0.7
    )

# Labels
ax.set_xlabel(f"{USE_COL_PREFIX}_x (m)")
ax.set_ylabel(f"{USE_COL_PREFIX}_y (m)")
ax.set_zlabel(f"{USE_COL_PREFIX}_z (m)")
ax.set_title("EEF Trajectory with CW/CCW Segments")

# Clean look: subtle panes + grid
# ax.grid(False)

# Equal-ish aspect for nicer geometry
# (Matplotlib 3D doesn't have perfect equal aspect; this is the common workaround)
ranges = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()])
max_range = ranges.max() + 1e-12
mx, my, mz = (x.min()+x.max())/2, (y.min()+y.max())/2, (z.min()+z.max())/2
ax.set_xlim(mx - max_range/2, mx + max_range/2)
ax.set_ylim(my - max_range/2, my + max_range/2)
ax.set_zlim(mz - max_range/2, mz + max_range/2)

# Legend (custom handles for CW/CCW)
handles = [
    Line2D([0], [0], color=COL_CCW, lw=2.5, label="CCW"),
    Line2D([0], [0], color=COL_CW,  lw=2.5, label="CW"),
    Line2D([0], [0], color=COL_ZERO, lw=2.5, label="No rotation"),
    Line2D([0], [0], marker="o", color="black", lw=0, markersize=6, label="Start"),
    Line2D([0], [0], marker="^", color="black", lw=0, markersize=7, label="End"),
]
ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.9)

# Optional annotation of fitted circle center in XY (for interpretation)
ax.text(cx, cy, mz, f"XY center\n({cx:.3f}, {cy:.3f})", fontsize=8)

plt.tight_layout()

if SAVE_FIG:
    plt.savefig(OUT_PNG, dpi=DPI, bbox_inches="tight")
    plt.savefig(OUT_PDF, bbox_inches="tight")
    print(f"Saved: {OUT_PNG} and {OUT_PDF}")

plt.show()