import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib as mpl

# =========================================================
# STYLE / COLORS (kept exactly in your spirit)
# =========================================================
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
    "figure.figsize": (8, 8),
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

# =========================================================
# USER SETTINGS
# =========================================================
CSV_PATH = r"C:\Users\rakib\Downloads\cad_models\cad_models\material\g_square\vision_reconstruction\20260304_180001\records.csv"
USE_COL_PREFIX = "ext_ee"  # "ext_ee" or "tcp"

# Z exaggeration (visual only)
Z_EXAG = 3.0  # <-- try 2, 3, 5 etc.

SAVE_FIG = True
OUT_PNG = "eef_trajectory_cw_ccw_zexag.png"
OUT_PDF = "eef_trajectory_cw_ccw_zexag.pdf"
DPI = 600

# =========================================================
# HELPERS
# =========================================================
def fit_circle_least_squares(x, y):
    """
    Least-squares circle fit:
    (x - cx)^2 + (y - cy)^2 = r^2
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
    sign_array length N-1 describes sign for segment i -> i+1.
    Returns (start_idx, end_idx, sign) in terms of segment indices,
    where segment covers points [start_idx .. end_idx+1].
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
            segments.append((start, i - 1, cur))
            start = i
            cur = sign_array[i]
    segments.append((start, nseg - 1, cur))
    return segments

# =========================================================
# LOAD DATA
# =========================================================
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

# Z exaggeration about mean (visual only)
z_plot = (z - z.mean()) * Z_EXAG + z.mean()

# =========================================================
# CW vs CCW DETECTION (around fitted XY center)
# =========================================================
cx, cy, r = fit_circle_least_squares(x, y)

theta = np.arctan2(y - cy, x - cx)
theta_u = np.unwrap(theta)
dtheta = np.diff(theta_u)

# Threshold tiny jitters to "no rotation"
eps = np.percentile(np.abs(dtheta), 25) * 0.2 + 1e-12
sgn = np.sign(dtheta)
sgn[np.abs(dtheta) < eps] = 0  # 0 => no rotation segment

segments = segment_by_sign(sgn)

# Keep YOUR color choices
COL_CCW  = "#4C72B0"
COL_CW   = "#31D7EC"
COL_ZERO = "#ff7f0e"

# =========================================================
# PLOT (NO ARROWS)
# =========================================================
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

# Draw segmented trajectory
for (seg_s, seg_e, signv) in segments:
    # segment indices i correspond to points i -> i+1
    p0 = seg_s
    p1 = seg_e + 2  # include last point of the last segment
    xs, ys, zs = x[p0:p1], y[p0:p1], z_plot[p0:p1]

    if signv > 0:
        col = COL_CCW
    elif signv < 0:
        col = COL_CW
    else:
        col = COL_ZERO

    ax.plot(xs, ys, zs, color=col, alpha=0.95)

# Start/end markers
ax.scatter([x[0]], [y[0]], [z_plot[0]], s=45, color="black", marker="o")
ax.scatter([x[-1]], [y[-1]], [z_plot[-1]], s=55, color="black", marker="^")

# Labels / title
ax.set_xlabel(f"{USE_COL_PREFIX}_x (m)")
ax.set_ylabel(f"{USE_COL_PREFIX}_y (m)")
ax.set_zlabel(f"{USE_COL_PREFIX}_z (m) ")
ax.set_title("EEF Trajectory with CW/CCW Segments")

# Minimal grid look (your rcParams already disable axes.grid)
ax.grid(False)

# Equal-ish aspect (using exaggerated z range)
ranges = np.array([x.max()-x.min(), y.max()-y.min(), z_plot.max()-z_plot.min()])
max_range = ranges.max() + 1e-12
mx, my, mz = (x.min()+x.max())/2, (y.min()+y.max())/2, (z_plot.min()+z_plot.max())/2
ax.set_xlim(mx - max_range/2, mx + max_range/2)
ax.set_ylim(my - max_range/2, my + max_range/2)
ax.set_zlim(mz - max_range/2, mz + max_range/2)

# Legend
handles = [
    Line2D([0], [0], color=COL_CCW, lw=4, label="CCW"),
    Line2D([0], [0], color=COL_CW,  lw=4, label="CW"),
    Line2D([0], [0], color=COL_ZERO, lw=4, label="No rotation"),
    Line2D([0], [0], marker="o", color="black", lw=0, markersize=7, label="Start"),
    Line2D([0], [0], marker="^", color="black", lw=0, markersize=8, label="End"),
]
ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.9)

# Optional annotation of fitted circle center (placed at mid-z)
ax.text(cx, cy, mz, f"XY center\n({cx:.3f}, {cy:.3f})", fontsize=10)

plt.tight_layout()

if SAVE_FIG:
    plt.savefig(OUT_PNG, dpi=DPI, bbox_inches="tight")
    plt.savefig(OUT_PDF, bbox_inches="tight")
    print(f"Saved: {OUT_PNG} and {OUT_PDF}")

plt.show()