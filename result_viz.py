# ============================================================
# Post-Training Analysis Script (Separate)
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib as mpl

# =========================
# Global Plot Style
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
# =========================
# CONFIG
# =========================
CSV_PATH = "hybrid_cnn_g2_results_hi2_both.csv"
SAVE_DIR = "analysis_plots"

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(CSV_PATH)

g2_vals = df["G² Value"].values
y_true = df["True Force"].values
y_pred = df["Predicted Force"].values
errors = df["Absolute Error"].values

# =========================
# METRICS
# =========================
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print("\n===== PERFORMANCE METRICS =====")
print(f"MAE:  {mae:.4f} N")
print(f"MSE:  {mse:.6f}")
print(f"RMSE: {rmse:.4f} N")
print(f"R²:   {r2:.4f}")

# ============================================================
# 1️⃣ True vs Predicted Scatter
# ============================================================
plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred, alpha=0.6)
plt.plot([y_true.min(), y_true.max()],
         [y_true.min(), y_true.max()], 'r--',color="purple")
plt.xlabel("True Force (N)")
plt.ylabel("Predicted Force (N)")
plt.title("True vs Predicted Force")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "true_vs_predicted.pdf"), dpi=600)
plt.show()

# ============================================================
# 2️⃣ Absolute Error Histogram
# ============================================================
plt.figure(figsize=(6,6))
plt.hist(errors, bins=30)
plt.xlabel("Absolute Error (N)")
plt.ylabel("Frequency")
plt.title("Absolute Error Distribution")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "absolute_error_histogram.pdf"), dpi=600)
plt.show()

# ============================================================
# 3️⃣ Error vs True Force
# ============================================================
plt.figure(figsize=(6,6))
plt.scatter(y_true, errors, alpha=0.6)
plt.xlabel("True Force (N)")
plt.ylabel("Absolute Error (N)")
plt.title("Error vs True Force")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "error_vs_true_force.pdf"), dpi=600)
plt.show()

# ============================================================
# 4️⃣ Predicted vs G² Value
# ============================================================
plt.figure(figsize=(6,6))
plt.scatter(g2_vals, y_pred, alpha=0.6)
plt.xlabel("G² Value")
plt.ylabel("Predicted Force (N)")
plt.title("Predicted Force vs G²")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "pred_vs_g2.pdf"), dpi=600)
plt.show()

# ============================================================
# 5️⃣ True vs G² Value
# ============================================================
plt.figure(figsize=(6,6))
plt.scatter(g2_vals, y_true, alpha=0.6)
plt.xlabel("G² Value")
plt.ylabel("True Force (N)")
plt.title("True Force vs G²")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "true_vs_g2.pdf"), dpi=600)
plt.show()

# ============================================================
# 6️⃣ Residual Plot (Signed Error)
# ============================================================
residuals = y_true - y_pred

plt.figure(figsize=(6,6))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(0, linestyle='--')
plt.xlabel("Predicted Force (N)")
plt.ylabel("Residual (True - Pred)")
plt.title("Residual Plot")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "residual_plot.pdf"), dpi=600)
plt.show()

# ============================================================
# 7️⃣ Cumulative Error Curve
# ============================================================
sorted_errors = np.sort(errors)
cdf = np.arange(len(sorted_errors)) / len(sorted_errors)

plt.figure(figsize=(6,6))
plt.plot(sorted_errors, cdf)
plt.xlabel("Absolute Error (N)")
plt.ylabel("Cumulative Probability")
plt.title("Cumulative Error Distribution")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "cumulative_error.pdf"), dpi=600)
plt.show()

print("\n✅ All individual plots saved in:", SAVE_DIR)