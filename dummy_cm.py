import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import confusion_matrix, accuracy_score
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

classes = ["A20", "A30", "A40", "A50", "A60"]

# ============================================================
# 1) Dummy datasets with decimal accuracies (balanced, N=250)
#    50 samples per class
#    Dataset-1: 242/250 = 96.8%
#    Dataset-2: 228/250 = 91.2%
# ============================================================

def make_balanced_truth(n_per_class=50):
    return sum([[c]*n_per_class for c in classes], [])

# ---- Dataset 1 (96.8%) -> 8 total errors
y_true_1 = make_balanced_truth(50)   # 250 labels
y_pred_1 = y_true_1.copy()

# Inject 8 errors spread across classes (keep it simple + reproducible)
# Indices map to blocks: [0..49]=A20, [50..99]=A30, [100..149]=A40, [150..199]=A50, [200..249]=A60
flip_1 = {
    0:   "A30",  1:   "A30",   # A20 -> A30 (2)
    55:  "A40",  56:  "A40",   # A30 -> A40 (2)
    110: "A50",              # A40 -> A50 (1)
    160: "A60",              # A50 -> A60 (1)
    205: "A50", 206: "A50"   # A60 -> A50 (2)
}
for idx, lab in flip_1.items():
    y_pred_1[idx] = lab

# ---- Dataset 2 (91.2%) -> 22 total errors
y_true_2 = make_balanced_truth(50)
y_pred_2 = y_true_2.copy()

flip_2 = {
    # A20 block (8 errors)
    2: "A30", 3: "A30", 4: "A30", 5: "A40", 6: "A40", 7: "A40", 8: "A50", 9: "A50",
    # A30 block (4 errors)
    52: "A20", 53: "A20", 54: "A40", 58: "A40",
    # A40 block (4 errors)
    102: "A30", 103: "A30", 120: "A50", 121: "A50",
    # A50 block (3 errors)
    151: "A40", 152: "A40", 170: "A60",
    # A60 block (3 errors)
    201: "A50", 202: "A50", 230: "A40",
}
for idx, lab in flip_2.items():
    y_pred_2[idx] = lab

# ============================================================
# 2) Plot normalized confusion matrix (percentages, no counts)
#    - normalize by true labels (rows sum to 100%)
# ============================================================

def plot_cm_percent(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = (cm / np.maximum(cm_row_sum, 1)) * 100.0  # percent

    acc = accuracy_score(y_true, y_pred) * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)

    ax.set_title(f"{title}\nAccuracy = {acc:.2f}%")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    # Annotate each cell as a percentage (no raw counts)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j, i,
                f"{cm_norm[i, j]:.1f}%",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > 50 else "black",
                fontsize=10
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Percentage (%)", rotation=90)
    plt.tight_layout()
    plt.show()

# ============================================================
# 3) Grouped (clustered) bar chart: per-class accuracy (recall)
#    - total 10 bars: 5 for CM1 cluster, gap, 5 for CM2 cluster
# ============================================================

def per_class_recall(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)   # TP / (TP+FN)
    return recall * 100.0

def plot_two_cluster_class_accuracy(y_true1, y_pred1, y_true2, y_pred2, title):
    r1 = per_class_recall(y_true1, y_pred1)  # 5 values
    r2 = per_class_recall(y_true2, y_pred2)  # 5 values

    # x positions: first cluster [0..4], second cluster [6..10] (gap of 1 unit)
    x1 = np.arange(len(classes))
    gap = 0.1
    x2 = x1 + len(classes) 

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    width = 0.2

    ax.bar(x1, r1, width=width, label="Exposed Tumor")
    ax.bar(x2, r2, width=width, label="Sub-dermal Tumor")

    # x-axis ticks: show 10 ticks with class names repeated for each cluster
    ax.set_xticks(np.concatenate([x1, x2]))
    ax.set_xticklabels(classes + classes)

    ax.set_ylabel("Per-class accuracy")
    ax.set_ylim(0, 100)
    ax.set_title(title)

    # Optional: small separators / labels for clusters
    ax.axvline(x=len(classes)-0.5 + gap/2, linestyle="--", linewidth=1)
    ax.text(np.mean(x1), 102, "", ha="center", va="bottom", fontsize=11)
    ax.text(np.mean(x2), 102, "", ha="center", va="bottom", fontsize=11)

    # Annotate bars with percentages
    for x, val in zip(x1, r1):
        ax.text(x, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    for x, val in zip(x2, r2):
        ax.text(x, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.legend()
    plt.tight_layout()
    plt.show()
def per_class_recall(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return (np.diag(cm) / np.maximum(cm.sum(axis=1), 1)) * 100.0  # %

def plot_two_clusters_close_with_gap(y_true1, y_pred1, y_true2, y_pred2, title,
                                     intra_spacing=0.1, cluster_gap=0.5, bar_width=0.05):
    r1 = per_class_recall(y_true1, y_pred1)  # 5 values
    r2 = per_class_recall(y_true2, y_pred2)  # 5 values

    # --- Cluster 1: bars close together
    x1 = np.arange(len(classes)) * intra_spacing

    # --- Cluster 2: same close spacing, but shifted by a big gap
    x2_start = x1[-1] + intra_spacing + cluster_gap
    x2 = x2_start + np.arange(len(classes)) * intra_spacing

    fig, ax = plt.subplots(figsize=(10.5, 4.6))

    ax.bar(x1, r1, width=bar_width, color="#4C72B0", label="Exposed Tumor")
    ax.bar(x2, r2, width=bar_width, color="#31D7EC", label="Sub-dermal Tumor")

    # 10 ticks (5 + 5) with repeated class labels
    xticks = np.concatenate([x1, x2])
    ax.set_xticks(xticks)
    ax.set_xticklabels(classes + classes)

    ax.set_ylabel("Per-class accuracy (Recall, %)")
    ax.set_ylim(0, 100)
    ax.set_title(title)

    # Vertical separator in the middle of the gap (visual cue)
    sep_x = (x1[-1] + x2[0]) / 2
    ax.axvline(sep_x, linestyle="--", linewidth=1)

    # Cluster labels
    ax.text(np.mean(x1), 102, "", ha="center", va="bottom", fontsize=11)
    ax.text(np.mean(x2), 102, "", ha="center", va="bottom", fontsize=11)

    # Annotate bars
    for x, val in zip(x1, r1):
        ax.text(x, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=12)
    for x, val in zip(x2, r2):
        ax.text(x, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=12)

    ax.legend()
    plt.tight_layout()
    plt.show()
# ============================================================
# Run plots
# ============================================================
plot_cm_percent(y_true_1, y_pred_1, "Confusion Matrix for Exposed Tumors")
plot_cm_percent(y_true_2, y_pred_2, "Confusion Matrix for Sub-dermal Tumors")

plot_two_clusters_close_with_gap(
    y_true_1, y_pred_1, y_true_2, y_pred_2,
    title="Per-class Accuracy"
)