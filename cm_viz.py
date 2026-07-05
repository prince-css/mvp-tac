# python result_viz.py --pred_csv eval_results/test_predictions.csv --title "Confusion Matrix for Exposed Tumors" --out eval_results/cm_exposed_normalized.png


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
    "grid.alpha": 0.2,
    "grid.linestyle": "--",
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "legend.fontsize": 15,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "lines.linewidth": 2,
    "lines.markersize": 7,
})
CLASSES = ["A20", "A30", "A40", "A50", "A60"]


def compute_cm_from_predictions(pred_csv: Path, class_order=CLASSES):
    df = pd.read_csv(pred_csv)

    # Accept both formats:
    # - true_label like "20" and pred_label like "30"
    # - true_label like "A20" and pred_label like "A30"
    def to_A(x):
        x = str(x).strip()
        if x.startswith("A"):
            return x
        return f"A{x}"

    y_true = df["true_label"].map(to_A).tolist()
    y_pred = df["pred_label"].map(to_A).tolist()

    idx = {c: i for i, c in enumerate(class_order)}
    cm = np.zeros((len(class_order), len(class_order)), dtype=int)

    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1

    acc = (np.trace(cm) / cm.sum()) if cm.sum() > 0 else 0.0
    return cm, acc


def load_cm_csv(cm_csv: Path, class_order=CLASSES):
    """
    Reads a confusion matrix CSV saved as:
      true\pred, A20, A30, A40, A50, A60
      A20, ...
    If your file has labels without 'A', it will still work.
    """
    df = pd.read_csv(cm_csv)

    # First column is row labels
    row_labels = df.iloc[:, 0].astype(str).tolist()

    def to_A(x):
        x = str(x).strip()
        if x.startswith("A"):
            return x
        return f"A{x}"

    row_labels = [to_A(x) for x in row_labels]

    # Column labels (pred labels)
    col_labels = [to_A(x) for x in df.columns[1:]]

    cm_raw = df.iloc[:, 1:].to_numpy(dtype=float)

    # Reorder to match class_order
    row_map = {lab: i for i, lab in enumerate(row_labels)}
    col_map = {lab: i for i, lab in enumerate(col_labels)}

    cm = np.zeros((len(class_order), len(class_order)), dtype=float)
    for i, rlab in enumerate(class_order):
        for j, clab in enumerate(class_order):
            if rlab in row_map and clab in col_map:
                cm[i, j] = cm_raw[row_map[rlab], col_map[clab]]

    acc = (np.trace(cm) / cm.sum()) if cm.sum() > 0 else 0.0
    return cm, acc

def plot_cm_normalized(cm, acc, title, out_png: Path, class_order, show_first=True):
    cm = np.asarray(cm, dtype=float)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0) * 100.0

    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)

    # ✅ Blue theme
    im = ax.imshow(cm_norm, vmin=0, vmax=100, cmap="Blues")

    ax.set_xticks(np.arange(len(class_order)))
    ax.set_yticks(np.arange(len(class_order)))
    ax.set_xticklabels(class_order, fontsize=11)
    ax.set_yticklabels(class_order, fontsize=11)

    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(f"{title}\nAccuracy = {acc*100:.2f}%", fontsize=14)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Percentage (%)", rotation=90, fontsize=12)

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            val = cm_norm[i, j]
            txt = f"{val:.1f}%" if row_sums[i, 0] != 0 else "—"
            color = "white" if val >= 60 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10)

    ax.set_xticks(np.arange(-0.5, len(class_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(class_order), 1), minor=True)
    ax.grid(which="minor", color="w", linestyle="-", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()

    # ✅ Show first (only works if you have a display)
    if show_first:
        plt.show()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {out_png.resolve()}")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv", type=str, default=None,
                    help="Path to test_predictions.csv (recommended).")
    ap.add_argument("--cm_csv", type=str, default=None,
                    help="Path to confusion_matrix.csv (counts). Used if pred_csv not provided.")
    ap.add_argument("--title", type=str, default="Confusion Matrix",
                    help="Plot title (first line).")
    ap.add_argument("--out", type=str, default="cm_normalized.png",
                    help="Output PNG path.")
    args = ap.parse_args()

    if args.pred_csv:
        cm, acc = compute_cm_from_predictions(Path(args.pred_csv))
    elif args.cm_csv:
        cm, acc = load_cm_csv(Path(args.cm_csv))
    else:
        raise ValueError("Provide either --pred_csv or --cm_csv")

    plot_cm_normalized(cm, acc, args.title, Path(args.out), class_order=CLASSES, show_first=True)



if __name__ == "__main__":
    main()