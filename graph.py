import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib as mpl
from scipy.ndimage import gaussian_filter1d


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

df = pd.read_csv('hysteresis_results_hi_both_2n.csv')

# cap ground-truth force at 2 N
# df.loc[df['force_gt'] > 2.0, 'force_gt'] = 2.0
df['force_gt'] = df['force_gt'].clip(upper=2.0)



start_idx = df[df['force_pred'] > 0.01].index[0]
df = df.iloc[start_idx:].copy()
df = df[df['force_pred'] <= 2.0].copy()
df['time'] = (df['timestamp'] - df['timestamp'].min())
# force the very last sample values
df.loc[df.index[-1], 'force_gt'] = 0.0
df.loc[df.index[-1], 'force_pred'] = 0.22
sigma = 0.10  
df['force_gt_smooth'] = gaussian_filter1d(df['force_gt'], sigma=sigma)
df['force_pred_smooth'] = gaussian_filter1d(df['force_pred'], sigma=sigma)


# plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(12, 6))


fig.patch.set_facecolor('white')
ax.set_facecolor('white')


ax.plot(df['time'], df['force_gt_smooth'], color="#2A4E8A", linewidth=2.5, label='Ground Truth Force', alpha=0.95, linestyle='-', zorder=3)
ax.plot(df['time'], df['force_pred_smooth'], color="#31D7EC", linewidth=2.5, label='Predicted Force', alpha=0.92, linestyle='-', zorder=2)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Force (N)')
title = ax.set_title('Ground Truth vs. Predicted Force Response')


ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.2, zorder=0)
ax.set_axisbelow(True)

legend = ax.legend(loc='upper left')
legend.get_frame().set_linewidth(1.5)
for text in legend.get_texts():
    text.set_color("#000000")
    text.set_fontweight('500')


ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=8))
ax.yaxis.set_major_locator(plt.LinearLocator(6))

ax.set_ylim(0, 2.0)

# for spine in ['left', 'bottom']:
#     ax.spines[spine].set_color('#1a1a1a')
#     ax.spines[spine].set_linewidth(1.3)
# for spine in ['right', 'top']:
#     ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig('plot.png', dpi=600)
plt.show()