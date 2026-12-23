"""Chart the upstream bug reports ArrayDiff led to, by library (as of Dec 2026).

    python docs/plot_reports.py   # needs matplotlib; writes docs/reports.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

libs = ["PyTorch", "MLX", "JAX"]
counts = [4, 2, 1]
fig, ax = plt.subplots(figsize=(6.5, 2.6), dpi=150)
ax.barh(libs, counts, color="#2f6fdb", height=0.6)
for i, total in enumerate(counts):
    ax.text(total + 0.08, i, str(total), va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("bug reports filed")
ax.set_xlim(0, 5)
ax.set_title("7 silent numerical bugs reported upstream")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("reports.png"))
