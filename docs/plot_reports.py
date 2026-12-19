"""Chart the upstream bug reports ArrayDiff led to, by library and status (as of Dec 2026).

    python docs/plot_reports.py   # needs matplotlib; writes docs/reports.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

libs = ["PyTorch", "MLX", "JAX"]
status = {  # issue counts per library
    "fixed": [0, 1, 0],
    "triaged, open": [3, 0, 0],
    "open": [0, 0, 1],
    "closed without a fix": [1, 1, 0],
}
colors = {"fixed": "#2e9e5b", "triaged, open": "#2f6fdb", "open": "#9db8e8", "closed without a fix": "#c4c8cf"}
fig, ax = plt.subplots(figsize=(6.5, 3.0), dpi=150)
left = [0, 0, 0]
for name, counts in status.items():
    ax.barh(libs, counts, left=left, color=colors[name], label=name)
    left = [a + b for a, b in zip(left, counts)]
for i, total in enumerate(left):
    ax.text(total + 0.08, i, str(total), va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("bug reports filed")
ax.set_xlim(0, 5)
ax.set_title("7 silent numerical bugs reported upstream")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(Path(__file__).with_name("reports.png"))
