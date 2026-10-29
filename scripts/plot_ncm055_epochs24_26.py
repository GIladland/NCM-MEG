#!/usr/bin/env python3
"""Render the completed NCM-073 epoch-24/26 comparison."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


root = Path(__file__).resolve().parents[1]
out = root / "artifacts/NCM-073"
result = json.loads((out / "result.json").read_text())
assert result["experiment_id"] == "NCM-073"
assert result["status"] == "COMPLETED"

blue = "#1769aa"
orange = "#bd6b20"
gray = "#656565"
green = "#2a7f62"
conditions = ["matched", "circular", "shuffled", "absent", "mean_prediction", "frequency_prior"]
labels = ["Matched", "Circular", "Shuffled", "Absent", "Mean", "Frequency"]
x = list(range(len(conditions)))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))

for ax, panel, title in [
    (axes[0, 0], "full400", "Strict content F1 · full 400"),
    (axes[0, 1], "held94", "Strict content F1 · held 94"),
]:
    e24 = result["panels"][panel]["epochs"]["24"]["strict_f1"]
    e26 = result["panels"][panel]["epochs"]["26"]["strict_f1"]
    ax.bar([v - .19 for v in x], [e24[c] for c in conditions], width=.38, color=orange, label="Epoch 24")
    ax.bar([v + .19 for v in x], [e26[c] for c in conditions], width=.38, color=blue, label="Epoch 26")
    ax.set_xticks(x, labels, rotation=28, ha="right")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_title(title)
    ax.grid(axis="y", alpha=.18)
    ax.legend(frameon=False)

ax = axes[0, 2]
for panel, label, marker in [("full400", "Full 400", "o"), ("held94", "Held 94", "s")]:
    vals = [result["panels"][panel]["epochs"][str(e)]["bertscore"]["matched"]["raw"]["f1"] for e in [24, 26]]
    ax.plot([24, 26], vals, marker=marker, lw=2, label=label)
    for epoch, val in zip([24, 26], vals):
        ax.annotate(f"{val:.4f}", (epoch, val), xytext=(0, 7), textcoords="offset points", ha="center")
ax.set(xlabel="Epoch", ylabel="Raw BERTScore F1", title="Matched semantic similarity")
ax.set_xticks([24, 26])
ax.grid(axis="y", alpha=.18)
ax.legend(frameon=False)

ax = axes[1, 0]
for panel, label, color in [("full400", "Full 400", blue), ("held94", "Held 94", green)]:
    rates = [result["panels"][panel]["epochs"][str(e)]["matched_positive_content_rate"] for e in [24, 26]]
    counts = [result["panels"][panel]["epochs"][str(e)]["matched_positive_content_rows"] for e in [24, 26]]
    ax.plot([24, 26], rates, marker="o", lw=2, color=color, label=label)
    for epoch, rate, count in zip([24, 26], rates, counts):
        ax.annotate(f"{count} ({rate:.1%})", (epoch, rate), xytext=(0, 7), textcoords="offset points", ha="center")
ax.set(xlabel="Epoch", ylabel="Rows with strict hit", title="Nonzero content hits")
ax.set_xticks([24, 26])
ax.set_xlim(23.72, 26.28)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
ax.grid(axis="y", alpha=.18)
ax.legend(frameon=False)

ax = axes[1, 1]
metrics = ["adjacent_repeat_row_fraction", "unique_output_fraction", "top10_fraction"]
metric_labels = ["Adjacent repeats", "Unique outputs", "Top-10 modes"]
e24 = result["panels"]["full400"]["epochs"]["24"]["collapse_diagnostics"]["matched"]
e26 = result["panels"]["full400"]["epochs"]["26"]["collapse_diagnostics"]["matched"]
xx = list(range(len(metrics)))
ax.bar([v - .19 for v in xx], [e24[m] for m in metrics], width=.38, color=orange, label="Epoch 24")
ax.bar([v + .19 for v in xx], [e26[m] for m in metrics], width=.38, color=blue, label="Epoch 26")
ax.set_xticks(xx, metric_labels, rotation=20, ha="right")
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_title("Matched output behavior · full 400")
ax.grid(axis="y", alpha=.18)
ax.legend(frameon=False)

ax = axes[1, 2]
for panel, label, color in [("full400", "Full 400", blue), ("held94", "Held 94", green)]:
    vals = [result["panels"][panel]["epochs"][str(e)]["collapse_diagnostics"]["matched"]["effective_modes"] for e in [24, 26]]
    ax.plot([24, 26], vals, marker="o", lw=2, color=color, label=label)
    for epoch, val in zip([24, 26], vals):
        ax.annotate(f"{val:.1f}", (epoch, val), xytext=(0, 7), textcoords="offset points", ha="center")
ax.set(xlabel="Epoch", ylabel="Effective modes", title="Matched generation diversity")
ax.set_xticks([24, 26])
ax.grid(axis="y", alpha=.18)
ax.legend(frameon=False)

fig.suptitle("NCM-055 raw-MEG: epoch 24 vs epoch 26", fontsize=14, y=.98)
fig.text(.5, .015,
         "Historical development diagnostics. Archived NCM-055 outputs had dropout active; saved-string comparison only.",
         ha="center", color=gray)
fig.tight_layout(rect=(0, .045, 1, .95))
for ext in ["svg", "png"]:
    fig.savefig(out / f"ncm055_epoch24_vs26_full400_plus94.{ext}", dpi=170)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

(out / "plot_provenance.json").write_text(json.dumps({
    "source_sha256": sha(__file__),
    "result_sha256": sha(out / "result.json"),
    "new_evaluation": False,
    "artifacts": {ext: sha(out / f"ncm055_epoch24_vs26_full400_plus94.{ext}") for ext in ["svg", "png"]},
}, indent=2) + "\n")
print(out / "ncm055_epoch24_vs26_full400_plus94.svg")
