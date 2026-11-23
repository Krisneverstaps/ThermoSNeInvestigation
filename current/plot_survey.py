from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings
# --------------------------------------------------

project = Path(__file__).resolve().parents[1]

# Choose which epoch separations to display
gap_days_to_plot = [1, 2, 3, 4, 5]

# --------------------------------------------------
# Data locations
# --------------------------------------------------

selection = project / "results/selections"
figures = project / "figures"
figures.mkdir(exist_ok=True)

cutflow = pd.read_csv(selection / "cutflow.csv")
epochs = pd.read_csv(selection / "sne_epoch_spacing.csv")

# SNe with at least two spectrum files
multi = epochs[epochs["n_spectra"] >= 2]

# Read the selected epoch separations
gap_columns = [
    f"epochs_{gap}d"
    for gap in gap_days_to_plot
]

missing = [
    column for column in gap_columns
    if column not in epochs.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}. "
        "Update epoch_gaps in riddler_selection.py "
        "and run it again."
    )

gap_colours = {
    1: "#56B4E9",
    2: "#009E73",
    3: "#0072B2",
    4: "#D55E00",
    5: "#CC79A7"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})


# --------------------------------------------------
# Figure 1: Selection cutflow
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 4),
    layout="constrained"
)

y = np.arange(len(cutflow))

bars_sne = ax.barh(
    y - 0.2, cutflow["n_sne"], 0.38,
    color="#0072B2", label="SNe"
)

bars_spec = ax.barh(
    y + 0.2, cutflow["n_spectra"], 0.38,
    color="#D55E00", label="Spectra"
)

ax.bar_label(bars_sne, fmt="%.0f", padding=3, fontsize=8)
ax.bar_label(bars_spec, fmt="%.0f", padding=3, fontsize=8)

ax.set_xlim(
    0,
    cutflow[["n_sne", "n_spectra"]].to_numpy().max() * 1.18
)

ax.set_yticks(y, cutflow["selection"])
ax.invert_yaxis()
ax.set_xlabel("Number remaining")
ax.legend(frameon=False)

fig.savefig(figures / "dr3_cutflow.pdf")
fig.savefig(
    figures / "dr3_cutflow.png",
    dpi=300
)


# --------------------------------------------------
# Figure 2: Spectral phase coverage and epochs
# --------------------------------------------------

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(11, 4),
    layout="constrained"
)

# Time between the first and last qualifying spectra
spans = multi["phase_span_days"]

ax1.hist(
    spans,
    bins=np.arange(0, np.ceil(spans.max()) + 2, 1),
    color="#009E73",
    edgecolor="white"
)

ax1.set_xlabel("Spectral phase span (rest-frame days)")
ax1.set_ylabel("Number of SNe")


# --------------------------------------------------
# Number of distinct epochs for each gap
# --------------------------------------------------

max_epochs = int(multi[gap_columns].max().max())
x = np.arange(1, max_epochs + 1)

n_gaps = len(gap_days_to_plot)
bar_width = 0.8 / n_gaps

offsets = (
    np.arange(n_gaps) - (n_gaps - 1) / 2
) * bar_width

for gap, column, offset in zip(
    gap_days_to_plot, gap_columns, offsets
):

    counts = (
        multi[column]
        .value_counts()
        .reindex(x, fill_value=0)
    )

    ax2.bar(
        x + offset,
        counts,
        bar_width,
        color=gap_colours[gap],
        label=f"{gap}-day gap"
    )

ax2.set_xticks(x)
ax2.set_xlabel("Number of distinct epochs")
ax2.set_ylabel("Number of SNe")
ax2.legend(frameon=False, fontsize=9)


# --------------------------------------------------
# Print epoch coverage counts
# --------------------------------------------------

print(f"\nSNe with at least two spectra: {len(multi):,}\n")

print(
    f"{'Gap':<12}"
    f"{'At least 2 epochs':>20}"
    f"{'At least 3 epochs':>20}"
)

for gap, column in zip(gap_days_to_plot, gap_columns):

    n_two = (multi[column] >= 2).sum()
    n_three = (multi[column] >= 3).sum()

    print(
        f"{gap}-day gap".ljust(12)
        + f"{n_two:>20,}"
        + f"{n_three:>20,}"
    )


# --------------------------------------------------
# Save figures
# --------------------------------------------------

fig.savefig(figures / "dr3_epoch_coverage.pdf")
fig.savefig(
    figures / "dr3_epoch_coverage.png",
    dpi=300
)

plt.show()
