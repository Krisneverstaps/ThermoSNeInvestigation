from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Use the results we have already calculated
project = Path(__file__).resolve().parents[1]
folder = project / "results/resolution_audit/selection_analysis"

summary = pd.read_csv(folder / "sampling_selection_summary.csv")
epochs = pd.read_csv(folder / "sampling_epoch_comparison.csv")

# Keep the same groups and colours in both figures
samples = [
    "All spectra",
    "Spacing ≤10 Å",
    "Spacing ≤3 Å"
]

labels = [
    "No spacing restriction",
    "Spacing ≤10 Å",
    "Spacing ≤3 Å"
]

colours = ["#555555", "#0072B2", "#009E73"]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

# --------------------------------------------------
# Figure 1: How much of our sample remains?
# --------------------------------------------------

data = summary.set_index("sample").loc[samples]

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 4.2),
    layout="constrained"
)

for ax, column, percent, title in zip(
    axes,
    ["n_sne", "n_spectra"],
    ["sne_retained_pct", "spectra_retained_pct"],
    ["Supernovae", "Spectra"]
):

    values = data[column].to_numpy()
    percentages = data[percent].to_numpy()

    y = np.arange(len(samples))

    ax.barh(
        y, values,
        color=colours,
        height=0.5
    )

    for i, (value, pct) in enumerate(
        zip(values, percentages)
    ):
        ax.text(
            value + max(values) * 0.025,
            i,
            f"{value:,}  ({pct:.1f}%)",
            va="center",
            fontsize=10
        )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.38)
    ax.set_xlabel("Number remaining")
    ax.set_title(title)

    ax.grid(axis="x", alpha=0.12)
    ax.set_axisbelow(True)

fig.suptitle(
    "Sample remaining after wavelength-spacing requirements",
    fontsize=13
)

fig.savefig(
    folder / "sampling_selection_clear.png",
    dpi=300
)
fig.savefig(folder / "sampling_selection_clear.pdf")


# --------------------------------------------------
# Figure 2: How many distinct epochs remain?
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 4.2),
    layout="constrained"
)

for ax, column, title in zip(
    axes,
    ["sne_2_epochs", "sne_3_epochs"],
    ["At least 2 epochs", "At least 3 epochs"]
):

    for name, label, colour in zip(
        samples, labels, colours
    ):

        data = epochs[
            epochs["sample"] == name
        ].sort_values("gap_days")

        ax.plot(
            data["gap_days"],
            data[column],
            marker="o",
            markersize=5,
            linewidth=1.8,
            color=colour,
            label=label
        )

        # Label the results at a 3-day separation
        point = data[data["gap_days"] == 3]

        if not point.empty:
            value = int(point[column].iloc[0])

            ax.annotate(
                str(value),
                (3, value),
                xytext=(6, 6),
                textcoords="offset points",
                color=colour,
                fontsize=9
            )

    ax.set_title(title)
    ax.set_xlabel("Minimum epoch separation (rest-frame days)")
    ax.set_ylabel("Number of SNe")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.15)
    ax.set_axisbelow(True)

axes[0].legend(
    frameon=False,
    fontsize=9
)

fig.savefig(
    folder / "sampling_epochs_clear.png",
    dpi=300
)
fig.savefig(folder / "sampling_epochs_clear.pdf")

plt.show()
