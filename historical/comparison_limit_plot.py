
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# --------------------------------------------------
# Settings
# --------------------------------------------------

project = Path(__file__).resolve().parents[1]
data = project / "data" / "dr3_kris" / "lightcurves"
results = project / "results"
figures = project / "figures"
figures.mkdir(parents=True, exist_ok=True)

sn_names = ["ZTF18aagrtxs", "ZTF22aahhywm"]

phase_limits = (-25, 100)
snr_threshold = 5.0
reference_zp = 30.0

# Quality-flag cuts are deliberately NOT applied.
# We want to investigate all limits before Meeting 5.

bands = {
    "ztfg": ("g", "#009E73", "o"),
    "ztfr": ("r", "#D55E00", "s"),
    "ztfi": ("i", "#0072B2", "D"),
}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

# --------------------------------------------------
# Read the catalogue
# --------------------------------------------------

sn_catalogue = pd.read_csv(
    results / "sn_catalogue.csv"
).set_index("sn_name")


# --------------------------------------------------
# Load original ZTF DR3 photometry
# --------------------------------------------------

def load_lightcurve(sn_name):

    file = data / f"{sn_name}_LC.csv"

    if not file.exists():
        raise FileNotFoundError(
            f"Missing DR3 light curve: {file}"
        )

    lc = pd.read_csv(
        file,
        sep=r"\s+",
        comment="#"
    )

    required = {
        "mjd", "filter", "flux", "flux_err", "ZP"
    }

    missing = required - set(lc.columns)

    if missing:
        raise ValueError(
            f"{file.name} missing columns: {sorted(missing)}"
        )

    for col in ("mjd", "flux", "flux_err", "ZP"):
        lc[col] = pd.to_numeric(
            lc[col], errors="coerce"
        )

    lc["filter"] = (
        lc["filter"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    valid = (
        lc["filter"].isin(bands)
        & np.isfinite(lc["mjd"])
        & np.isfinite(lc["flux"])
        & np.isfinite(lc["flux_err"])
        & (lc["flux_err"] > 0)
        & np.isfinite(lc["ZP"])
    )

    lc = lc.loc[valid].copy()

    if lc.empty:
        raise ValueError(
            f"No usable photometry for {sn_name}"
        )

    # Convert every measurement to the same zero point.
    scale = 10 ** (
        0.4 * (reference_zp - lc["ZP"])
    )

    lc["flux"] *= scale
    lc["flux_err"] *= scale

    return lc


# --------------------------------------------------
# Inverse-variance nightly binning
# --------------------------------------------------

def nightly_bin(lc, z, t0):

    lc = lc.copy()

    # Same grouping as current/plot_dr3.py.
    lc["night"] = np.floor(
        lc["mjd"]
    ).astype("int64")

    lc["weight"] = 1.0 / lc["flux_err"] ** 2

    lc["weighted_flux"] = (
        lc["weight"] * lc["flux"]
    )

    lc["weighted_mjd"] = (
        lc["weight"] * lc["mjd"]
    )

    nightly = (
        lc.groupby(
            ["filter", "night"],
            observed=True
        )
        .agg(
            weight=("weight", "sum"),
            weighted_flux=("weighted_flux", "sum"),
            weighted_mjd=("weighted_mjd", "sum"),
            n_observations=("mjd", "size"),
        )
        .reset_index()
    )

    # Inverse-variance weighted flux.
    nightly["flux"] = (
        nightly["weighted_flux"]
        / nightly["weight"]
    )

    # Uncertainty on the weighted mean.
    nightly["flux_err"] = np.sqrt(
        1.0 / nightly["weight"]
    )

    nightly["mjd"] = (
        nightly["weighted_mjd"]
        / nightly["weight"]
    )

    # Rest-frame phase.
    nightly["phase"] = (
        nightly["mjd"] - t0
    ) / (1.0 + z)

    # Detection significance.
    nightly["snr"] = (
        nightly["flux"]
        / nightly["flux_err"]
    )

    nightly["is_detection"] = (
        nightly["snr"] >= snr_threshold
    )

    # --------------------------------------------------
    # Significant detections
    # --------------------------------------------------

    nightly["mag"] = np.nan
    nightly["mag_err"] = np.nan

    detections = (
        nightly["is_detection"]
        & (nightly["flux"] > 0)
    )

    nightly.loc[detections, "mag"] = (
        reference_zp
        - 2.5 * np.log10(
            nightly.loc[detections, "flux"]
        )
    )

    nightly.loc[detections, "mag_err"] = (
        2.5 / np.log(10)
        * nightly.loc[detections, "flux_err"]
        / nightly.loc[detections, "flux"]
    )

    # --------------------------------------------------
    # 5-sigma sensitivity limits
    # --------------------------------------------------

    # This is NOT a measured magnitude of the SN.
    # It is the magnitude corresponding to 5*flux_err.

    nightly["mag_limit"] = (
        reference_zp
        - 2.5 * np.log10(
            snr_threshold * nightly["flux_err"]
        )
    )

    return nightly


# --------------------------------------------------
# Create the two-panel figure
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 1,
    figsize=(7.5, 9.5),
    sharex=True,
    sharey=True
)

for index, (ax, sn_name) in enumerate(
    zip(axes, sn_names)
):

    if sn_name not in sn_catalogue.index:
        raise ValueError(
            f"{sn_name} missing from SN catalogue"
        )

    sn = sn_catalogue.loc[sn_name]

    z = float(sn["z"])
    t0 = float(sn["t0"])

    if (
        not np.isfinite(z)
        or not np.isfinite(t0)
        or z <= -1
    ):
        raise ValueError(
            f"Invalid redshift or t0 for {sn_name}"
        )

    lc = load_lightcurve(sn_name)

    nightly = nightly_bin(
        lc, z, t0
    )

    view = nightly.loc[
        nightly["phase"].between(*phase_limits)
    ].copy()

    print(f"\n{sn_name}")
    print(f"Redshift: {z:.5f}")
    print(f"Nightly bins displayed: {len(view)}")

    # --------------------------------------------------
    # Plot the three photometric bands
    # --------------------------------------------------

    for band, (label, colour, marker) in bands.items():

        sample = view.loc[
            view["filter"] == band
        ]

        detections = sample.loc[
            sample["is_detection"]
        ]

        limits = sample.loc[
            ~sample["is_detection"]
        ]

        # Significant detections with error bars.
        if not detections.empty:

            ax.errorbar(
                detections["phase"],
                detections["mag"],
                yerr=detections["mag_err"],
                fmt=marker,
                markersize=3.8,
                color=colour,
                linestyle="none",
                elinewidth=0.75,
                capsize=0,
                alpha=0.85,
                zorder=2
            )

        # Every below-threshold nightly measurement.
        if not limits.empty:

            ax.scatter(
                limits["phase"],
                limits["mag_limit"],
                marker="v",
                s=45,
                facecolors="none",
                edgecolors=colour,
                linewidths=1.1,
                alpha=0.9,
                zorder=3
            )

        print(
            f"  {label}: "
            f"{len(detections)} detections, "
            f"{len(limits)} limits"
        )

    # --------------------------------------------------
    # Print the shallowest limits for investigation
    # --------------------------------------------------

    shallow = (
        view.loc[~view["is_detection"]]
        .nsmallest(3, "mag_limit")
    )

    if not shallow.empty:

        print("\n  Three shallowest 5-sigma limits:")

        print(
            shallow[
                [
                    "filter",
                    "phase",
                    "flux_err",
                    "mag_limit"
                ]
            ]
            .round(3)
            .to_string(index=False)
        )

    # --------------------------------------------------
    # Axis formatting
    # --------------------------------------------------

    ax.axvline(
        0,
        color="0.45",
        linestyle="--",
        linewidth=1.0
    )

    ax.set_xlim(phase_limits)

    ax.set_xlabel(
        "Rest-frame phase (days)"
    )

    ax.set_title(
        f"({chr(97 + index)}) {sn_name}",
        fontsize=12,
        pad=10
    )

    ax.grid(alpha=0.14)


# Shared magnitude axis (smaller means brighter).
axes[0].set_ylabel(
    "Apparent magnitude (mag)"
)

axes[0].invert_yaxis()
axes[0].tick_params(axis="x", labelbottom=True)

# --------------------------------------------------
# Shared legend
# --------------------------------------------------

legend_handles = []

for label, colour, marker in bands.values():

    legend_handles.append(
        Line2D(
            [], [],
            marker=marker,
            color=colour,
            linestyle="none",
            markersize=6,
            label=f"ZTF {label}"
        )
    )

legend_handles.append(
    Line2D(
        [], [],
        marker="v",
        color="0.35",
        markerfacecolor="none",
        linestyle="none",
        markersize=7,
        label="5σ sensitivity limit"
    )
)

legend_handles.append(
    Line2D(
        [], [],
        color="0.45",
        linestyle="--",
        linewidth=1,
        label="SALT2 maximum"
    )
)
fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=9,
    bbox_to_anchor=(0.5, 0.02)
)

fig.suptitle(
    "Nightly-binned ZTF light curves with all 5σ limits",
    fontsize=12,
    y=0.98
)

# Display x-axis tick labels on both panels
axes[0].tick_params(axis="x", labelbottom=True)

fig.subplots_adjust(
    left=0.13,
    right=0.97,
    top=0.92,
    bottom=0.13,
    hspace=0.34
)


# --------------------------------------------------
# Save the combined Figure 9
# --------------------------------------------------

output = figures / "Figure_9_all_5sigma_limits_comparison"

fig.savefig(
    output.with_suffix(".png"),
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    output.with_suffix(".pdf"),
    bbox_inches="tight"
)

print("\nSaved comparison figures:")
print(output.with_suffix(".png"))
print(output.with_suffix(".pdf"))

plt.show()
