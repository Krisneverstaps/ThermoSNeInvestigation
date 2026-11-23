
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings
# --------------------------------------------------

project = Path(__file__).resolve().parents[2]
week = Path(__file__).resolve().parent

data = project / "data" / "dr3_kris"
figures = week / "figures"
results = week / "results"

figures.mkdir(exist_ok=True)
results.mkdir(exist_ok=True)

sn_name = "ZTF18aagrtxs"
phase_limits = (-30, 60)
zp = 30.0
min_snr = 5

bands = {
    "ztfg": ("g", "forestgreen"),
    "ztfr": ("r", "firebrick"),
    "ztfi": ("i", "darkorange")
}

# --------------------------------------------------
# Load the light curve and SALT2 parameters
# --------------------------------------------------

lc = pd.read_csv(
    data / "lightcurves" / f"{sn_name}_LC.csv",
    sep=r"\s+",
    comment="#"
)

salt = pd.read_csv(
    data / "tables/saltfit/ztfdr3_salt2-T21params_gri.csv"
)

salt.columns = salt.columns.str.strip()

sn = salt[
    salt["ztfname"].str.strip() == sn_name
]

if len(sn) != 1:
    raise ValueError(f"Expected one SALT2 fit for {sn_name}")

t0 = float(sn.iloc[0]["t0"])
z = float(sn.iloc[0]["z"])

# Keep measurements with usable flux uncertainties
for col in ["mjd", "flux", "flux_err", "ZP"]:
    lc[col] = pd.to_numeric(lc[col], errors="coerce")

lc["filter"] = lc["filter"].str.strip().str.lower()

good = (
    lc["filter"].isin(bands)
    & np.isfinite(lc["mjd"])
    & np.isfinite(lc["flux"])
    & np.isfinite(lc["flux_err"])
    & (lc["flux_err"] > 0)
    & np.isfinite(lc["ZP"])
)

lc = lc[good].copy()

# Convert all flux measurements to ZP = 30
scale = 10 ** (0.4 * (zp - lc["ZP"]))

lc["flux"] *= scale
lc["flux_err"] *= scale

lc["phase"] = (lc["mjd"] - t0) / (1 + z)

# --------------------------------------------------
# Combine observations from the same night
# --------------------------------------------------

# Include all usable flux measurements before applying
# the detection threshold to the nightly measurements.
lc["night"] = np.floor(lc["mjd"]).astype(int)

lc["weight"] = 1 / lc["flux_err"] ** 2
lc["weighted_flux"] = lc["weight"] * lc["flux"]
lc["weighted_mjd"] = lc["weight"] * lc["mjd"]

nightly = (
    lc.groupby(["filter", "night"], as_index=False)
    .agg(
        weight=("weight", "sum"),
        weighted_flux=("weighted_flux", "sum"),
        weighted_mjd=("weighted_mjd", "sum"),
        n_observations=("mjd", "size")
    )
)

nightly["flux"] = (
    nightly["weighted_flux"] / nightly["weight"]
)

nightly["flux_err"] = 1 / np.sqrt(nightly["weight"])

nightly["mjd"] = (
    nightly["weighted_mjd"] / nightly["weight"]
)

nightly["phase"] = (
    nightly["mjd"] - t0
) / (1 + z)

# --------------------------------------------------
# Calculate magnitudes for significant detections
# --------------------------------------------------

def calculate_magnitudes(data):

    data = data.copy()
    data["snr"] = data["flux"] / data["flux_err"]

    detected = data[
        (data["snr"] >= min_snr)
        & (data["flux"] > 0)
    ].copy()

    detected["mag"] = (
        zp - 2.5 * np.log10(detected["flux"])
    )

    detected["mag_err"] = (
        2.5 / np.log(10)
        * detected["flux_err"] / detected["flux"]
    )

    return detected


original = calculate_magnitudes(lc)
binned = calculate_magnitudes(nightly)

# Restrict the displayed phase range
original = original[
    original["phase"].between(*phase_limits)
]

binned = binned[
    binned["phase"].between(*phase_limits)
]

print(f"\nSupernova: {sn_name}")
print(f"Original detections: {len(original):,}")
print(f"Nightly-binned detections: {len(binned):,}")

# --------------------------------------------------
# Compare the original and nightly-binned light curves
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(13.5, 5.3),
    sharex=True,
    sharey=True,
    layout="constrained"
)

samples = [
    (original, "Original observations", 0.45, 3.4),
    (binned, "Nightly-binned observations", 0.9, 4.7)
]

for ax, (sample, title, alpha, size) in zip(axes, samples):

    for band, (label, colour) in bands.items():

        part = sample[sample["filter"] == band]

        if part.empty:
            continue

        ax.errorbar(
            part["phase"],
            part["mag"],
            yerr=part["mag_err"],
            fmt="o",
            markersize=size,
            color=colour,
            alpha=alpha,
            linestyle="none",
            label=f"ZTF {label}"
        )

    ax.axvline(
        0,
        color="grey",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(f"{title} (N={len(sample):,})")
    ax.set_xlabel("Rest-frame phase (days)")
    ax.set_xlim(phase_limits)
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)

axes[0].set_ylabel("Apparent magnitude (mag)")
axes[0].invert_yaxis()

fig.suptitle(
    f"{sn_name}: original and nightly-binned photometry"
)

# --------------------------------------------------
# Save the figure and nightly measurements
# --------------------------------------------------

fig.savefig(
    figures / f"{sn_name}_original_vs_nightly.png",
    dpi=300
)

fig.savefig(
    figures / f"{sn_name}_original_vs_nightly.pdf"
)

nightly.to_csv(
    results / f"{sn_name}_nightly_binned.csv",
    index=False
)

plt.show()
