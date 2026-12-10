
"""Plot ZTF g, r and i Gaussian-process light curves."""

from pathlib import Path

import numpy as np
import pandas as pd

from historical.photometric_gp import fit_gp, PHASE_RANGE

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


# --------------------------------------------------
# Settings
# --------------------------------------------------

project = Path(__file__).resolve().parents[1]

SN_NAME = None  # Set to a specific SN name, or leave None

colours = {
    "g": "tab:green",
    "r": "tab:orange",
    "i": "tab:blue"
}


# --------------------------------------------------
# Load saved GP results
# --------------------------------------------------

folder = project / "results/riddler/gp_photometry"

nightly = pd.read_csv(folder / "gp_nightly_photometry.csv")
spectra = pd.read_csv(folder / "gp_at_spectral_epochs_wide.csv")
fits = pd.read_csv(folder / "gp_fit_quality.csv")

spectra["ready_for_mangling"] = (
    spectra["ready_for_mangling"].astype(str).str.lower() == "true"
)


# --------------------------------------------------
# Select a suitable supernova
# --------------------------------------------------

if SN_NAME is None:

    counts = spectra.groupby("sn_name").agg(
        n_spectra=("spec_name", "size"),
        n_ready=("ready_for_mangling", "sum")
    )

    good_bands = (
        fits[fits["fit_status"] == "ok"]
        .groupby("sn_name")["band"]
        .nunique()
    )

    counts["good_bands"] = good_bands.fillna(0)

    candidates = counts[
        (counts["n_ready"] >= 1)
        & (counts["good_bands"] >= 2)
    ]

    if candidates.empty:
        raise ValueError("No suitable GP examples found.")

    # Prefer objects with fewer spectral epochs
    simple = candidates[candidates["n_spectra"].between(2, 5)]

    if not simple.empty:
        candidates = simple

    candidates = candidates.sort_values(
        ["good_bands", "n_ready", "n_spectra"],
        ascending=[False, False, True]
    )

    SN_NAME = candidates.index[0]


phot = nightly[nightly["sn_name"] == SN_NAME]
spec = spectra[spectra["sn_name"] == SN_NAME]

if phot.empty or spec.empty:
    raise ValueError(f"No saved GP results for {SN_NAME}")

print(f"Plotting {SN_NAME}")


# --------------------------------------------------
# Plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

# Use a common scale for readable flux values
peak = phot["flux"].abs().max()
exponent = int(np.floor(np.log10(peak))) if peak > 0 else 0
scale = 10.0 ** exponent

for band, colour in colours.items():

    data = phot[
        (phot["band"] == band)
        & phot["phase"].between(*PHASE_RANGE)
    ].sort_values("phase")

    if data.empty:
        continue

    # Observed nightly photometry
    ax.errorbar(
        data["phase"],
        data["flux"] / scale,
        yerr=data["flux_err"] / scale,
        fmt="o",
        ms=3.5,
        color=colour,
        alpha=0.6,
        capsize=0
    )

    # Gaussian-process fit
    model, status = fit_gp(data)

    if model is None:
        print(f"{band}: {status}")
        continue

    gp, y, flux_scale, training = model

    phase_grid = np.linspace(
        training["phase"].min(),
        training["phase"].max(),
        500
    )

    mean, variance = gp.predict(
        y, phase_grid, return_var=True
    )

    mean = mean * flux_scale / scale
    sigma = np.sqrt(np.maximum(variance, 0)) * flux_scale / scale

    ax.plot(
        phase_grid, mean,
        color=colour,
        lw=2,
        label=f"ZTF {band}"
    )

    ax.fill_between(
        phase_grid,
        mean - sigma,
        mean + sigma,
        color=colour,
        alpha=0.10
    )


# Spectroscopic observation times
for index, phase in enumerate(spec["phase"]):

    ax.axvline(
        phase,
        color="0.35",
        linestyle="--",
        linewidth=1,
        alpha=0.4,
        label="Spectral epoch" if index == 0 else None
    )


# --------------------------------------------------
# Formatting
# --------------------------------------------------

ax.set_xlim(-15, 35)

ax.set_xlabel("Rest-frame phase from maximum (days)")
ax.set_ylabel(f"Flux / $10^{{{exponent}}}$ (ZP = 30)")
ax.set_title(f"Gaussian-process light curves: {SN_NAME}")

ax.legend(frameon=False)
ax.grid(alpha=0.15)

plt.tight_layout()


# --------------------------------------------------
# Save and display
# --------------------------------------------------

output = project / "figures/msci/gp_validation"
output.mkdir(parents=True, exist_ok=True)

plt.savefig(output / f"{SN_NAME}_gp.png", dpi=300)
plt.savefig(output / f"{SN_NAME}_gp.pdf")

print(f"Saved figures to: {output}")

plt.show()
