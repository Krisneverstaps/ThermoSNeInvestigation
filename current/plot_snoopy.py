
"""Plot an original ZTF spectrum and its SNooPy-mangled version."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
SN_NAME = "ZTF19aatlmbo"
SPEC_NAME = None  # Select the first accepted spectrum if None.


results = PROJECT / "results"
folder = results / "riddler/spectral_mangling"
summary = pd.read_csv(folder / "mangling_summary.csv")
photometry = pd.read_csv(folder / "mangling_photometry.csv")
catalogue = pd.read_csv(results / "spectrum_catalogue.csv")

selected = summary[(summary["sn_name"] == SN_NAME) & (summary["status"] == "ok")]
if SPEC_NAME is not None:
    selected = selected[selected["spec_name"] == SPEC_NAME]
if selected.empty:
    raise ValueError(f"No accepted spectrum found for {SN_NAME}")

row = selected.iloc[0]
spec_name = row["spec_name"]
match = catalogue[(catalogue["sn_name"] == SN_NAME) &
                  (catalogue["spec_name"] == spec_name)]
if match.empty:
    raise ValueError(f"Original spectrum not found: {spec_name}")

original_file = Path(str(match.iloc[0]["spec_file"]))
if not original_file.is_file():
    original_file = PROJECT / "data/dr3_kris/spectra/standardised" / spec_name

original = np.loadtxt(original_file, comments="#", ndmin=2)
mangled = np.loadtxt(row["output_file"], comments="#", ndmin=2)
original = original[np.isfinite(original[:, :2]).all(axis=1)]
original = original[np.argsort(original[:, 0])]
original = original[np.r_[True, np.diff(original[:, 0]) > 0]]

wave = mangled[:, 0]
old_flux = np.interp(wave, original[:, 0], original[:, 1])
new_flux = mangled[:, 1]

# Normalise separately to compare spectral shape.
old_scale = np.percentile(np.abs(old_flux), 90)
new_scale = np.percentile(np.abs(new_flux), 90)
if min(old_scale, new_scale) <= 0:
    raise ValueError("Cannot normalise the spectra")

bands = photometry[(photometry["sn_name"] == SN_NAME) &
                   (photometry["spec_name"] == spec_name)].copy()
if bands.empty:
    raise ValueError(f"No saved photometric comparison for {spec_name}")
bands["band"] = bands["filter"].str.replace("ztf_", "", regex=False)

# The original absolute flux scale is arbitrary, so compare colours
# relative to the first usable band.
before = (bands["before_mag"] - bands["gp_mag"]).to_numpy(dtype=float)
before = before - before[0]
after = (bands["after_mag"] - bands["gp_mag"]).to_numpy(dtype=float)

fig, (ax, ax2) = plt.subplots(
    2, 1, figsize=(9, 6.5),
    gridspec_kw={"height_ratios": [3, 1]},
    layout="constrained"
)

ax.plot(wave, old_flux / old_scale, color="0.6", lw=1, label="Original")
ax.plot(wave, new_flux / new_scale, color="tab:blue", lw=1, label="SNooPy mangled")
ax.set(xlabel="Observed wavelength (Å)", ylabel="Normalised flux",
       title=f"{SN_NAME} — {spec_name}")
ax.legend(frameon=False)

x = np.arange(len(bands))
ax2.scatter(x, before, color="0.5",
            label=f"Before")
ax2.errorbar(x, after, yerr=bands["gp_mag_err"], fmt="o",
             color="tab:blue", capsize=3, label="After")
ax2.axhline(0, color="0.5", ls="--", lw=1)
ax2.set(xticks=x, xticklabels=bands["band"], xlabel="ZTF filter",
        ylabel="Synthetic − GP (mag)")
ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.8, 1))

output = PROJECT / "figures/msci/snoopy_validation"
output.mkdir(parents=True, exist_ok=True)
filename = output / f"{Path(spec_name).stem}_snoopy"
fig.savefig(filename.with_suffix(".png"), dpi=300)
fig.savefig(filename.with_suffix(".pdf"))
print(f"Saved: {filename}.png and .pdf")
plt.show()
