from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# Settings
project = Path(__file__).resolve().parents[1]
data = project / "data" / "dr3_kris"
results = project / "results"
figures = project / "figures"
output = results / "spectral_mangling"
output.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

sn_name = "ZTF22aahhywm"
chosen_spectrum = None  # None uses the top-ranked spectrum from spectral_photometry.py
flux_scale_to_cgs = 1.0  # Assumed correct for DR3; confirm units with supervisor
min_filter_coverage = 0.995
max_correction = 3.0

ab_zero_flux = 3631e-23
c_angstrom = 2.99792458e18
colours = {"g": "#009E73", "r": "#D55E00", "i": "#0072B2"}

# Load the photometry comparison produced by spectral_photometry.py
phot_folder = results / "spectral_photometry"
if chosen_spectrum is None:
    ranking = pd.read_csv(phot_folder / f"{sn_name}_spectrum_ranking.csv")
    chosen_spectrum = str(ranking.iloc[0]["spec_name"])

spec_name = Path(chosen_spectrum).name
spec_stem = Path(spec_name).stem
comparison_file = phot_folder / f"{sn_name}_{spec_stem}_comparison.csv"
if not comparison_file.is_file():
    raise FileNotFoundError(f"Run spectral_photometry.py for {spec_name} first.")

comparison = pd.read_csv(comparison_file)
comparison = comparison[comparison["band"].isin(colours)].sort_values("pivot_A").copy()

if len(comparison) < 2 or comparison["band"].duplicated().any():
    raise ValueError("Need at least two different usable filters for mangling.")

for col in ["observed_mag", "observed_mag_err", "synthetic_mag", "filter_coverage"]:
    comparison[col] = pd.to_numeric(comparison[col], errors="coerce")

if not np.isfinite(comparison[["observed_mag", "observed_mag_err", "synthetic_mag"]]).all().all():
    raise ValueError("Invalid magnitudes or uncertainties.")
if (comparison["filter_coverage"] < min_filter_coverage).any():
    raise ValueError("Insufficient spectral filter coverage.")

# Load the matching observed spectrum
catalogue = pd.read_csv(results / "spectrum_catalogue.csv")
match = catalogue[
    (catalogue["sn_name"] == sn_name)
    & (catalogue["spec_name"].astype(str) == spec_name)
]
if len(match) != 1:
    raise ValueError(f"Cannot uniquely find {spec_name} in spectrum catalogue.")

spec_file = Path(str(match.iloc[0]["spec_file"]))
if not spec_file.is_file():
    spec_file = data / "spectra" / "standardised" / spec_name
if not spec_file.is_file():
    raise FileNotFoundError(spec_file)

spec = pd.read_csv(spec_file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
spec = spec.apply(pd.to_numeric, errors="coerce").dropna()
spec = spec.sort_values(0).drop_duplicates(0)
wave = spec.iloc[:, 0].to_numpy(dtype=float)
flux = spec.iloc[:, 1].to_numpy(dtype=float) * flux_scale_to_cgs

if len(wave) < 3 or np.any(wave <= 0) or np.any(np.diff(wave) <= 0):
    raise ValueError("Invalid wavelength grid.")
if not np.isfinite(flux).all():
    raise ValueError("Invalid spectral flux values.")

# Synthetic AB magnitudes (same method as spectral_photometry.py)
def load_filter(band):
    file = project / "filter_responses" / f"ZTF_{band}.dat"
    tab = pd.read_csv(file, sep=r"[\s,]+", engine="python", comment="#",
                      header=None, usecols=[0, 1])
    tab = tab.apply(pd.to_numeric, errors="coerce").dropna()
    tab = tab.sort_values(0).drop_duplicates(0)

    fw = tab.iloc[:, 0].to_numpy(dtype=float)
    tr = np.clip(tab.iloc[:, 1].to_numpy(dtype=float), 0, None)
    if len(fw) < 3 or np.any(fw <= 0) or np.any(np.diff(fw) <= 0):
        raise ValueError(f"Invalid filter: {file}")

    reference = np.trapezoid(tr / fw, fw)
    if reference <= 0:
        raise ValueError(f"No transmission in {file}")
    return fw, tr, reference


def synthetic_mag(wave, flux, filt):
    fw, tr, reference = filt
    lo, hi = max(wave.min(), fw.min()), min(wave.max(), fw.max())
    if lo >= hi:
        return np.nan

    # Integrate using both spectral and filter wavelength samples.
    grid = np.unique(np.r_[lo, hi, wave[(wave > lo) & (wave < hi)],
                           fw[(fw > lo) & (fw < hi)]])
    transmission = np.interp(grid, fw, tr)
    spectral_flux = np.interp(grid, wave, flux)
    integral = np.trapezoid(spectral_flux * transmission * grid, grid)
    if integral <= 0:
        return np.nan

    return -2.5 * np.log10(integral / (ab_zero_flux * c_angstrom * reference))


filters = {band: load_filter(band) for band in comparison["band"]}
original_mag = np.array([
    synthetic_mag(wave, flux, filters[band]) for band in comparison["band"]
])
if not np.isfinite(original_mag).all():
    raise ValueError("Could not calculate synthetic magnitudes.")
if np.abs(original_mag - comparison["synthetic_mag"].to_numpy()).max() > 0.02:
    raise ValueError("Comparison CSV does not match this spectrum. Rerun spectral_photometry.py.")

# Fit a smooth two-parameter correction between the first and last filter pivots
pivots = comparison["pivot_A"].to_numpy(dtype=float)
observed_mag = comparison["observed_mag"].to_numpy(dtype=float)
mag_err = np.maximum(comparison["observed_mag_err"].to_numpy(dtype=float), 1e-4)


def correction(wavelength, blue, red):
    # Linear interpolation in log(correction); constant beyond the filter pivots.
    fraction = np.clip((wavelength - pivots[0]) / (pivots[-1] - pivots[0]), 0, 1)
    return np.exp((1 - fraction) * blue + fraction * red)


def residuals(parameters):
    adjusted_flux = flux * correction(wave, *parameters)
    magnitudes = np.array([
        synthetic_mag(wave, adjusted_flux, filters[band])
        for band in comparison["band"]
    ])
    return (magnitudes - observed_mag) / mag_err


initial = np.log(10) / 2.5 * (original_mag - observed_mag)
initial = np.clip(initial[[0, -1]], -0.95 * np.log(max_correction),
                  0.95 * np.log(max_correction))
fit = least_squares(residuals, x0=initial,
                    bounds=(-np.log(max_correction), np.log(max_correction)))
if not fit.success:
    raise RuntimeError(f"Mangling fit failed: {fit.message}")

factor = correction(wave, *fit.x)
corrected_flux = flux * factor
corrected_mag = np.array([
    synthetic_mag(wave, corrected_flux, filters[band]) for band in comparison["band"]
])

comparison["original_mag"] = original_mag
comparison["mangled_mag"] = corrected_mag
comparison["before_delta_mag"] = original_mag - observed_mag
comparison["after_delta_mag"] = corrected_mag - observed_mag

print(f"\nSupernova: {sn_name}\nSpectrum: {spec_name}")
print(f"Mangling bands: {', '.join(comparison['band'])}")
print("\nBand   Observed   Original   Mangled   Residual after")
for row in comparison.itertuples(index=False):
    print(f" {row.band}      {row.observed_mag:7.3f}    {row.original_mag:7.3f}"
          f"    {row.mangled_mag:7.3f}     {row.after_delta_mag:+.4f}")
print(f"\nCorrection factor: {factor.min():.4f} to {factor.max():.4f}")

# Save the corrected spectrum and diagnostic tables
name = f"{sn_name}_{spec_stem}"
np.savetxt(output / f"{name}_mangled.dat", np.column_stack([wave, corrected_flux]),
           fmt="%.8e", header="observed_wavelength_A corrected_Flambda_cgs")
pd.DataFrame({
    "wavelength_A": wave, "original_flux": flux,
    "correction": factor, "corrected_flux": corrected_flux
}).to_csv(output / f"{name}_correction.csv", index=False)
comparison.to_csv(output / f"{name}_mangling_check.csv", index=False)

# Same four-panel Figure 18 as the original script
fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained",
                         gridspec_kw={"height_ratios": [3, 1]})
ax_spec, ax_mag = axes[0]
ax_factor, ax_res = axes[1]

ax_spec.plot(wave, flux, color="0.6", lw=1, label="Original")
ax_spec.plot(wave, corrected_flux, color="#354A63", lw=1, label="Mangled")
ax_spec.set(xlabel="Observed wavelength (Å)", ylabel=r"$F_\lambda$ (cgs)",
            title=f"{sn_name} before and after mangling")
ax_spec.legend(frameon=False)

ax_factor.plot(wave, factor, color="#354A63")
ax_factor.axhline(1, color="0.5", ls="--", lw=1)
ax_factor.set(xlabel="Observed wavelength (Å)", ylabel="Correction factor")

for row in comparison.itertuples(index=False):
    colour = colours[row.band]
    ax_mag.errorbar(row.pivot_A, row.observed_mag, yerr=row.observed_mag_err,
                    fmt="o", color=colour, capsize=2)
    ax_mag.scatter(row.pivot_A, row.original_mag, marker="x", color=colour, s=65)
    ax_mag.scatter(row.pivot_A, row.mangled_mag, marker="+", color=colour, s=90)
    ax_res.scatter(row.pivot_A, row.before_delta_mag, marker="x", color=colour, s=65)
    ax_res.scatter(row.pivot_A, row.after_delta_mag, marker="o", color=colour, s=35)

for marker, label in [("o", "Photometry"), ("x", "Original"), ("+", "Mangled")]:
    ax_mag.scatter([], [], marker=marker, color="0.3", label=label)
ax_mag.legend(frameon=False, fontsize=9)
ax_mag.invert_yaxis()
ax_mag.set(ylabel="Apparent magnitude", title="Photometry vs spectrum")

ax_res.axhline(0, color="0.5", ls="--", lw=1)
ax_res.set(xlabel="Filter pivot wavelength (Å)", ylabel=r"$\Delta m$ (spec - phot)")
ax_res.set_xticks(pivots, [f"ZTF {band}" for band in comparison["band"]])

fig.savefig(figures / f"{name}_mangling.png", dpi=300)
fig.savefig(figures / f"{name}_mangling.pdf")
plt.show()

print(f"\nSaved corrected spectrum and tables in {output}")
print("Still observed-frame flux: extinction and luminosity conversion come later.")
