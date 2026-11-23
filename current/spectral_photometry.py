from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings and folders
# --------------------------------------------------
project = Path(__file__).resolve().parents[1]
data = project / "data" / "dr3_kris"
results = project / "results"
figures = project / "figures"
output = results / "spectral_photometry"
figures.mkdir(exist_ok=True)
output.mkdir(parents=True, exist_ok=True)

sn_name = "ZTF22aahhywm"
spectrum_mode = "best_photometry"  # "highest_snr" or "nearest_maximum"
chosen_spectrum = None             # Or an exact spectrum filename

phot_snr_min = 5.0
max_days_each_side = 3.0
max_gap_days = 5.0
same_epoch_tolerance = 0.02
min_filter_coverage = 0.995
reference_zp = 30.0
flux_scale_to_cgs = 1.0          # Assumed; confirm DR3 flux units with supervisor

ab_zero_flux = 3631e-23
c_angstrom = 2.99792458e18
bands = {"g": "#009E73", "r": "#D55E00", "i": "#0072B2"}

# --------------------------------------------------
# Nightly photometry from plot_dr3.py
# --------------------------------------------------
nightly_file = results / f"{sn_name}_nightly.csv"
if not nightly_file.is_file():
    raise FileNotFoundError(f"Missing {nightly_file}. Run plot_dr3.py first.")

nightly = pd.read_csv(nightly_file)
for col in ("mjd", "flux", "flux_err"):
    nightly[col] = pd.to_numeric(nightly[col], errors="coerce")
nightly["filter"] = nightly["filter"].astype("string").str.strip().str.lower()
nightly = nightly.loc[
    np.isfinite(nightly["mjd"]) & np.isfinite(nightly["flux"])
    & np.isfinite(nightly["flux_err"]) & (nightly["flux_err"] > 0)
].copy()
nightly["snr"] = nightly["flux"] / nightly["flux_err"]

print("Using existing nightly-binned photometry.")
print("Assuming quality flags were applied before binning.")
print("Assuming nightly fluxes use ZP = 30.\n")

# --------------------------------------------------
# Read spectra and filter responses
# --------------------------------------------------
def load_spectrum(row):
    file = Path(str(row["spec_file"]))
    if not file.is_file():
        file = data / "spectra" / "standardised" / str(row["spec_name"])
    if not file.is_file():
        raise FileNotFoundError(f"Spectrum not found: {file}")

    spec = pd.read_csv(file, sep=r"\s+", comment="#", header=None, usecols=[0, 1])
    spec = spec.apply(pd.to_numeric, errors="coerce").dropna()
    spec = spec.sort_values(0).drop_duplicates(0)
    wave = spec.iloc[:, 0].to_numpy(dtype=float)
    flux = spec.iloc[:, 1].to_numpy(dtype=float) * flux_scale_to_cgs

    if len(wave) < 3 or np.any(wave <= 0) or np.any(np.diff(wave) <= 0):
        raise ValueError(f"Invalid wavelength grid: {file}")
    if not np.isfinite(flux).all():
        raise ValueError(f"Invalid flux values: {file}")
    return wave, flux


def load_filter(band):
    file = project / "filter_responses" / f"ZTF_{band}.dat"
    tab = pd.read_csv(file, sep=r"[\s,]+", engine="python", comment="#",
                      header=None, usecols=[0, 1])
    tab = tab.apply(pd.to_numeric, errors="coerce").dropna()
    tab = tab.sort_values(0).drop_duplicates(0)
    fw = tab.iloc[:, 0].to_numpy(dtype=float)
    tr = np.clip(tab.iloc[:, 1].to_numpy(dtype=float), 0, None)

    if len(fw) < 3 or np.any(fw <= 0) or np.any(np.diff(fw) <= 0):
        raise ValueError(f"Invalid filter curve: {file}")
    reference = np.trapezoid(tr / fw, fw)
    if reference <= 0:
        raise ValueError(f"No transmission in {file}")
    pivot = np.sqrt(np.trapezoid(tr * fw, fw) / reference)
    return {"wave": fw, "transmission": tr, "reference": reference, "pivot": pivot}


filters = {band: load_filter(band) for band in bands}

# --------------------------------------------------
# Synthetic AB magnitudes in the observer frame
# --------------------------------------------------
def wavelength_grid(wave, filt):
    fw = filt["wave"]
    lo, hi = max(wave.min(), fw.min()), min(wave.max(), fw.max())
    if lo >= hi:
        return np.array([])
    return np.unique(np.r_[lo, wave[(wave > lo) & (wave < hi)],
                           fw[(fw > lo) & (fw < hi)], hi])


def filter_coverage(wave, filt):
    grid = wavelength_grid(wave, filt)
    if len(grid) < 2:
        return 0.0
    tr = np.interp(grid, filt["wave"], filt["transmission"])
    covered = np.trapezoid(tr / grid, grid)
    return float(np.clip(covered / filt["reference"], 0, 1))


def synthetic_mag(wave, flux, filt):
    grid = wavelength_grid(wave, filt)
    if len(grid) < 3:
        return np.nan
    tr = np.interp(grid, filt["wave"], filt["transmission"])
    spec_flux = np.interp(grid, wave, flux)
    numerator = np.trapezoid(spec_flux * tr * grid, grid)
    denominator = ab_zero_flux * c_angstrom * filt["reference"]
    if numerator <= 0 or denominator <= 0:
        return np.nan
    return -2.5 * np.log10(numerator / denominator)

# --------------------------------------------------
# Estimate photometry at each spectral observation time
# --------------------------------------------------
def photometry_at_time(band, time):
    phot = nightly.loc[
        (nightly["filter"] == f"ztf{band}")
        & (nightly["snr"] >= phot_snr_min) & (nightly["flux"] > 0)
    ].sort_values("mjd")
    if phot.empty:
        return None

    closest = phot.iloc[np.argmin(abs(phot["mjd"].to_numpy() - time))]
    dt = abs(float(closest["mjd"]) - time)
    if dt <= same_epoch_tolerance:
        return float(closest["flux"]), float(closest["flux_err"]), "nearby", dt

    before, after = phot.loc[phot["mjd"] < time], phot.loc[phot["mjd"] > time]
    if before.empty or after.empty:
        return None
    left, right = before.iloc[-1], after.iloc[0]
    t1, t2 = float(left["mjd"]), float(right["mjd"])
    if (time - t1 > max_days_each_side or t2 - time > max_days_each_side
            or t2 - t1 > max_gap_days or t2 <= t1):
        return None

    # Linear interpolation in flux; quoted errors are statistical only.
    fraction = (time - t1) / (t2 - t1)
    flux = (1 - fraction) * left["flux"] + fraction * right["flux"]
    error = np.hypot((1 - fraction) * left["flux_err"],
                     fraction * right["flux_err"])
    return float(flux), float(error), "interpolated", t2 - t1

# --------------------------------------------------
# Load catalogues and rank spectra by usable photometry
# --------------------------------------------------
sn_catalogue = pd.read_csv(results / "sn_catalogue.csv")
spec_catalogue = pd.read_csv(results / "spectrum_catalogue.csv")
sn = sn_catalogue.loc[sn_catalogue["sn_name"] == sn_name]
if len(sn) != 1:
    raise ValueError(f"Expected one SN catalogue row for {sn_name}")
z = float(sn.iloc[0]["z"])
if not np.isfinite(z) or z < 0:
    raise ValueError("Invalid redshift")

spectra = spec_catalogue.loc[spec_catalogue["sn_name"] == sn_name].copy()
if spectra.empty:
    raise ValueError(f"No spectra found for {sn_name}")
for col in ("spec_mjd", "phase", "sys_snr"):
    spectra[col] = pd.to_numeric(spectra[col], errors="coerce")
spectra = spectra.loc[np.isfinite(spectra["spec_mjd"])].copy()

rows = []
for index, row in spectra.iterrows():
    try:
        trial_wave, _ = load_spectrum(row)
        useful = [band for band in bands
                  if filter_coverage(trial_wave, filters[band]) >= min_filter_coverage
                  and photometry_at_time(band, float(row["spec_mjd"])) is not None]
        rows.append({"index": index, "spec_name": row["spec_name"],
                     "phase": row["phase"], "sys_snr": row["sys_snr"],
                     "usable_bands": len(useful), "bands": ",".join(useful)})
    except (FileNotFoundError, ValueError) as exc:
        print(f"Skipping {row['spec_name']}: {exc}")

if not rows:
    raise ValueError("No readable spectra for this SN")
ranked = pd.DataFrame(rows)
ranked["good_snr"] = ranked["sys_snr"].fillna(0) >= 10
ranked["abs_phase"] = ranked["phase"].abs().fillna(999)
ranked = ranked.sort_values(
    ["usable_bands", "good_snr", "sys_snr", "abs_phase"],
    ascending=[False, False, False, True]
)
ranked.drop(columns=["index", "good_snr", "abs_phase"]).to_csv(
    output / f"{sn_name}_spectrum_ranking.csv", index=False)
print("Spectrum choices:")
print(ranked[["spec_name", "phase", "sys_snr", "bands"]])

# --------------------------------------------------
# Choose the spectrum and compare g, r, i magnitudes
# --------------------------------------------------
if chosen_spectrum is not None:
    matches = ranked.loc[ranked["spec_name"] == chosen_spectrum]
    if len(matches) != 1:
        raise ValueError(f"Spectrum not found: {chosen_spectrum}")
    index = matches.iloc[0]["index"]
elif spectrum_mode == "best_photometry":
    index = ranked.iloc[0]["index"]
elif spectrum_mode == "highest_snr":
    index = ranked.sort_values("sys_snr", ascending=False).iloc[0]["index"]
elif spectrum_mode == "nearest_maximum":
    index = ranked.sort_values("abs_phase").iloc[0]["index"]
else:
    raise ValueError("Unknown spectrum_mode")

selected = spectra.loc[index]
spec_mjd = float(selected["spec_mjd"])
wave, flux = load_spectrum(selected)
print(f"\nSupernova: {sn_name}, z = {z:.5f}")
print(f"Spectrum: {selected['spec_name']}")
print(f"Instrument: {selected.get('instrument', 'unknown')}")
print(f"Rest-frame phase: {selected['phase']:+.2f} days")
print(f"Spectrum MJD: {spec_mjd:.3f}")
print(f"Observed wavelength range: {wave.min():.0f}-{wave.max():.0f} Å")

measurements = []
for band in bands:
    coverage = filter_coverage(wave, filters[band])
    if coverage < min_filter_coverage:
        print(f"ZTF {band}: incomplete spectral coverage ({coverage:.1%})")
        continue
    phot = photometry_at_time(band, spec_mjd)
    if phot is None:
        print(f"ZTF {band}: no usable photometry at spectral epoch")
        continue

    phot_flux, phot_error, method, gap = phot
    if phot_flux <= 0:
        continue
    observed_mag = reference_zp - 2.5 * np.log10(phot_flux)
    observed_err = 2.5 / np.log(10) * phot_error / phot_flux
    spec_mag = synthetic_mag(wave, flux, filters[band])
    if not np.isfinite(spec_mag):
        print(f"ZTF {band}: synthetic magnitude could not be calculated")
        continue
    difference = spec_mag - observed_mag
    measurements.append({"band": band, "pivot_A": filters[band]["pivot"],
                         "observed_mag": observed_mag, "observed_mag_err": observed_err,
                         "synthetic_mag": spec_mag, "delta_mag": difference,
                         "method": method, "time_gap_days": gap,
                         "filter_coverage": coverage})
    print(f"ZTF {band}: observed {observed_mag:.3f} +/- {observed_err:.3f}, "
          f"synthetic {spec_mag:.3f}, difference {difference:+.3f} "
          f"({method}, {gap:.2f} days)")

comparison = pd.DataFrame(measurements)
if not comparison.empty:
    comparison = comparison.sort_values("pivot_A")
    stem = Path(str(selected["spec_name"])).stem
    comparison.to_csv(output / f"{sn_name}_{stem}_comparison.csv", index=False)
else:
    print("\nNo usable filters for this spectrum. Inspect the spectrum ranking.")

# --------------------------------------------------
# Plot the original spectrum and magnitude comparison
# --------------------------------------------------
fig = plt.figure(figsize=(12, 5), layout="constrained")
grid = fig.add_gridspec(2, 2, width_ratios=[1.4, 1], height_ratios=[3, 1])
ax1 = fig.add_subplot(grid[:, 0])
ax2 = fig.add_subplot(grid[0, 1])
ax3 = fig.add_subplot(grid[1, 1], sharex=ax2)

ax1.plot(wave, flux, color="#354A63", lw=1)
ax1.set(xlabel="Observed wavelength (Å)",
        ylabel=r"$F_\lambda$ (erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)",
        title=f"{sn_name} - original spectrum")

if not comparison.empty:
    for row in comparison.itertuples(index=False):
        colour = bands[row.band]
        ax2.errorbar(row.pivot_A, row.observed_mag, yerr=row.observed_mag_err,
                     fmt="o", ms=6, color=colour, capsize=2)
        ax2.scatter(row.pivot_A, row.synthetic_mag, marker="x", s=75, color=colour)
        ax3.errorbar(row.pivot_A, row.delta_mag, yerr=row.observed_mag_err,
                     fmt="o", color=colour, capsize=2)
    ax2.scatter([], [], marker="o", color="0.3", label="Light curve")
    ax2.scatter([], [], marker="x", color="0.3", label="Synthetic AB")
    ax2.legend(frameon=False, fontsize=9)
    ax2.invert_yaxis()
else:
    ax2.text(0.5, 0.5, "No usable filter comparisons", ha="center", va="center",
             transform=ax2.transAxes)

ax2.set(ylabel="Apparent magnitude", title="Photometry vs spectrum")
ax3.axhline(0, color="0.5", ls="--", lw=1)
ax3.set(xlabel="Filter pivot wavelength (Å)", ylabel=r"$\Delta m$ (spec - phot)")
ax3.set_xticks([filters[b]["pivot"] for b in bands], [f"ZTF {b}" for b in bands])
ax3.set_xlim(min(f["pivot"] for f in filters.values()) - 350,
             max(f["pivot"] for f in filters.values()) + 350)

filename = f"{sn_name}_{Path(str(selected['spec_name'])).stem}_validation"
fig.savefig(figures / f"{filename}.png", dpi=300)
fig.savefig(figures / f"{filename}.pdf")
plt.show()

print(f"\nSaved results in {output}")
print("Preliminary comparison only: no mangling or luminosity conversion.")
print("Magnitude error bars include reported photometric errors only.")
print("Verify spectral flux units, nightly zero point and cleaned photometry.")
