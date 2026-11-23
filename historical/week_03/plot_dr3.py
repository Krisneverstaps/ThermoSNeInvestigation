from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Week 3: first DR3 light-curve and spectral plots
# --------------------------------------------------

project = Path(__file__).resolve().parents[2]
week = Path(__file__).resolve().parent
results = week / "results"
figures = week / "figures"
figures.mkdir(parents=True, exist_ok=True)

data = project / "data" / "dr3_kris"
sn_name = "ZTF18aagrtxs"
phase_limits = (-25, 100)

# Select a specific spectrum or use the one nearest maximum.
spec_name = None

bands = {
    "ztfg": ("g", "#009E73"),
    "ztfr": ("r", "#D55E00"),
    "ztfi": ("i", "#0072B2"),
}

# --------------------------------------------------
# Read the catalogue and SALT2 information
# --------------------------------------------------

sn = pd.read_csv(results / "sn_catalogue.csv")
spectra = pd.read_csv(results / "spectrum_catalogue.csv")

match = sn.loc[sn["sn_name"] == sn_name]
if len(match) != 1:
    raise ValueError(f"Expected one catalogue entry for {sn_name}")

entry = match.iloc[0]
z = float(entry["z"])
t0 = float(entry["t0"])
if not np.isfinite(z) or not np.isfinite(t0) or z <= -1:
    raise ValueError("Invalid redshift or SALT2 maximum")

print(f"\n{sn_name}")
print(f"Redshift: {z:.5f}")
print(f"SALT2 maximum: MJD {t0:.3f}")

# --------------------------------------------------
# Plot the individual, unbinned light-curve observations
# --------------------------------------------------

lc_file = data / "lightcurves" / f"{sn_name}_LC.csv"
lc = pd.read_csv(lc_file, sep=r"\s+", comment="#")

for column in ("mjd", "mag", "mag_err"):
    lc[column] = pd.to_numeric(lc[column], errors="coerce")

lc["filter"] = lc["filter"].astype("string").str.strip().str.lower()
lc["phase"] = (lc["mjd"] - t0) / (1 + z)

# The released magnitude column can contain placeholders (e.g. 99).
# At this stage, plot only finite, usable reported magnitudes.
lc = lc.loc[
    lc["filter"].isin(bands)
    & lc["phase"].between(*phase_limits)
    & lc["mag"].between(10, 35)
    & (lc["mag_err"] > 0)
    & (lc["mag_err"] < 0.5)
].copy()

fig, ax = plt.subplots(figsize=(9, 5))
for band, (label, colour) in bands.items():
    part = lc.loc[lc["filter"] == band]
    if not part.empty:
        ax.errorbar(
            part["phase"], part["mag"], yerr=part["mag_err"],
            fmt="o", ms=3, lw=0.7, alpha=0.75,
            color=colour, linestyle="none", label=f"ZTF {label}",
        )

ax.axvline(0, color="0.5", ls="--", label="SALT2 maximum")
ax.set(xlabel="Rest-frame phase (days)",
       ylabel="Apparent magnitude (mag)",
       title=f"{sn_name} - individual DR3 observations")
ax.set_xlim(phase_limits)
ax.invert_yaxis()
ax.grid(alpha=0.15)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(figures / f"{sn_name}_lightcurve.png", dpi=300)

# --------------------------------------------------
# Examine the spectra available for this SN
# --------------------------------------------------

available = spectra.loc[spectra["sn_name"] == sn_name].copy()
available["phase"] = pd.to_numeric(available["phase"], errors="coerce")
print(f"Available spectra: {len(available)}")

if not available.empty:
    columns = ["spec_name", "phase", "instrument"]
    if "sys_snr" in available:
        columns.append("sys_snr")
    print(available[columns].sort_values("phase").to_string(index=False))

    if spec_name is None:
        with_phase = available.dropna(subset=["phase"])
        if with_phase.empty:
            raise ValueError("No spectrum with a measured phase")
        chosen = with_phase.loc[with_phase["phase"].abs().idxmin()]
    else:
        matches = available.loc[available["spec_name"] == spec_name]
        if matches.empty:
            raise ValueError(f"Spectrum not in catalogue: {spec_name}")
        chosen = matches.iloc[0]

    spec_file = data / "spectra" / "standardised" / str(chosen["spec_name"])
    spectrum = pd.read_csv(
        spec_file, sep=r"\s+", comment="#", header=None,
        usecols=[0, 1], names=["wave", "flux"],
    )
    spectrum = spectrum.apply(pd.to_numeric, errors="coerce").dropna()
    spectrum = spectrum.sort_values("wave")
    if spectrum.empty:
        raise ValueError(f"No usable spectral data in {spec_file.name}")

    # DR3 wavelengths treated as observed frame, converted to SN rest frame.
    wave = spectrum["wave"].to_numpy() / (1 + z)
    flux = spectrum["flux"].to_numpy()

    # A short median filter helps inspect broad features without replacing
    # the unsmoothed spectrum used for the original measurements.
    smooth = pd.Series(flux).rolling(5, center=True, min_periods=1).median()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(wave, flux, color="0.7", lw=0.9, label="Original spectrum")
    ax.plot(wave, smooth, color="#354A63", lw=1.2,
            label="5-sample median (exploratory)")
    ax.set(xlabel="Rest-frame wavelength (Å)",
           ylabel="Released spectral flux",
           title=f"{sn_name} - {chosen['instrument']}, {chosen['phase']:+.1f} d")
    ax.grid(alpha=0.15)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures / f"{sn_name}_spectrum.png", dpi=300)
    print(f"Selected spectrum: {chosen['spec_name']}")

plt.show()
