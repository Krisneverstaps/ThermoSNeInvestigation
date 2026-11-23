from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings and files
# --------------------------------------------------
project = Path(__file__).resolve().parents[1]
data = project / "data" / "dr3_kris"
results = project / "results"
figures = project / "figures"
figures.mkdir(parents=True, exist_ok=True)

sn_names = ["ZTF22aahhywm"]
phase_limits = (-20, -10)
snr_threshold = 5.0
reference_zp = 30.0

limit_plot_mode = "all"            # "all", "deepest", or "none"
spectrum_mode = "highest_snr"      # Or "nearest_maximum"
chosen_spectra = {}               # e.g. {"ZTF22aahhywm": "exact_filename.DAT"}
good_flags_only = True            # Exclude observations with any of the first five bits set
input_wavelength_frame = "observed"
wavelength_limits = None
show_filter_responses = True

bands = {
    "ztfg": ("g", "#009E73", "o"),
    "ztfr": ("r", "#D55E00", "s"),
    "ztfi": ("i", "#0072B2", "D")
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

if limit_plot_mode not in {"all", "deepest", "none"}:
    raise ValueError("Unknown limit_plot_mode")
if spectrum_mode not in {"highest_snr", "nearest_maximum"}:
    raise ValueError("Unknown spectrum_mode")
if input_wavelength_frame not in {"observed", "rest"}:
    raise ValueError("Unknown input_wavelength_frame")

sn_catalogue = pd.read_csv(results / "sn_catalogue.csv").set_index("sn_name")
spec_catalogue = pd.read_csv(results / "spectrum_catalogue.csv")
for column in ("phase", "sys_snr"):
    spec_catalogue[column] = pd.to_numeric(spec_catalogue[column], errors="coerce")


# --------------------------------------------------
# Choose a spectrum to display
# --------------------------------------------------
def choose_spectrum(name, records):
    if records.empty:
        return None

    if name in chosen_spectra:
        matches = records.loc[records["spec_name"] == chosen_spectra[name]]
        if len(matches) != 1:
            raise ValueError(f"Selected spectrum not found exactly once: {chosen_spectra[name]}")
        return matches.iloc[0]

    if spectrum_mode == "highest_snr":
        good = records.loc[np.isfinite(records["sys_snr"]) & (records["sys_snr"] > 0)]
        if not good.empty:
            return good.sort_values("sys_snr", ascending=False).iloc[0]
        print(f"{name}: no positive systematic SNR; selecting nearest maximum instead")

    good = records.dropna(subset=["phase"])
    return None if good.empty else good.loc[good["phase"].abs().idxmin()]


# --------------------------------------------------
# Load and clean the original ZTF light curve
# --------------------------------------------------
def load_photometry(name):
    file = data / "lightcurves" / f"{name}_LC.csv"
    lc = pd.read_csv(file, sep=r"\s+", comment="#")
    required = {"mjd", "filter", "flux", "flux_err", "ZP"}
    if required - set(lc.columns):
        raise ValueError(f"{file.name} missing columns: {sorted(required - set(lc.columns))}")

    for col in ("mjd", "flux", "flux_err", "ZP"):
        lc[col] = pd.to_numeric(lc[col], errors="coerce")
    lc["filter"] = lc["filter"].astype("string").str.strip().str.lower()

    valid = (lc["filter"].isin(bands) & np.isfinite(lc["mjd"])
             & np.isfinite(lc["flux"]) & np.isfinite(lc["flux_err"])
             & (lc["flux_err"] > 0) & np.isfinite(lc["ZP"]))
    lc = lc.loc[valid].copy()

    if good_flags_only:
        if "flag" not in lc.columns:
            raise ValueError("DR3 light curve does not have a flag column")
        flags = pd.to_numeric(lc["flag"], errors="coerce")
        valid_flags = flags.notna() & (flags >= 0) & (flags % 1 == 0)
        lc = lc.loc[valid_flags].copy()
        flags = flags.loc[valid_flags].astype("int64")
        lc = lc.loc[(flags & 31) == 0].copy()

    if lc.empty:
        raise ValueError(f"{name}: no usable photometry")

    # Check released magnitudes before rescaling the fluxes.
    if "mag" in lc.columns:
        reported = pd.to_numeric(lc["mag"], errors="coerce")
        check = reported.between(10, 30) & (lc["flux"] > 0)
        if check.any():
            predicted = lc.loc[check, "ZP"] - 2.5 * np.log10(lc.loc[check, "flux"])
            difference = np.median(np.abs(predicted - reported.loc[check]))
            print(f"Median released/calculated mag difference: {difference:.3f} mag")

    # Convert flux and uncertainty to a common zero point.
    scale = 10 ** (0.4 * (reference_zp - lc["ZP"]))
    lc["flux"] *= scale
    lc["flux_err"] *= scale
    return lc


# --------------------------------------------------
# Inverse-variance nightly binning and 5-sigma limits
# --------------------------------------------------
def nightly_bin(lc, z, t0):
    lc = lc.copy()
    lc["night"] = np.floor(lc["mjd"]).astype("int64")
    lc["weight"] = 1.0 / lc["flux_err"] ** 2
    lc["weighted_flux"] = lc["weight"] * lc["flux"]
    lc["weighted_mjd"] = lc["weight"] * lc["mjd"]

    nightly = lc.groupby(["filter", "night"], observed=True).agg(
        weight=("weight", "sum"),
        weighted_flux=("weighted_flux", "sum"),
        weighted_mjd=("weighted_mjd", "sum"),
        n_observations=("mjd", "size")
    ).reset_index()

    nightly["flux"] = nightly["weighted_flux"] / nightly["weight"]
    nightly["flux_err"] = np.sqrt(1.0 / nightly["weight"])
    nightly["mjd"] = nightly["weighted_mjd"] / nightly["weight"]
    nightly["phase"] = (nightly["mjd"] - t0) / (1 + z)
    nightly["snr"] = nightly["flux"] / nightly["flux_err"]
    nightly["is_detection"] = nightly["snr"] >= snr_threshold

    nightly["mag"] = np.nan
    nightly["mag_err"] = np.nan
    detected = nightly["is_detection"] & (nightly["flux"] > 0)
    nightly.loc[detected, "mag"] = reference_zp - 2.5 * np.log10(nightly.loc[detected, "flux"])
    nightly.loc[detected, "mag_err"] = (2.5 / np.log(10) * nightly.loc[detected, "flux_err"]
                                       / nightly.loc[detected, "flux"])
    # A limit measures sensitivity, not the supernova's magnitude.
    nightly["mag_limit"] = reference_zp - 2.5 * np.log10(snr_threshold * nightly["flux_err"])

    # Within-night scatter diagnostic (does not alter the binned flux).
    means = nightly[["filter", "night", "flux"]].rename(columns={"flux": "night_flux"})
    residuals = lc.merge(means, on=["filter", "night"], validate="many_to_one")
    residuals["chi2_term"] = ((residuals["flux"] - residuals["night_flux"])
                              / residuals["flux_err"]) ** 2
    chi2 = residuals.groupby(["filter", "night"], observed=True)["chi2_term"].sum()
    nightly = nightly.merge(chi2.rename("chi2").reset_index(), on=["filter", "night"])
    nightly["chi2_reduced"] = np.where(
        nightly["n_observations"] > 1,
        nightly["chi2"] / (nightly["n_observations"] - 1).clip(lower=1),
        np.nan
    )
    return nightly


# --------------------------------------------------
# Plot nightly-binned light curve
# --------------------------------------------------
def plot_lightcurve(name, nightly, selected):
    view = nightly.loc[nightly["phase"].between(*phase_limits)].copy()
    suspect = view.loc[~view["is_detection"]].sort_values("mag_limit")
    columns = ["filter", "phase", "flux", "flux_err", "snr", "mag_limit",
               "n_observations", "chi2_reduced"]
    print("\nShallowest 5-sigma limits:")
    print(suspect[columns].head(10).round(3).to_string(index=False))
    print(f"Nightly bins (all phases): {len(nightly)}")
    print(f"Detections in displayed range: {int(view['is_detection'].sum())}")
    print(f"Low-SNR measurements in displayed range: {int((~view['is_detection']).sum())}")
    multi = nightly.loc[nightly["n_observations"] > 1]
    if not multi.empty:
        n_large = (multi["chi2_reduced"] > 3).sum()
        print(f"Multi-observation nightly bins: {len(multi)}; with reduced chi-squared > 3: {int(n_large)}")

    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    limits_plotted = 0

    for band, (label, colour, marker) in bands.items():
        sample = view.loc[view["filter"] == band]
        detections = sample.loc[sample["is_detection"]]
        limits = sample.loc[~sample["is_detection"]]

        if not detections.empty:
            ax.errorbar(detections["phase"], detections["mag"], yerr=detections["mag_err"],
                        fmt=marker, ms=4, color=colour, lw=0.8, alpha=0.85,
                        linestyle="none", label=f"ZTF {label}")

        if limit_plot_mode == "all":
            shown = limits
        elif limit_plot_mode == "deepest" and not limits.empty:
            shown = limits.loc[[limits["mag_limit"].idxmax()]]
        else:
            shown = limits.iloc[:0]

        if not shown.empty:
            ax.scatter(shown["phase"], shown["mag_limit"], marker="v", s=43,
                       facecolors="none", edgecolors=colour, linewidths=1.2,
                       alpha=0.85, zorder=3)
            limits_plotted += len(shown)

        print(f"  {label}: {len(detections)} detections, {len(limits)} low-SNR measurements, "
              f"{len(shown)} limits plotted")

    ax.axvline(0, color="0.5", ls="--", lw=1, label="SALT2 maximum")
    if selected is not None and np.isfinite(selected["phase"]):
        ax.axvline(selected["phase"], color="#70439A", ls=":", lw=1.2,
                   label=f"Spectrum ({selected['phase']:+.1f} d)")
    if limits_plotted:
        ax.scatter([], [], marker="v", s=43, facecolors="none", edgecolors="0.4",
                   label=f"{snr_threshold:g}σ sensitivity limit")

    ax.set(xlabel="Rest-frame phase (days)", ylabel="Apparent magnitude (mag)",
           title=f"{name} - nightly-binned ZTF light curve")
    ax.set_xlim(phase_limits)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.12)
    fig.savefig(figures / f"{name}_lightcurve.png", dpi=300)
    fig.savefig(figures / f"{name}_lightcurve.pdf")


# --------------------------------------------------
# Load filter responses and plot selected spectrum
# --------------------------------------------------
def load_filter_response(file):
    response = pd.read_csv(file, sep=r"[\s,]+", engine="python", comment="#",
                           header=None, usecols=[0, 1],
                           names=["wavelength", "transmission"])
    response = response.apply(pd.to_numeric, errors="coerce").dropna()
    response = response.loc[np.isfinite(response["wavelength"])
                            & np.isfinite(response["transmission"])]
    response = response.sort_values("wavelength")
    if response.empty or response["transmission"].max() <= 0:
        raise ValueError(f"No usable filter transmission in {file}")
    response["transmission"] /= response["transmission"].max()
    return response


def plot_spectrum(name, z, selected):
    file = data / "spectra" / "standardised" / str(selected["spec_name"])
    spectrum = pd.read_csv(file, sep=r"\s+", comment="#", header=None,
                           usecols=[0, 1], names=["wavelength", "flux"])
    spectrum = spectrum.apply(pd.to_numeric, errors="coerce").dropna()
    spectrum = spectrum.sort_values("wavelength")
    if spectrum.empty:
        raise ValueError(f"No usable spectral rows in {file.name}")

    wave = spectrum["wavelength"].to_numpy()
    flux = spectrum["flux"].to_numpy()
    if input_wavelength_frame == "observed":
        wave = wave / (1 + z)

    fig, ax = plt.subplots(figsize=(9, 5.1), layout="constrained")
    ax.plot(wave, flux, lw=1, color="#354A63", label="Observed spectrum")

    if show_filter_responses:
        right = ax.twinx()
        for label, colour, _ in bands.values():
            response_file = project / "filter_responses" / f"ZTF_{label}.dat"
            if not response_file.is_file():
                raise FileNotFoundError(f"Missing filter response: {response_file}")
            response = load_filter_response(response_file)
            # Match the rest-frame axis used for the spectrum.
            response_wave = response["wavelength"].to_numpy() / (1 + z)
            right.plot(response_wave, response["transmission"], color=colour,
                       lw=1.5, alpha=0.8, label=f"ZTF {label}")
        right.set_ylim(0, 1.05)
        right.set_ylabel("Relative filter transmission")
        right.legend(loc="upper right", frameon=False, fontsize=9)

    if wavelength_limits is None:
        ax.set_xlim(wave.min(), wave.max())
    else:
        ax.set_xlim(wavelength_limits)
    ax.set(xlabel="Rest-frame wavelength (Å)", ylabel="Released spectral flux (native units)",
           title=f"{name} - {selected['instrument']}, {selected['phase']:+.1f} d")
    fig.savefig(figures / f"{name}_spectrum.png", dpi=300)
    fig.savefig(figures / f"{name}_spectrum.pdf")

    print(f"Selected spectrum: {selected['spec_name']}")
    print(f"  Rest-frame phase: {selected['phase']:+.2f} d")
    print(f"  Systematic SNR: {selected['sys_snr']:.2f}")
    print(f"  Wavelength plotted: {wave.min():.0f}-{wave.max():.0f} Å")


# --------------------------------------------------
# Make plots and save nightly tables
# --------------------------------------------------
for name in sn_names:
    if name not in sn_catalogue.index:
        print(f"{name}: not found in DR3 catalogue")
        continue

    sn = sn_catalogue.loc[name]
    z, t0 = float(sn["z"]), float(sn["t0"])
    if not np.isfinite(z) or not np.isfinite(t0) or z <= -1:
        print(f"{name}: invalid SALT2 maximum or redshift")
        continue

    available = spec_catalogue.loc[spec_catalogue["sn_name"] == name].copy()
    selected = choose_spectrum(name, available)
    print(f"\n{name} | z={z:.5f} | SALT2 maximum MJD={t0:.3f}")
    print(f"Available spectra: {len(available)}")
    if not available.empty:
        columns = ["spec_name", "phase", "instrument", "sys_snr"]
        print(available[columns].sort_values("phase").round(2).to_string(index=False))

    lc = load_photometry(name)
    nightly = nightly_bin(lc, z, t0)
    nightly.to_csv(results / f"{name}_nightly.csv", index=False)
    plot_lightcurve(name, nightly, selected)
    if selected is not None:
        plot_spectrum(name, z, selected)

plt.show()
