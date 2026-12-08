"""Match ZTF DR3 spectra to the GP photometry using SNooPy.

Run from the project root:
    python current/snoopy_mangle_dr3.py --check-install
    python current/snoopy_mangle_dr3.py --max-spectra 5
    python current/snoopy_mangle_dr3.py

The original two-column calibrated spectra are preserved in the usual spectra/
folder. Additional four-column RIDDLER-ready spectra are written to
spectra_riddler/; the output contains wavelength, calibrated flux, calibrated
flux error (DR3 original fourth column), and unit weight.
"""
from pathlib import Path
import argparse
import json
import io
from contextlib import redirect_stdout

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from snpy.filters import fset
from snpy.mangle_spectrum import mangle_spectrum2


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "results/riddler/spectral_mangling_explicit_padding"
BANDS = ("g", "r", "i")
MIN_COVERAGE = 0.98
MAX_SPECTRAL_GAP = 180.0        # Angstrom
MAX_MAG_RESIDUAL = 0.05         # mag
MAX_SHAPE_CHANGE = 2.5

# The standardized DR3 ASCII spectra contain: wavelength, flux, two error
# estimates. Based on the current dataset inspection, the 4th column is
# consistently populated, while the 3rd may contain the -99 sentinel.
# Confirm the archive's exact error definitions before scientific inference.
DR3_STAT_ERR_COL = 2      # Zero-based index, original column 3
DR3_COMMON_ERR_COL = 3    # Zero-based index, original column 4
INITIAL_WEIGHT = 1.0     # Uniform weighting; masks to be defined separately


def ab_reference(wave):
    """3631 Jy converted from f_nu to f_lambda in cgs per Angstrom."""
    return 3631e-23 * 2.99792458e18 / wave**2


def ab_mag(wave, flux, band):
    """AB synthetic magnitude with controlled zero padding."""
    filt = fset[band]

    if coverage(wave, band) < MIN_COVERAGE:
        return np.nan

    value = filt.synth_mag(
        wave, flux, z=0, zeropad=0
    )

    # Allow padding only when strict integration fails.
    if not np.isfinite(value):
        value = filt.synth_mag(
            wave, flux, z=0, zeropad=1
        )

    # Use a complete AB reference spectrum.
    ref_wave = np.linspace(3000., 11000., 8001)

    zero = filt.synth_mag(
        ref_wave,
        ab_reference(ref_wave),
        z=0,
        zeropad=0
    )

    return float(value - zero)


def check_filters():
    """Check the ZTF filters against the AB reference spectrum."""
    wave = np.linspace(3000.0, 11000.0, 8001)
    ref = ab_reference(wave)
    offsets = {}
    for band in BANDS:
        name = f"ztf_{band}"
        filt = fset[name]
        offset = float(filt.synth_mag(wave, ref, z=0, zeropad=0))
        faint = float(filt.synth_mag(wave, ref * 1e-8, z=0, zeropad=0))
        if not np.isfinite(offset) or not np.isclose(faint - offset, 20.0, atol=0.01):
            raise ValueError(f"AB reference check failed for {name}")
        offsets[name] = offset
        print(f"{name}: native minus AB = {offset:+.4f} mag")
    print("ZTF filter checks passed")
    return offsets


def load_sample():
    results = PROJECT / "results"
    gp = pd.read_csv(results / "riddler/gp_photometry/gp_at_spectral_epochs_wide.csv")
    cat = pd.read_csv(results / "spectrum_catalogue.csv")
    keys = ["sn_name", "spec_name"]
    if gp.duplicated(keys).any() or cat.duplicated(keys).any():
        raise ValueError("Duplicate SN/spectrum pairs in a catalogue")
    rows = gp.merge(cat[keys + ["spec_file"]], on=keys, how="left", validate="one_to_one")
    ready = rows["ready_for_mangling"].astype(str).str.lower().eq("true")
    print(f"GP-suitable spectra: {ready.sum()}/{len(rows)}")
    return rows[ready].reset_index(drop=True)


def load_spectrum(row):
    """Load DR3 spectrum, retaining both original uncertainty columns.

    Column 3 may contain -99 for missing statistical uncertainties.
   Column 4 is used provisionally because it is consistently available.
    Exactly the same sorting and wavelength de-duplication as before are used.
    """
    file = Path(str(row["spec_file"]))
    if not file.is_file():
        file = PROJECT / "data/dr3_kris/spectra/standardised" / str(row["spec_name"])
    if not file.is_file():
        raise FileNotFoundError(file)
    data = np.loadtxt(file, comments="#", ndmin=2)
    if data.shape[1] <= DR3_COMMON_ERR_COL:
        raise ValueError("Expected 4 DR3 columns: wavelength, flux, errors 1 and 2")
    data = data[np.isfinite(data[:, :2]).all(axis=1) & (data[:, 0] > 0)]
    data = data[np.argsort(data[:, 0])]
    data = data[np.r_[True, np.diff(data[:, 0]) > 0]]
    if len(data) < 30:
        raise ValueError("Too few valid spectral samples")
    return (data[:, 0].copy(), data[:, 1].copy(),
            data[:, DR3_STAT_ERR_COL].copy(),
            data[:, DR3_COMMON_ERR_COL].copy())


def calibrated_uncertainty(wave, flux, corrected, original_error):
    """Propagate DR3 column-4 errors through the multiplicative calibration.

    SNooPy returns the calibrated flux rather than a separate correction
    function. Recover the positive multiplicative correction wherever the
    original flux is not too close to zero; interpolate its smooth values at
    near-zero flux pixels to avoid dividing by noise/zero crossings.

    This propagates the original diagonal error *conditional on the fitted
    calibration curve*. The calibration curve's own uncertainty/correlations
    require further study and are not included here.
    """
    if not (wave.shape == flux.shape == corrected.shape == original_error.shape):
        raise ValueError("Flux and uncertainty arrays have different shapes")
    if not np.all(np.isfinite(original_error) & (original_error > 0)):
        raise ValueError("Missing/non-positive DR3 fourth-column uncertainties")

    scale = float(np.percentile(np.abs(flux), 90))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot recover the calibration curve from zero flux")
    useful = np.isfinite(flux) & np.isfinite(corrected) & (np.abs(flux) > 0.01 * scale)
    measured_factor = np.divide(corrected, flux,
                                out=np.full_like(flux, np.nan), where=useful)
    reliable = useful & np.isfinite(measured_factor) & (measured_factor > 0)
    if reliable.sum() < 3 or not np.all(reliable[useful]):
        raise ValueError("Cannot recover a positive multiplicative correction")

    # Preserve the exact factor at useful pixels. Only interpolate across
    # near-zero-flux locations, where direct division becomes unstable.
    factor = np.interp(wave, wave[reliable], measured_factor[reliable])
    if not np.all(np.isfinite(factor) & (factor > 0)):
        raise ValueError("Invalid calibrated uncertainty scaling")
    new_error = factor * original_error
    if not np.all(np.isfinite(new_error) & (new_error > 0)):
        raise ValueError("Invalid calibrated flux uncertainty")
    return new_error, factor


def coverage(wave, band):
    """Fraction of a filter's AB response within the spectrum."""
    filt = fset[band]
    fw = np.asarray(filt.wave, dtype=float)
    tr = np.asarray(filt.resp, dtype=float)
    good = np.isfinite(fw) & np.isfinite(tr) & (fw > 0) & (tr >= 0)
    fw, tr = fw[good], tr[good]
    if len(fw) < 2:
        return 0.0
    weights = tr / fw
    total = np.trapezoid(weights, fw)
    if total <= 0:
        return 0.0
    inside = (fw >= wave.min()) & (fw <= wave.max())
    return float(np.trapezoid(np.where(inside, weights, 0), fw) / total)


def usable_bands(row, wave):
    names, mags, errors = [], [], []
    for band in BANDS:
        if str(row[f"{band}_use_for_mangling"]).lower() != "true":
            continue
        name = f"ztf_{band}"
        mag = float(row[f"{band}_gp_mag_zp30"])
        err = float(row[f"{band}_gp_mag_err"])
        fw = np.asarray(fset[name].wave, dtype=float)
        points = wave[(wave >= fw.min()) & (wave <= fw.max())]
        good_gap = len(points) >= 3 and np.diff(points).max() <= MAX_SPECTRAL_GAP
        if (np.isfinite(mag) and np.isfinite(err) and err > 0 and
                coverage(wave, name) >= MIN_COVERAGE and good_gap):
            names.append(name)
            mags.append(mag)
            errors.append(err)
    return names, np.asarray(mags), np.asarray(errors)


def mangled_flux(result, wave, bands, target):
    """Find the spectral flux array in the SNooPy result."""
    items = result if isinstance(result, (tuple, list)) else (result,)
    candidates = []
    for item in items:
        try:
            flux = np.asarray(item, dtype=float).squeeze()
            if flux.shape != wave.shape or not np.isfinite(flux).all():
                continue
            if np.array_equal(flux, wave):
                continue
            mags = np.array([ab_mag(wave, flux, b) for b in bands])
            colour_error = np.max(np.abs(np.diff(mags - target)))
            if np.isfinite(colour_error):
                candidates.append((colour_error, flux))
        except (ValueError, TypeError, FloatingPointError):
            continue
    if not candidates:
        raise ValueError("SNooPy did not return a valid corrected flux array")
    error, flux = min(candidates, key=lambda item: item[0])
    if error > MAX_MAG_RESIDUAL:
        raise ValueError(f"Colour mismatch after mangling: {error:.3f} mag")
    return flux


def pad_for_mangling(wave, flux, bands):
    """Temporarily extend to the selected filter boundaries, not saved data."""
    if any(coverage(wave, b) < MIN_COVERAGE for b in bands):
        raise ValueError("Insufficient coverage for temporary padding")
    lo = min(float(np.min(fset[b].wave)) for b in bands) - 102.0
    hi = max(float(np.max(fset[b].wave)) for b in bands) + 102.0
    step = float(np.clip(np.median(np.diff(wave)), 0.5, 10.0))
    left = np.array([], dtype=float)
    right = np.array([], dtype=float)
    if lo < wave[0]:
        left = np.arange(wave[0] - step, lo - step, -step)[::-1]
    if hi > wave[-1]:
        right = np.arange(wave[-1] + step, hi + step, step)
    # Guarantee full filter coverage despite floating-point rounding.
    if lo < wave[0] and (not len(left) or left[0] > lo):
        left = np.r_[lo - step, left]
    if hi > wave[-1] and (not len(right) or right[-1] < hi):
        right = np.r_[right, hi + step]
    work_wave = np.r_[left, wave, right]
    work_flux = np.r_[np.zeros(len(left)), flux, np.zeros(len(right))]
    original = slice(len(left), len(left) + len(wave))
    return work_wave, work_flux, original


def calibrate(wave, flux, bands, gp_mags, offsets):
    native_mags = gp_mags + np.array([offsets[b] for b in bands])
    work_wave, work_flux, original = pad_for_mangling(wave, flux, bands)
    result = mangle_spectrum2(work_wave, work_flux, bands, native_mags,
                              method="spline", z=0, normfilter=None, verbose=0)
    shape_flux = mangled_flux(result, work_wave, bands, gp_mags)[original]

    # Match the absolute AB brightness using the first filter.
    shape_mags = np.array([ab_mag(wave, shape_flux, b) for b in bands])
    factor = 10 ** (0.4 * (shape_mags[0] - gp_mags[0]))
    corrected = shape_flux * factor
    final_mags = np.array([ab_mag(wave, corrected, b) for b in bands])
    residuals = final_mags - gp_mags
    if not np.isfinite(residuals).all() or np.max(np.abs(residuals)) > MAX_MAG_RESIDUAL:
        raise ValueError("Post-mangling magnitude residual is too large")

    # Compare only wavelengths with sufficient original flux.
    mask = np.abs(flux) > 0.01 * np.percentile(np.abs(flux), 90)
    ratio = np.divide(shape_flux, flux, out=np.full_like(flux, np.nan), where=mask)
    positive = np.isfinite(ratio) & (ratio > 0)
    if positive.sum() < 2 or not np.all(positive[mask]):
        raise ValueError("Invalid continuum correction")
    shape_range = ratio[positive].max() / ratio[positive].min()
    if not np.isfinite(shape_range) or shape_range > MAX_SHAPE_CHANGE:
        raise ValueError(f"Large colour correction: factor range {shape_range:.2f}")
    return corrected, final_mags, residuals, float(shape_range)


def plot_fit(wave, original, corrected, bands, before, after, target, name, file):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.5),
                                  gridspec_kw={"height_ratios": [3, 1]},
                                  layout="constrained")
    old_scale = np.percentile(np.abs(original), 90)
    new_scale = np.percentile(np.abs(corrected), 90)
    ax.plot(wave, original / old_scale, color="0.6", lw=1, label="Original")
    ax.plot(wave, corrected / new_scale, color="tab:blue", lw=1, label="Mangled")
    ax.set(title=name, xlabel="Observed wavelength (Å)", ylabel="Normalised flux")
    ax.legend(frameon=False)
    x = np.arange(len(bands))
    ax2.plot(x, before - target, "o", color="0.6", label="Before")
    ax2.plot(x, after - target, "s", color="tab:blue", label="After")
    ax2.axhline(0, color="0.5", ls="--", lw=1)
    ax2.set(xticks=x, xticklabels=bands, xlabel="ZTF filter",
            ylabel="Synthetic − GP (mag)")
    ax2.legend(frameon=False)
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=250)
    plt.close(fig)


def run(args):
    offsets = check_filters()
    if args.check_install:
        return
    sample = load_sample()
    if args.sn:
        sample = sample[sample["sn_name"] == args.sn]
    if args.max_spectra is not None:
        sample = sample.head(args.max_spectra)
    if sample.empty:
        raise ValueError("No spectra selected")

    out = OUTPUT
    if args.sn:
        out = OUTPUT / "tests" / args.sn
    elif args.max_spectra is not None:
        out = OUTPUT / "tests" / f"first_{args.max_spectra}_spectra"
    out.mkdir(parents=True, exist_ok=True)
    summary, photometry = [], []
    plotted = 0
    for number, row in enumerate(sample.to_dict("records"), 1):
        name, spec = str(row["sn_name"]), str(row["spec_name"])
        record = {"sn_name": name, "spec_name": spec, "status": "", "bands": "",
                  "max_residual_mag": np.nan, "shape_range": np.nan, "output_file": "",
                  "riddler_output_file": "", "stat_error_valid_fraction": np.nan,
                  "median_stat_to_common_error": np.nan, "median_common_fractional_error": np.nan,
                  "padded_bands": "", "snoopy_messages": ""}
        try:
            wave, flux, stat_error, common_error = load_spectrum(row)
            bands, mags, errors = usable_bands(row, wave)
            record["bands"] = ",".join(bands)
            if len(bands) < 2:
                raise ValueError("Fewer than 2 usable bands with spectral coverage")
            before = np.array([ab_mag(wave, flux, b) for b in bands])
            # Drop invalid filters, not the entire spectrum.
            valid = np.isfinite(before)
            bands = [b for b, v in zip(bands, valid) if v]
            mags = mags[valid]
            errors = errors[valid]
            before = before[valid]
            record["bands"] = ",".join(bands)

            if len(bands) < 2:
                raise ValueError("Fewer than 2 valid synthetic magnitudes")

            record["padded_bands"] = ",".join(
                b for b in bands if wave[0] > np.min(fset[b].wave)
                or wave[-1] < np.max(fset[b].wave)
            )
            messages = io.StringIO()
            try:
                with redirect_stdout(messages):
                    corrected, after, residuals, shape_range = calibrate(
                        wave, flux, bands, mags, offsets)
            finally:
                record["snoopy_messages"] = messages.getvalue().strip()
            # Propagate the fitted wavelength-dependent calibration to the
            # original flux uncertainties. Retain the two-column spectra
            # for compatibility with the existing analysis pipeline.
            calibrated_error, correction = calibrated_uncertainty(
                wave, flux, corrected, common_error
            )
            weights = np.full_like(wave, INITIAL_WEIGHT, dtype=float)
            if not np.all(np.isfinite(corrected) & np.isfinite(weights)):
                raise ValueError("Non-finite calibrated flux or weights")

            stat_valid = np.isfinite(stat_error) & (stat_error > 0)
            record["stat_error_valid_fraction"] = float(stat_valid.mean())
            if stat_valid.any():
                record["median_stat_to_common_error"] = float(
                    np.median(stat_error[stat_valid] / common_error[stat_valid])
                )
            useful_flux = np.abs(corrected) > 0.01 * np.percentile(np.abs(corrected), 90)
            if useful_flux.any():
                record["median_common_fractional_error"] = float(
                    np.median(calibrated_error[useful_flux] / np.abs(corrected[useful_flux]))
                )

            file = out / "spectra" / name / Path(spec).name
            riddler_file = out / "spectra_riddler" / name / Path(spec).name
            file.parent.mkdir(parents=True, exist_ok=True)
            riddler_file.parent.mkdir(parents=True, exist_ok=True)

            # Four-column output. Observed wavelengths, not de-redshifted.
            # Uniform weight=1 is a provisional policy; no masking yet.
            np.savetxt(
                riddler_file,
                np.column_stack([wave, corrected, calibrated_error, weights]),
                fmt="%.10e",
                header=("wavelength_observed_A  f_lambda_AB_calibrated_erg_s^-1_cm^-2_A^-1 "
                        "flux_error_DR3_col4_propagated_same_units  weight_uniform")
            )
            # Preserve existing two-column spectra byte-for-byte. For a fresh
            # working directory, create the legacy file for downstream code.
            if not file.exists():
                np.savetxt(file, np.column_stack([wave, corrected]), fmt="%.10e",
                           header="wavelength_observed_A f_lambda_AB_calibrated_erg_s^-1_cm^-2_A^-1")
            for band, mag, err, orig, final in zip(bands, mags, errors, before, after):
                photometry.append({"sn_name": name, "spec_name": spec, "filter": band,
                                   "gp_mag": mag, "gp_mag_err": err,
                                   "before_mag": orig, "after_mag": final})
            record.update(status="ok", max_residual_mag=float(np.abs(residuals).max()),
                          shape_range=shape_range, output_file=str(file),
                          riddler_output_file=str(riddler_file))
            if plotted < args.plot_first:
                try:
                    plot_fit(wave, flux, corrected, bands, before, after, mags,
                             f"{name} — {spec}",
                             out / "figures" / f"{Path(spec).stem}_mangling.png")
                    plotted += 1
                except Exception as exc:
                    print(f"Plot warning for {spec}: {exc}")
        except Exception as exc:
            record["status"] = f"review: {type(exc).__name__}: {exc}"
        summary.append(record)
        if number % 25 == 0 or number == len(sample):
            accepted = sum(item["status"] == "ok" for item in summary)
            print(f"Processed {number}/{len(sample)} spectra; accepted: {accepted}")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out / "mangling_summary.csv", index=False)
    pd.DataFrame(photometry, columns=["sn_name", "spec_name", "filter", "gp_mag",
                                      "gp_mag_err", "before_mag", "after_mag"]).to_csv(
        out / "mangling_photometry.csv", index=False)
    (out / "settings.json").write_text(json.dumps({
        "method": "SNooPy mangle_spectrum2 (spline)",
        "overwrite_existing_two_column": False,
        "overwrite_existing_four_column": True,
        "temporary_padding": "zero flux to selected filter boundaries; save original wavelengths only",
        "minimum_valid_filters": 2,
        "filters": [f"ztf_{b}" for b in BANDS],
        "min_filter_coverage": MIN_COVERAGE,
        "max_wavelength_gap_A": MAX_SPECTRAL_GAP,
        "max_mag_residual": MAX_MAG_RESIDUAL,
        "max_shape_change": MAX_SHAPE_CHANGE,
        "native_minus_ab_offsets": offsets,
        "saved_columns": ["wavelength_observed_A", "flux_lambda_observed_cgs_per_A"],
        "riddler_saved_columns": [
            "wavelength_observed_A", "flux_lambda_observed_cgs_per_A",
            "flux_error_lambda_observed_cgs_per_A", "wavelength_weight"
        ],
        "riddler_spectra_subfolder": "spectra_riddler",
        "original_DR3_stat_uncertainty_column": 3,
        "original_DR3_selected_uncertainty_column": 4,
        "initial_wavelength_weight": INITIAL_WEIGHT,
        "uncertainty_method": "original fourth-column uncertainty times positive wavelength-dependent mangling and normalization factor",
        "uncertainty_caveats": [
            "Exact DR3 statistical/systematic error definitions should be verified",
            "Uncertainty of SNooPy mangling curve and GP calibration is not included",
            "No Milky Way or host extinction correction",
            "No correlated-noise covariance or telluric masking in these inputs"
        ]
    }, indent=2))
    accepted = summary_df[summary_df["status"] == "ok"]
    counts = accepted.groupby("sn_name")["spec_name"].nunique()
    print("\nFINAL MANGLING RESULTS")
    print(summary_df["status"].value_counts().to_string())
    print("\nGrouped rejection reasons:")
    print(summary_df["status"].str.replace(
        r"(Colour mismatch after mangling:|Large colour correction: factor range).*",
        r"\1", regex=True).value_counts().to_string())
    anchor_warning = summary_df["snoopy_messages"].str.contains(
        "does not cover anchor", case=False, na=False)
    print(f"Anchor warnings: {anchor_warning.sum()}; accepted with warning: "
          f"{(anchor_warning & summary_df['status'].eq('ok')).sum()}")
    print(f"\nAccepted spectra: {len(accepted)}/{len(summary_df)}")
    print(f"Unique supernovae: {len(counts)}")
    print(f"Four-column RIDDLER spectra: {accepted['riddler_output_file'].ne('').sum()}")
    if len(accepted):
        print(f"Spectra with at least one valid statistical-error pixel: "
              f"{(accepted['stat_error_valid_fraction'] > 0).sum()}/{len(accepted)}")
    print("Weights: 1 for every retained pixel (no wavelength masks yet)")
    print(f"SNe with >=2 spectra: {(counts >= 2).sum()}")
    print(f"SNe with >=3 spectra: {(counts >= 3).sum()}")
    print(f"Saved results to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-install", action="store_true")
    parser.add_argument("--sn")
    parser.add_argument("--max-spectra", type=int)
    parser.add_argument("--plot-first", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true",
                        help="Compatibility flag; overwriting is now the default.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()