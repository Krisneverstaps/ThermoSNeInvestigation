"""Calibrate DR3 spectra against GP g/r photometry; retain i as a diagnostic."""
from pathlib import Path
import argparse
import io
import json
import shutil
import tempfile
from contextlib import redirect_stdout

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from snpy.filters import fset
from snpy.mangle_spectrum import mangle_spectrum2

PROJECT = Path(__file__).resolve().parents[1]
GP_INPUT = PROJECT / "results/riddler/gp_photometry_final"
OUTPUT = PROJECT / "results/riddler/spectral_mangling_final"
BANDS = ("g", "r")
TIERS = ("gold", "silver", "bronze")
MIN_SEPARATION = {"gold": 3, "silver": 2, "bronze": 1}
MIN_COVERAGE = 0.98
MAX_SPECTRAL_GAP = 180.0
MAX_MAG_RESIDUAL = 0.05
MAX_SHAPE_CHANGE = 2.5
DR3_STAT_ERR_COL, DR3_COMMON_ERR_COL = 2, 3
INITIAL_WEIGHT = 1.0
KEYS = ["sn_name", "spec_name"]
METADATA = KEYS + ["spec_mjd", "phase", "z", "t0", "instrument", "sys_snr",
                   "classification", "candidate_tier"]
PHOT_COLUMNS = KEYS + ["filter", "gp_mag", "gp_mag_err", "before_mag",
                       "after_mag", "residual_mag", "classification"]


def ab_reference(wave):
    # AB reference: 3631 Jy converted to f_lambda in cgs per Angstrom.
    return 3631e-23 * 2.99792458e18 / wave**2


def ab_mag(wave, flux, band):
    filt = fset[band]
    if coverage(wave, band) < MIN_COVERAGE:
        return np.nan
    value = filt.synth_mag(wave, flux, z=0, zeropad=0)
    if not np.isfinite(value):
        value = filt.synth_mag(wave, flux, z=0, zeropad=1)
    ref_wave = np.linspace(3000., 11000., 8001)
    zero = filt.synth_mag(ref_wave, ab_reference(ref_wave), z=0, zeropad=0)
    return float(value - zero)


def check_filters():
    wave = np.linspace(3000., 11000., 8001)
    ref = ab_reference(wave)
    offsets = {}
    for band in ("g", "r", "i"):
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


def is_true(value):
    return str(value).strip().lower() == "true"


def load_sample():
    gp = pd.read_csv(GP_INPUT / "gp_at_spectral_epochs_wide.csv")
    cat = pd.read_csv(PROJECT / "results/spectrum_catalogue.csv")
    active = pd.read_csv(PROJECT / "results/selections/spectra_minimum.csv")
    if any(df.duplicated(KEYS).any() for df in (gp, cat, active)):
        raise ValueError("Duplicate SN/spectrum pairs in a catalogue")

    # Require GP results for the current selection, not an older population.
    columns = KEYS + ["classification"]
    for df in (gp, active):
        if df[columns].isna().any().any():
            raise ValueError("Missing spectrum identifiers or classification")
    if not gp[columns].sort_values(KEYS).reset_index(drop=True).equals(
        active[columns].sort_values(KEYS).reset_index(drop=True)
    ):
        raise ValueError("GP sample differs from active selection; rerun photometric_gp.py")

    rows = gp.merge(cat[KEYS + ["spec_file"]], on=KEYS, how="left", validate="one_to_one")
    for tier in TIERS:
        rows[f"eligible_{tier}"] = rows[f"eligible_{tier}"].map(is_true)
    ready = rows["ready_for_mangling"].map(is_true)
    anchors = [f"{b}_{field}" for b in BANDS
               for field in ("use_for_mangling", "eligible_bronze")]
    valid_bands = pd.concat([rows[col].map(is_true) for col in anchors], axis=1).all(axis=1)
    if (ready & ~valid_bands).any():
        raise ValueError("GP selection contains invalid calibration anchors")
    if not ready.equals(rows["eligible_bronze"]):
        raise ValueError("Mangling eligibility differs from bronze selection")
    for higher, lower in zip(TIERS[:-1], TIERS[1:]):
        if (rows[f"eligible_{higher}"] & ~rows[f"eligible_{lower}"]).any():
            raise ValueError(f"{higher} is not a subset of {lower}")
    sample = rows.loc[ready].copy()
    print(f"\nGP-suitable spectra: {len(sample):,}/{len(rows):,}")
    print(f"Unique supernovae: {sample['sn_name'].nunique():,}")
    for tier in TIERS:
        selected = sample.loc[sample[f"eligible_{tier}"]]
        print(f"{tier.capitalize()}: {len(selected):,} spectra, "
              f"{selected['sn_name'].nunique():,} SNe")
    return sample.sort_values(["sn_name", "spec_mjd"]).reset_index(drop=True)


def load_spectrum(row):
    file = Path(str(row["spec_file"]))
    if not file.is_file():
        file = PROJECT / "data/dr3_kris/spectra/standardised" / str(row["spec_name"])
    if not file.is_file():
        raise FileNotFoundError(file)
    data = np.loadtxt(file, comments="#", ndmin=2)
    if data.shape[1] <= DR3_COMMON_ERR_COL:
        raise ValueError("Expected four DR3 spectral columns")
    data = data[np.isfinite(data[:, :2]).all(axis=1) & (data[:, 0] > 0)]
    if len(data) < 30:
        raise ValueError("Too few valid spectral samples")
    data = data[np.argsort(data[:, 0])]
    data = data[np.r_[True, np.diff(data[:, 0]) > 0]]
    if len(data) < 30:
        raise ValueError("Too few unique wavelength samples")
    return tuple(data[:, col].copy() for col in (0, 1, DR3_STAT_ERR_COL, DR3_COMMON_ERR_COL))


def calibrated_uncertainty(wave, flux, corrected, original_error):
    if not (wave.shape == flux.shape == corrected.shape == original_error.shape):
        raise ValueError("Flux and uncertainty arrays have different shapes")
    if not np.all(np.isfinite(original_error) & (original_error > 0)):
        raise ValueError("Missing/non-positive DR3 fourth-column uncertainties")
    scale = float(np.percentile(np.abs(flux), 90))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot recover the calibration curve from zero flux")
    useful = np.isfinite(flux) & np.isfinite(corrected) & (np.abs(flux) > 0.01 * scale)
    measured = np.divide(corrected, flux, out=np.full_like(flux, np.nan), where=useful)
    reliable = useful & np.isfinite(measured) & (measured > 0)
    if reliable.sum() < 3 or not np.all(reliable[useful]):
        raise ValueError("Cannot recover a positive multiplicative correction")
    # Recover the correction across near-zero pixels without dividing by zero.
    factor = np.interp(wave, wave[reliable], measured[reliable])
    if not np.all(np.isfinite(factor) & (factor > 0)):
        raise ValueError("Invalid calibrated uncertainty scaling")
    error = factor * original_error
    if not np.all(np.isfinite(error) & (error > 0)):
        raise ValueError("Invalid calibrated flux uncertainty")
    return error, factor


def coverage(wave, band):
    fw = np.asarray(fset[band].wave, dtype=float)
    tr = np.asarray(fset[band].resp, dtype=float)
    good = np.isfinite(fw) & np.isfinite(tr) & (fw > 0) & (tr >= 0)
    fw, tr = fw[good], tr[good]
    if len(fw) < 2:
        return 0.0
    # Photon-counting AB response is weighted by T(lambda)/lambda.
    weights = tr / fw
    total = np.trapezoid(weights, fw)
    if total <= 0:
        return 0.0
    inside = (fw >= wave.min()) & (fw <= wave.max())
    return float(np.trapezoid(np.where(inside, weights, 0), fw) / total)


def filter_coverage(wave, band):
    fw = np.asarray(fset[band].wave, dtype=float)
    points = wave[(wave >= fw.min()) & (wave <= fw.max())]
    return coverage(wave, band), len(points) >= 3 and np.diff(points).max() <= MAX_SPECTRAL_GAP


def usable_bands(row, wave):
    names, mags, errors = [], [], []
    for band in BANDS:
        if not is_true(row[f"{band}_use_for_mangling"]):
            raise ValueError(f"Invalid GP calibration anchor: {band}")
        if not is_true(row[f"{band}_eligible_bronze"]):
            raise ValueError(f"Rejected GP calibration anchor: {band}")
        name = f"ztf_{band}"
        mag, err = float(row[f"{band}_gp_mag_zp30"]), float(row[f"{band}_gp_mag_err"])
        fraction, good_gap = filter_coverage(wave, name)
        if fraction < MIN_COVERAGE:
            raise ValueError(f"Insufficient {band}-band wavelength coverage")
        if not good_gap:
            raise ValueError(f"Insufficient {band}-band wavelength sampling")
        if not np.isfinite(mag) or not np.isfinite(err) or err <= 0:
            raise ValueError(f"Invalid {band}-band GP magnitude or error")
        names.append(name)
        mags.append(mag)
        errors.append(err)
    return names, np.asarray(mags), np.asarray(errors)


def mangled_flux(result, wave, bands, target):
    items = result if isinstance(result, (tuple, list)) else (result,)
    candidates = []
    for item in items:
        try:
            flux = np.asarray(item, dtype=float).squeeze()
            if flux.shape != wave.shape or not np.isfinite(flux).all() or np.array_equal(flux, wave):
                continue
            mags = np.array([ab_mag(wave, flux, b) for b in bands])
            error = np.max(np.abs(np.diff(mags - target)))
            if np.isfinite(error):
                candidates.append((error, flux))
        except (ValueError, TypeError, FloatingPointError):
            continue
    if not candidates:
        raise ValueError("SNooPy did not return a valid corrected flux array")
    error, flux = min(candidates, key=lambda item: item[0])
    if error > MAX_MAG_RESIDUAL:
        raise ValueError(f"Colour mismatch after mangling: {error:.3f} mag")
    return flux


def pad_for_mangling(wave, flux, bands):
    if any(coverage(wave, b) < MIN_COVERAGE for b in bands):
        raise ValueError("Insufficient coverage for temporary padding")
    lo = min(float(np.min(fset[b].wave)) for b in bands) - 102.
    hi = max(float(np.max(fset[b].wave)) for b in bands) + 102.
    step = float(np.clip(np.median(np.diff(wave)), 0.5, 10.0))
    left, right = np.array([], dtype=float), np.array([], dtype=float)
    if lo < wave[0]:
        left = np.arange(wave[0] - step, lo - step, -step)[::-1]
        if not len(left) or left[0] > lo:
            left = np.r_[lo - step, left]
    if hi > wave[-1]:
        right = np.arange(wave[-1] + step, hi + step, step)
        if not len(right) or right[-1] < hi:
            right = np.r_[right, hi + step]
    work_wave = np.r_[left, wave, right]
    work_flux = np.r_[np.zeros(len(left)), flux, np.zeros(len(right))]
    return work_wave, work_flux, slice(len(left), len(left) + len(wave))


def calibrate(wave, flux, bands, gp_mags, offsets):
    native_mags = gp_mags + np.array([offsets[b] for b in bands])
    work_wave, work_flux, original = pad_for_mangling(wave, flux, bands)
    result = mangle_spectrum2(work_wave, work_flux, bands, native_mags,
                              method="spline", z=0, normfilter=None, verbose=0)
    # Fit the colour correction on the padded grid, then remove the padding.
    shape_flux = mangled_flux(result, work_wave, bands, gp_mags)[original]
    shape_mags = np.array([ab_mag(wave, shape_flux, b) for b in bands])
    corrected = shape_flux * 10 ** (0.4 * (shape_mags[0] - gp_mags[0]))
    final_mags = np.array([ab_mag(wave, corrected, b) for b in bands])
    residuals = final_mags - gp_mags
    if not np.isfinite(residuals).all() or np.max(np.abs(residuals)) > MAX_MAG_RESIDUAL:
        raise ValueError("Post-mangling magnitude residual is too large")
    mask = np.abs(flux) > 0.01 * np.percentile(np.abs(flux), 90)
    ratio = np.divide(shape_flux, flux, out=np.full_like(flux, np.nan), where=mask)
    positive = np.isfinite(ratio) & (ratio > 0)
    if positive.sum() < 2 or not np.all(positive[mask]):
        raise ValueError("Invalid continuum correction")
    shape_range = ratio[positive].max() / ratio[positive].min()
    if not np.isfinite(shape_range) or shape_range > MAX_SHAPE_CHANGE:
        raise ValueError(f"Large colour correction: factor range {shape_range:.2f}")
    return corrected, final_mags, residuals, float(shape_range)


def i_band_diagnostic(row, wave, flux, corrected):
    result = dict.fromkeys(["i_coverage", "i_gp_mag", "i_gp_mag_err", "i_before_mag",
                            "i_after_mag", "i_residual_mag"], np.nan)
    result["i_diagnostic_status"] = "not_eligible"
    if not is_true(row.get("i_eligible_bronze", False)):
        return result
    mag, err = float(row["i_gp_mag_zp30"]), float(row["i_gp_mag_err"])
    if not np.isfinite(mag) or not np.isfinite(err) or err <= 0:
        result["i_diagnostic_status"] = "invalid_gp_prediction"
        return result
    fraction, good_gap = filter_coverage(wave, "ztf_i")
    result.update(i_gp_mag=mag, i_gp_mag_err=err, i_coverage=fraction)
    if fraction < MIN_COVERAGE or not good_gap:
        result["i_diagnostic_status"] = "insufficient_spectral_coverage"
        return result
    try:
        before, after = ab_mag(wave, flux, "ztf_i"), ab_mag(wave, corrected, "ztf_i")
        if not np.isfinite([before, after]).all():
            result["i_diagnostic_status"] = "invalid_synthetic_magnitude"
        else:
            result.update(i_diagnostic_status="ok", i_before_mag=before,
                          i_after_mag=after, i_residual_mag=after - mag)
    except Exception as exc:
        result["i_diagnostic_status"] = f"diagnostic_failed: {type(exc).__name__}"
    return result


def plot_fit(wave, original, corrected, bands, before, after, target, name, file):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.5),
                                  gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
    for flux, colour, label in [(original, "0.6", "Original"), (corrected, "tab:blue", "Mangled")]:
        ax.plot(wave, flux / np.percentile(np.abs(flux), 90), color=colour, lw=1, label=label)
    ax.set(title=name, xlabel="Observed wavelength (Å)", ylabel="Normalised flux")
    ax.legend(frameon=False)
    x = np.arange(len(bands))
    ax2.plot(x, before - target, "o", color="0.6", label="Before")
    ax2.plot(x, after - target, "s", color="tab:blue", label="After")
    ax2.axhline(0, color="0.5", ls="--", lw=1)
    ax2.set(xticks=x, xticklabels=bands, xlabel="ZTF calibration filter",
            ylabel="Synthetic − GP (mag)")
    ax2.legend(frameon=False)
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=250)
    plt.close(fig)


def tier_summary(summary):
    rows = []
    for tier in TIERS:
        candidates = summary.loc[summary[f"eligible_{tier}"]]
        accepted = candidates.loc[candidates["status"].eq("ok")]
        epochs = accepted.groupby("sn_name")["phase"].agg(["count", "min", "max"])
        multi = epochs["count"].ge(2) & (epochs["max"] - epochs["min"]).ge(MIN_SEPARATION[tier])
        rows.append({"tier": tier, "candidate_spectra": len(candidates),
                     "accepted_spectra": len(accepted), "accepted_sne": accepted["sn_name"].nunique(),
                     "success_percent": 100 * len(accepted) / len(candidates) if len(candidates) else 0,
                     "minimum_separation_days": MIN_SEPARATION[tier],
                     "potential_multi_epoch_sne": int(multi.sum())})
    return pd.DataFrame(rows)


def process_spectrum(row, offsets, out, destination):
    name, spec = str(row["sn_name"]), str(row["spec_name"])
    record = {key: row[key] for key in METADATA}
    record.update(visual_review_pending=is_true(row["visual_review_pending"]), status="",
                  bands="", output_file="", riddler_output_file="", padded_bands="",
                  snoopy_messages="", i_diagnostic_status="not_calibrated")
    record.update(dict.fromkeys(["g_coverage", "r_coverage", "max_residual_mag", "shape_range",
                                 "stat_error_valid_fraction", "median_stat_to_common_error",
                                 "median_common_fractional_error", "i_coverage", "i_gp_mag",
                                 "i_gp_mag_err", "i_before_mag", "i_after_mag", "i_residual_mag"], np.nan))
    for tier in TIERS:
        for field in ("eligible", "nearby"):
            record[f"{field}_{tier}"] = is_true(row[f"{field}_{tier}"])
        for band in BANDS:
            record[f"{band}_route_{tier}"] = row[f"{band}_route_{tier}"]
    photometry, plot_data = [], None
    try:
        wave, flux, stat_error, common_error = load_spectrum(row)
        for band in BANDS:
            record[f"{band}_coverage"] = coverage(wave, f"ztf_{band}")
        bands, mags, errors = usable_bands(row, wave)
        record["bands"] = ",".join(bands)
        before = np.array([ab_mag(wave, flux, b) for b in bands])
        if not np.isfinite(before).all():
            raise ValueError("Invalid g or r synthetic magnitude")
        record["padded_bands"] = ",".join(b for b in bands if wave[0] > np.min(fset[b].wave)
                                          or wave[-1] < np.max(fset[b].wave))
        messages = io.StringIO()
        try:
            with redirect_stdout(messages):
                corrected, after, residuals, shape_range = calibrate(wave, flux, bands, mags, offsets)
        finally:
            record["snoopy_messages"] = messages.getvalue().strip()
        calibrated_error, _ = calibrated_uncertainty(wave, flux, corrected, common_error)
        if not np.isfinite(corrected).all():
            raise ValueError("Non-finite calibrated flux")
        stat_valid = np.isfinite(stat_error) & (stat_error > 0)
        record["stat_error_valid_fraction"] = float(stat_valid.mean())
        if stat_valid.any():
            record["median_stat_to_common_error"] = float(np.median(stat_error[stat_valid] / common_error[stat_valid]))
        useful = np.abs(corrected) > 0.01 * np.percentile(np.abs(corrected), 90)
        if useful.any():
            record["median_common_fractional_error"] = float(np.median(calibrated_error[useful] / np.abs(corrected[useful])))
        # i-band disagreement is diagnostic only, never a rejection criterion.
        try:
            record.update(i_band_diagnostic(row, wave, flux, corrected))
        except Exception as exc:
            record["i_diagnostic_status"] = f"diagnostic_failed: {type(exc).__name__}"
        file = Path("spectra") / name / Path(spec).name
        riddler_file = Path("spectra_riddler") / name / Path(spec).name
        for relative in (file, riddler_file):
            (out / relative).parent.mkdir(parents=True, exist_ok=True)
        # Save observed wavelengths only, without temporary padding or extinction correction.
        np.savetxt(out / file, np.column_stack([wave, corrected]), fmt="%.10e",
                   header="wavelength_observed_A f_lambda_AB_calibrated_cgs_per_A")
        weights = np.full_like(wave, INITIAL_WEIGHT, dtype=float)
        np.savetxt(out / riddler_file, np.column_stack([wave, corrected, calibrated_error, weights]),
                   fmt="%.10e", header="wavelength_observed_A f_lambda_AB_calibrated_cgs_per_A "
                   "flux_error_DR3_col4_propagated weight_uniform")
        photometry = [{"sn_name": name, "spec_name": spec, "filter": band, "gp_mag": mag,
                       "gp_mag_err": err, "before_mag": orig, "after_mag": final,
                       "residual_mag": final - mag, "classification": row["classification"]}
                      for band, mag, err, orig, final in zip(bands, mags, errors, before, after)]
        record.update(status="ok", max_residual_mag=float(np.abs(residuals).max()),
                      shape_range=shape_range, output_file=str(destination / file),
                      riddler_output_file=str(destination / riddler_file))
        plot_data = (wave, flux, corrected, bands, before, after, mags)
    except Exception as exc:
        record["status"] = f"review: {type(exc).__name__}: {exc}"
    return record, photometry, plot_data


def save_results(out, summary, photometry, offsets):
    summary = pd.DataFrame(summary)
    accepted = summary.loc[summary["status"].eq("ok")]
    rejected = summary.loc[summary["status"].ne("ok")]
    tiers = tier_summary(summary)
    reasons = rejected["status"].str.replace(
        r"(Colour mismatch after mangling:|Large colour correction: factor range).*", r"\1", regex=True
    ).value_counts()
    tables = {"mangling_summary": summary, "mangling_photometry": pd.DataFrame(photometry, columns=PHOT_COLUMNS),
              "tier_summary": tiers, "accepted_spectra": accepted, "rejected_spectra": rejected,
              "rejection_summary": reasons.rename_axis("reason").reset_index(name="count")}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    settings = {
        "gp_input": str(GP_INPUT), "population_classes": sorted(summary["classification"].unique().tolist()),
        "method": "SNooPy mangle_spectrum2 (spline)", "required_filters": ["ztf_g", "ztf_r"],
        "diagnostic_filters": ["ztf_i"], "i_band_used_for_calibration": False,
        "overwrite_existing_two_column": True, "overwrite_existing_four_column": True,
        "temporary_padding": "zero flux to selected filter boundaries; save original wavelengths only",
        "minimum_valid_filters": 2, "min_filter_coverage": MIN_COVERAGE,
        "max_wavelength_gap_A": MAX_SPECTRAL_GAP, "max_mag_residual": MAX_MAG_RESIDUAL,
        "max_shape_change": MAX_SHAPE_CHANGE, "native_minus_ab_offsets": offsets,
        "minimum_rest_frame_separation_days": MIN_SEPARATION,
        "saved_columns": ["wavelength_observed_A", "flux_lambda_observed_cgs_per_A"],
        "riddler_saved_columns": ["wavelength_observed_A", "flux_lambda_observed_cgs_per_A",
                                  "flux_error_lambda_observed_cgs_per_A", "wavelength_weight"],
        "original_DR3_stat_uncertainty_column": 3, "original_DR3_selected_uncertainty_column": 4,
        "initial_wavelength_weight": INITIAL_WEIGHT, "pending_review_is_provisional": True,
        "uncertainty_method": "Original fourth-column uncertainty multiplied by the fitted wavelength-dependent calibration factor",
        "uncertainty_caveats": ["Exact DR3 statistical/systematic error definitions require verification",
                                "GP and mangling calibration uncertainties are not propagated",
                                "No Milky Way or host extinction correction",
                                "No correlated-noise covariance or telluric masking"]
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    counts = accepted.groupby("sn_name")["spec_name"].nunique()
    print(f"\nAccepted spectra: {len(accepted):,}/{len(summary):,}")
    print(f"Unique supernovae: {len(counts):,}")
    print("\nCumulative tier selection")
    print(tiers.round(1).to_string(index=False))
    print("\nGrouped rejection reasons")
    print(reasons.to_string())
    warnings = summary["snoopy_messages"].str.contains("does not cover anchor", case=False, na=False)
    print(f"\nAnchor warnings: {warnings.sum()}")
    print(f"Accepted with anchor warnings: {(warnings & summary['status'].eq('ok')).sum()}")
    for n in (2, 3):
        print(f"SNe with >={n} spectra: {(counts >= n).sum()}")
    print(f"Four-column spectra: {accepted['riddler_output_file'].ne('').sum()}")
    print(f"Spectra with at least one valid statistical-error pixel: "
          f"{accepted['stat_error_valid_fraction'].gt(0).sum()}/{len(accepted)}")
    diagnostic = accepted.loc[accepted["i_diagnostic_status"].eq("ok")]
    print(f"\nIndependent i-band diagnostic: {len(diagnostic)}/{len(accepted)} accepted spectra")
    if len(diagnostic):
        residual = diagnostic["i_residual_mag"].abs()
        print(f"Median absolute residual: {residual.median():.4f} mag")
        print(f"90th percentile: {residual.quantile(0.90):.4f} mag")
        for limit in (0.05, 0.10):
            print(f"Within {limit:.2f} mag: {residual.le(limit).sum()}/{len(residual)}")
    print(f"\nAccepted spectra pending visual review: {accepted['visual_review_pending'].sum()}")
    print("Weights: 1 for every retained pixel")
    return len(accepted)


def run(args):
    offsets = check_filters()
    if args.check_install:
        return
    sample = load_sample()
    if args.sn:
        sample = sample.loc[sample["sn_name"].eq(args.sn)]
    if args.max_spectra is not None:
        sample = sample.head(args.max_spectra)
    if sample.empty:
        raise ValueError("No spectra selected")
    partial = args.sn is not None or args.max_spectra is not None
    destination = OUTPUT
    if partial:
        label = args.sn or f"first_{args.max_spectra}_spectra"
        if args.sn and args.max_spectra is not None:
            label += f"_first_{args.max_spectra}"
        destination = OUTPUT.with_name("spectral_mangling_test") / label
    if destination.exists() and not args.overwrite:
        raise FileExistsError("Results already exist; back up production results and use --overwrite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=".mangling_", dir=destination.parent))
    backup = out.with_name(out.name + "_previous")
    summary, photometry = [], []
    plotted = accepted = 0
    print(f"\nWorking sample: {len(sample):,} spectra")
    print("Classifications:", ", ".join(sorted(sample["classification"].unique())))
    try:
        for number, row in enumerate(sample.to_dict("records"), 1):
            record, mags, plot_data = process_spectrum(row, offsets, out, destination)
            summary.append(record)
            photometry.extend(mags)
            if record["status"] == "ok":
                accepted += 1
                if plotted < args.plot_first:
                    try:
                        plot_fit(*plot_data, f"{row['sn_name']} — {row['spec_name']}",
                                 out / "figures" / row["sn_name"] / f"{Path(row['spec_name']).stem}_mangling.png")
                        plotted += 1
                    except Exception as exc:
                        print(f"Plot warning for {row['spec_name']}: {exc}")
            if number % 25 == 0 or number == len(sample):
                print(f"Processed {number}/{len(sample)} spectra; accepted: {accepted}")
        save_results(out, summary, photometry, offsets)
        if not partial and not accepted:
            raise ValueError("No spectra accepted; production results have not been replaced")
        # Replace the complete directory only after processing finishes.
        if destination.exists():
            destination.rename(backup)
        try:
            out.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if out.exists():
            print(f"Results preserved in: {out}")
        raise
    print(f"Saved results to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-install", action="store_true")
    parser.add_argument("--sn")
    parser.add_argument("--max-spectra", type=int)
    parser.add_argument("--plot-first", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_spectra is not None and args.max_spectra < 1:
        parser.error("--max-spectra must be positive")
    if args.plot_first < 0:
        parser.error("--plot-first cannot be negative")
    run(args)


if __name__ == "__main__":
    main()
