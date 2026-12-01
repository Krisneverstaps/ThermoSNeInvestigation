"""Match ZTF DR3 spectra to contemporaneous GP photometry using SNooPy.

Initial spline calibration with strict synthetic photometry coverage.
Run with --overwrite to recalibrate existing output spectra.

Run from the project root:
    python current/snoopy_mangle_dr3.py --check-install
    python current/snoopy_mangle_dr3.py --max-spectra 5
    python current/snoopy_mangle_dr3.py --overwrite
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from snpy.filters import fset
from snpy.mangle_spectrum import mangle_spectrum2


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "results/riddler/spectral_mangling"
BANDS = ("g", "r", "i")
MIN_COVERAGE = 0.98
MAX_SPECTRAL_GAP = 180.0        # Angstrom
MAX_MAG_RESIDUAL = 0.05         # mag
MAX_SHAPE_CHANGE = 2.5


def ab_reference(wave):
    """3631 Jy converted from f_nu to f_lambda in cgs per Angstrom."""
    return 3631e-23 * 2.99792458e18 / wave**2


def ab_mag(wave, flux, band):
    """AB magnitude from SNooPy synthetic photometry."""
    filt = fset[band]
    value = filt.synth_mag(wave, flux, z=0, zeropad=0)
    zero = filt.synth_mag(wave, ab_reference(wave), z=0, zeropad=0)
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
    """Load the spectra with suitable GP photometry and their file paths."""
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
    """Read and clean the observed wavelength and flux arrays."""
    file = Path(str(row["spec_file"]))
    if not file.is_file():
        file = PROJECT / "data/dr3_kris/spectra/standardised" / str(row["spec_name"])
    if not file.is_file():
        raise FileNotFoundError(file)
    data = np.loadtxt(file, comments="#", ndmin=2)
    if data.shape[1] < 2:
        raise ValueError("Wavelength and flux columns are missing")
    data = data[np.isfinite(data[:, :2]).all(axis=1) & (data[:, 0] > 0)]
    data = data[np.argsort(data[:, 0])]
    data = data[np.r_[True, np.diff(data[:, 0]) > 0]]
    if len(data) < 30:
        raise ValueError("Too few valid spectral samples")
    return data[:, 0].copy(), data[:, 1].copy()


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
    """Select photometric bands with adequate wavelength coverage and valid GP predictions."""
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


def calibrate(wave, flux, bands, gp_mags, offsets):
    """Match spectral colours and absolute brightness, then check the correction."""
    native_mags = gp_mags + np.array([offsets[b] for b in bands])
    result = mangle_spectrum2(wave, flux, bands, native_mags,
                              method="spline", z=0, normfilter=None, verbose=0)
    shape_flux = mangled_flux(result, wave, bands, gp_mags)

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
    if positive.sum() < 2:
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
    """Calibrate the selected spectra and save the results and diagnostics."""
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
                  "max_residual_mag": np.nan, "shape_range": np.nan, "output_file": ""}
        try:
            wave, flux = load_spectrum(row)
            bands, mags, errors = usable_bands(row, wave)
            record["bands"] = ",".join(bands)
            if len(bands) < 2:
                raise ValueError("Fewer than 2 usable bands with spectral coverage")
            before = np.array([ab_mag(wave, flux, b) for b in bands])
            if not np.isfinite(before).all():
                raise ValueError("Invalid original synthetic magnitudes")
            corrected, after, residuals, shape_range = calibrate(
                wave, flux, bands, mags, offsets)

            file = out / "spectra" / name / Path(spec).name
            if file.exists() and not args.overwrite:
                raise FileExistsError("Output already exists; use --overwrite")
            file.parent.mkdir(parents=True, exist_ok=True)

            # Keep the wavelength and calibrated flux; check error columns separately.
            np.savetxt(file, np.column_stack([wave, corrected]), fmt="%.10e",
                       header="wavelength_observed_A f_lambda_AB_calibrated_erg_s^-1_cm^-2_A^-1")
            for band, mag, err, orig, final in zip(bands, mags, errors, before, after):
                photometry.append({"sn_name": name, "spec_name": spec, "filter": band,
                                   "gp_mag": mag, "gp_mag_err": err,
                                   "before_mag": orig, "after_mag": final})
            if plotted < args.plot_first:
                plot_fit(wave, flux, corrected, bands, before, after, mags,
                         f"{name} — {spec}",
                         out / "figures" / f"{Path(spec).stem}_mangling.png")
                plotted += 1
            record.update(status="ok", max_residual_mag=float(np.abs(residuals).max()),
                          shape_range=shape_range, output_file=str(file))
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
        "filters": [f"ztf_{b}" for b in BANDS],
        "min_filter_coverage": MIN_COVERAGE,
        "max_wavelength_gap_A": MAX_SPECTRAL_GAP,
        "max_mag_residual": MAX_MAG_RESIDUAL,
        "max_shape_change": MAX_SHAPE_CHANGE,
        "native_minus_ab_offsets": offsets,
        "saved_columns": ["wavelength_observed_A", "flux_lambda_observed_cgs_per_A"]
    }, indent=2))
    accepted = summary_df[summary_df["status"] == "ok"]
    counts = accepted.groupby("sn_name")["spec_name"].nunique()
    print("\nFINAL MANGLING RESULTS")
    print(summary_df["status"].value_counts().to_string())
    print(f"\nAccepted spectra: {len(accepted)}/{len(summary_df)}")
    print(f"Unique supernovae: {len(counts)}")
    print(f"SNe with >=2 spectra: {(counts >= 2).sum()}")
    print(f"SNe with >=3 spectra: {(counts >= 3).sum()}")
    print(f"Saved results to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-install", action="store_true")
    parser.add_argument("--sn")
    parser.add_argument("--max-spectra", type=int)
    parser.add_argument("--plot-first", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
