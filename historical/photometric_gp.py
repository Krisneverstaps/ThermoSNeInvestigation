"""Gaussian-process interpolation for the ZTF DR3 RIDDLER working sample.

Run from any folder:
    python current/photometric_gp.py --max-sne 5 --plot-first 5
    python current/photometric_gp.py --plot-first 15

Requires the existing outputs of current/dfcatalogues.py and
current/riddler_selection.py.  No additional selection script is needed.
The GP interpolates *photometry*; it does not mangle spectra.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import george
from george import kernels
import matplotlib
matplotlib.use("Agg")  # Save plots without opening hundreds of windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize


# Settings: compatible with the exploratory GP and plot_dr3.py.
PROJECT = Path(__file__).resolve().parents[1]
BANDS = {"ztfg": "g", "ztfr": "r", "ztfi": "i"}
COLOURS = {"g": "#009E73", "r": "#D55E00", "i": "#0072B2"}
REFERENCE_ZP = 30.0
PHASE_RANGE = (-25.0, 65.0)
MIN_NIGHTS = 8
MIN_DETECTION_NIGHTS = 3
DETECTION_SNR = 5.0
MAX_DAYS_EACH_SIDE = 3.0
MAX_GAP_DAYS = 5.0
MAX_FRACTIONAL_ERROR = 0.15
GP_NOISE_FLOOR_FRACTION = 0.01  # Provisional; review after the first real fits.


def select_spectra(project: Path) -> pd.DataFrame:
    """Use the *existing* selection, then restrict to our 159-SN working set.

    Two rest-frame epochs separated by at least 3 days are equivalent to
    a >=3-day span between a SN's earliest and latest qualifying spectra.
    Keep every qualifying spectrum of each retained SN.
    """
    path = project / "results" / "selections" / "spectra_snr.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run current/riddler_selection.py first")
    spec = pd.read_csv(path)
    required = {"sn_name", "spec_name", "spec_mjd", "z", "t0", "phase", "sys_snr", "instrument"}
    if required - set(spec.columns):
        raise ValueError(f"Selection catalogue lacks: {sorted(required - set(spec.columns))}")
    for col in ("spec_mjd", "z", "t0", "phase", "sys_snr"):
        spec[col] = pd.to_numeric(spec[col], errors="coerce")
    for col in ("sn_name", "spec_name", "instrument"):
        spec[col] = spec[col].astype("string").str.strip()

    spec = spec.loc[
        spec["z"].between(0, .06)
        & spec["phase"].between(-11, 5)
        & (spec["sys_snr"] >= 10)
        & spec["spec_mjd"].notna()
        & spec["t0"].notna()
        & spec["sn_name"].notna()
        & spec["spec_name"].notna()
        & spec["instrument"].notna()
        & ~spec["instrument"].str.contains("SEDM", case=False, regex=False, na=False)
    ].copy()
    groups = spec.groupby("sn_name")["phase"]
    n_spectra = groups.size()
    phase_span = groups.max() - groups.min()
    names = phase_span.index[(n_spectra >= 2) & (phase_span >= 3.0 - 1e-8)]
    spec = spec.loc[spec["sn_name"].isin(names)].copy()
    if spec.duplicated(["sn_name", "spec_name"]).any():
        raise ValueError("Repeated SN / spectrum name pairs in selection catalogue")
    return spec.sort_values(["sn_name", "spec_mjd"]).reset_index(drop=True)


def nightly_photometry(project: Path, name: str, z: float, t0: float) -> pd.DataFrame:
    """Same ZTF DR3 flag mask, ZP conversion and IVW binning as plot_dr3.py."""
    path = project / "data" / "dr3_kris" / "lightcurves" / f"{name}_LC.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path, sep=r"\s+", comment="#")
    required = {"mjd", "filter", "flux", "flux_err", "ZP", "flag"}
    if required - set(raw):
        raise ValueError(f"{path.name} missing {sorted(required - set(raw))}")
    for col in ("mjd", "flux", "flux_err", "ZP", "flag"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw["filter"] = raw["filter"].astype("string").str.strip().str.lower()
    mask = (
        raw["filter"].isin(BANDS)
        & np.isfinite(raw[["mjd", "flux", "flux_err", "ZP", "flag"]]).all(axis=1)
        & (raw["flux_err"] > 0)
        & (raw["flag"] >= 0)
        & (raw["flag"] % 1 == 0)
    )
    raw = raw.loc[mask].copy()
    raw = raw.loc[(raw["flag"].astype("int64") & 31) == 0].copy()
    if raw.empty:
        return pd.DataFrame()

    # Normalise ZTF fluxes to the common AB zero-point before averaging.
    correction = 10 ** (0.4 * (REFERENCE_ZP - raw["ZP"]))
    raw["flux"] *= correction
    raw["flux_err"] *= correction
    raw["night"] = np.floor(raw["mjd"]).astype("int64")
    raw["weight"] = 1 / raw["flux_err"] ** 2
    raw["weighted_flux"] = raw["weight"] * raw["flux"]
    raw["weighted_mjd"] = raw["weight"] * raw["mjd"]
    nightly = raw.groupby(["filter", "night"], observed=True).agg(
        weight=("weight", "sum"), weighted_flux=("weighted_flux", "sum"),
        weighted_mjd=("weighted_mjd", "sum"), n_observations=("mjd", "size")
    ).reset_index()
    nightly["flux"] = nightly["weighted_flux"] / nightly["weight"]
    nightly["flux_err"] = 1 / np.sqrt(nightly["weight"])
    nightly["mjd"] = nightly["weighted_mjd"] / nightly["weight"]
    nightly["phase"] = (nightly["mjd"] - t0) / (1 + z)
    nightly["snr"] = nightly["flux"] / nightly["flux_err"]
    nightly["is_detection"] = nightly["snr"] >= DETECTION_SNR
    nightly["band"] = nightly["filter"].map(BANDS)
    return nightly[["band", "filter", "mjd", "phase", "flux", "flux_err",
                    "snr", "is_detection", "n_observations"]]


def fit_gp(phot: pd.DataFrame):
    """Matérn-3/2 GP in flux space, with a small extra variance floor."""
    phot = phot.loc[phot["phase"].between(*PHASE_RANGE)].sort_values("phase")
    if len(phot) < MIN_NIGHTS:
        return None, "too_few_nights"
    if int(phot["is_detection"].sum()) < MIN_DETECTION_NIGHTS:
        return None, "too_few_detections"

    phase = phot["phase"].to_numpy(dtype=float)
    flux = phot["flux"].to_numpy(dtype=float)
    error = phot["flux_err"].to_numpy(dtype=float)
    scale = max(float(np.percentile(np.abs(flux), 95)), 1.0)
    y = flux / scale
    yerr = np.sqrt((error / scale) ** 2 + GP_NOISE_FLOOR_FRACTION ** 2)
    variance = max(float(np.var(y)), 0.05)
    gp = george.GP(variance * kernels.Matern32Kernel(10.0 ** 2), mean=0.0)
    gp.compute(phase, yerr)

    def objective(params):
        try:
            gp.set_parameter_vector(params)
            value = gp.log_likelihood(y, quiet=True)
            return -value if np.isfinite(value) else 1e30
        except (ValueError, np.linalg.LinAlgError):
            return 1e30

    bounds = [(np.log(1e-4), np.log(100.0)),
              (np.log(1.0 ** 2), np.log(80.0 ** 2))]
    initial = gp.get_parameter_vector()
    fit = minimize(objective, initial, method="L-BFGS-B", bounds=bounds)
    if not fit.success or not np.isfinite(fit.fun):
        return None, "optimisation_failed"
    gp.set_parameter_vector(fit.x)
    gp.compute(phase, yerr)
    return (gp, y, scale, phot), "ok"


def predict(model, spec_phase: float, spec_mjd: float) -> dict:
    """Interpolate only between nearby genuine >=5 sigma detections."""
    output = {"gp_flux_zp30": np.nan, "gp_flux_err_zp30": np.nan,
              "gp_mag_zp30": np.nan, "gp_mag_err": np.nan,
              "gp_pred_snr": np.nan, "use_for_mangling": False,
              "reason": "unknown"}
    if model is None:
        return output
    gp, y, scale, phot = model
    detections = phot.loc[phot["is_detection"]]
    before = detections.loc[detections["mjd"] <= spec_mjd, "mjd"]
    after = detections.loc[detections["mjd"] >= spec_mjd, "mjd"]
    if before.empty or after.empty:
        output["reason"] = "not_bracketed"
        return output
    left, right = float(spec_mjd - before.max()), float(after.min() - spec_mjd)
    if left > MAX_DAYS_EACH_SIDE or right > MAX_DAYS_EACH_SIDE or left + right > MAX_GAP_DAYS:
        output["reason"] = "photometric_gap"
        return output

    mean, var = gp.predict(y, np.array([spec_phase]), return_var=True)
    flux = float(mean[0] * scale)
    err = float(np.sqrt(max(var[0], 0.0)) * scale)
    output["gp_flux_zp30"] = flux
    output["gp_flux_err_zp30"] = err
    if not np.isfinite(flux) or not np.isfinite(err) or flux <= 0 or err <= 0:
        output["reason"] = "nonpositive_or_invalid_flux"
        return output
    output["gp_mag_zp30"] = REFERENCE_ZP - 2.5 * np.log10(flux)
    output["gp_mag_err"] = (2.5 / np.log(10)) * err / flux
    output["gp_pred_snr"] = flux / err
    if err / flux > MAX_FRACTIONAL_ERROR:
        output["reason"] = "large_relative_uncertainty"
        return output
    output["use_for_mangling"] = True
    output["reason"] = "ok"
    return output


def plot_diagnostic(name: str, nightly: pd.DataFrame, spec: pd.DataFrame,
                    models: dict, file: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True,
                             layout="constrained")
    for ax, band in zip(axes, ("g", "r", "i")):
        phot = nightly.loc[nightly["band"] == band]
        colour = COLOURS[band]
        if not phot.empty:
            ax.errorbar(phot["phase"], phot["flux"], yerr=phot["flux_err"],
                        fmt=".", color=colour, alpha=0.5, label="Nightly flux")
        if models.get(band) is not None:
            gp, y, scale, train = models[band]
            grid = np.linspace(train["phase"].min(), train["phase"].max(), 400)
            mean, var = gp.predict(y, grid, return_var=True)
            ax.plot(grid, mean * scale, color=colour, label="GP mean")
            sigma = np.sqrt(np.maximum(var, 0)) * scale
            ax.fill_between(grid, (mean * scale) - sigma, (mean * scale) + sigma,
                            color=colour, alpha=0.2, label="GP ±1σ")
        for phase in spec["phase"]:
            ax.axvline(phase, color="0.4", lw=0.8, ls=":", alpha=0.5)
        ax.set_ylabel(f"ZTF {band}\nflux (ZP 30)")
        ax.grid(alpha=0.15)
        ax.legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("Rest-frame days from SALT2 maximum")
    fig.suptitle(f"Gaussian process: {name}")
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=200)
    plt.close(fig)


def run(args):
    project = args.project
    spectra = select_spectra(project)
    if args.sn:
        spectra = spectra.loc[spectra["sn_name"] == args.sn].copy()
    sns = sorted(spectra["sn_name"].dropna().unique())
    if args.max_sne is not None:
        sns = sns[:args.max_sne]
    spectra = spectra.loc[spectra["sn_name"].isin(sns)].copy()
    if spectra.empty:
        raise ValueError("No spectra after selection; check the input catalogue or --sn")
    print(f"Selected {len(sns)} SNe, {len(spectra)} spectra")
    if not args.sn and args.max_sne is None and len(sns) != 159:
        print("Note: this is not 159 SNe. Inspect the source catalogue and cuts.")

    out = project / "results" / "riddler" / "gp_photometry"
    out.mkdir(parents=True, exist_ok=True)
    rows, fits, nightlies = [], [], []
    for j, (name, spec) in enumerate(spectra.groupby("sn_name"), 1):
        z, t0 = float(spec.iloc[0]["z"]), float(spec.iloc[0]["t0"])
        problem = None
        try:
            nightly = nightly_photometry(project, name, z, t0)
            if nightly.empty:
                problem = "no_usable_photometry"
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
            nightly = pd.DataFrame()
            problem = f"lightcurve_error: {str(exc)[:140]}"
        if not nightly.empty:
            for rec in nightly.to_dict("records"):
                nightlies.append({"sn_name": name, **rec})
        models = {}
        for band in ("g", "r", "i"):
            phot = (nightly.loc[nightly["band"] == band]
                    if not nightly.empty else pd.DataFrame())
            if problem:
                model, status = None, problem
            elif phot.empty:
                model, status = None, "no_photometry"
            else:
                try:
                    model, status = fit_gp(phot)
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    model, status = None, f"gp_failed: {str(exc)[:140]}"
            models[band] = model
            fits.append({"sn_name": name, "band": band, "fit_status": status,
                         "n_nights": len(phot),
                         "n_detections": int(phot["is_detection"].sum())
                         if not phot.empty else 0})
            for sp in spec.itertuples(index=False):
                if model is None:
                    prediction = {"gp_flux_zp30": np.nan, "gp_flux_err_zp30": np.nan,
                                  "gp_mag_zp30": np.nan, "gp_mag_err": np.nan,
                                  "gp_pred_snr": np.nan, "use_for_mangling": False,
                                  "reason": status}
                else:
                    try:
                        prediction = predict(model, float(sp.phase), float(sp.spec_mjd))
                    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        prediction = {"gp_flux_zp30": np.nan, "gp_flux_err_zp30": np.nan,
                                      "gp_mag_zp30": np.nan, "gp_mag_err": np.nan,
                                      "gp_pred_snr": np.nan, "use_for_mangling": False,
                                      "reason": f"prediction_failed: {str(exc)[:120]}"}
                rows.append({"sn_name": name, "spec_name": sp.spec_name,
                             "spec_mjd": float(sp.spec_mjd), "phase": float(sp.phase),
                             "z": z, "t0": t0, "instrument": str(sp.instrument),
                             "band": band, **prediction})
        if args.plot_first and j <= args.plot_first and not nightly.empty:
            try:
                plot_diagnostic(name, nightly, spec, models, out / "figures" / f"{name}_gp.png")
            except Exception as exc:
                print(f"Plot failed for {name}: {exc}")
        if j % 25 == 0 or j == len(sns):
            print(f"Processed {j}/{len(sns)} SNe")

    long = pd.DataFrame(rows)
    keys = ["sn_name", "spec_name", "spec_mjd", "phase", "z", "t0", "instrument"]
    fields = ["gp_flux_zp30", "gp_flux_err_zp30", "gp_mag_zp30", "gp_mag_err",
              "gp_pred_snr", "use_for_mangling", "reason"]
    wide = long.pivot(index=keys, columns="band", values=fields)
    wide.columns = [f"{band}_{field}" for field, band in wide.columns]
    wide = wide.reset_index()
    for band in ("g", "r", "i"):
        col = f"{band}_use_for_mangling"
        wide[col] = wide[col].astype(bool)
    wide["n_bands_usable"] = sum(wide[f"{b}_use_for_mangling"].astype(int)
                                 for b in ("g", "r", "i"))
    wide["ready_for_mangling"] = wide["n_bands_usable"] >= 2

    long.to_csv(out / "gp_at_spectral_epochs_long.csv", index=False)
    wide.to_csv(out / "gp_at_spectral_epochs_wide.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "gp_fit_quality.csv", index=False)
    pd.DataFrame(nightlies).to_csv(out / "gp_nightly_photometry.csv", index=False)
    settings = {"selection_source": "results/selections/spectra_snr.csv",
                "selection_extra": "nonSEDM; >=2 spectra with span >=3 rest-frame days",
                "n_sne": len(sns), "n_spectra": len(spectra),
                "gp_kernel": "Matern32", "fit_phase_range": PHASE_RANGE,
                "noise_floor_fraction": GP_NOISE_FLOOR_FRACTION,
                "george_version": getattr(george, "__version__", "unknown")}
    (out / "gp_settings.json").write_text(json.dumps(settings, indent=2))
    print(f"\nGP complete: {int(wide['ready_for_mangling'].sum())}/{len(wide)} "
          f"spectra with >=2 suitable photometric bands")
    print(f"Results: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--sn", help="Run one selected SN only")
    parser.add_argument("--max-sne", type=int, default=None,
                        help="Small test, e.g. --max-sne 5")
    parser.add_argument("--plot-first", type=int, default=5)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
