from pathlib import Path
import argparse
import json
import shutil
import tempfile

import george
from george import kernels
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import minimize


# Selection and GP settings
PROJECT = Path(__file__).resolve().parents[1]

BANDS = {"ztfg": "g", "ztfr": "r", "ztfi": "i"}
COLOURS = {"g": "#009E73", "r": "#D55E00", "i": "#0072B2"}
TIERS = ["gold", "silver", "bronze"]

TIER_COLOURS = {
    "gold": "#B89432", "silver": "#9299A5",
    "bronze": "#B77D48", "rejected": "#C44E52"
}

TIER_CODES = {"gold": "G", "silver": "S", "bronze": "B", "rejected": "X"}

REFERENCE_ZP = 30.0
PHASE_RANGE = (-25, 65)
MIN_DETECTIONS = 3
DETECTION_SNR = 5
NOISE_FLOOR = 0.01

# Minimum nights, maximum gap either side, total gap, fractional uncertainty
SELECTIONS = {
    "gold":   (6, 5, 10, 0.10),
    "silver": (5, 10, 15, 0.15),
    "bronze": (5, 10, 20, 0.15)
}

MIN_SNR = {"gold": 10, "silver": 10, "bronze": 9}


def select_spectra(project):
    """Load the minimum spectroscopic sample before temporal selection."""

    spec = pd.read_csv(project / "results/selections/spectra_minimum.csv")

    numeric = ["spec_mjd", "z", "t0", "phase", "sys_snr"]
    identifiers = ["sn_name", "spec_name", "instrument"]

    for col in numeric:
        spec[col] = pd.to_numeric(spec[col], errors="coerce")

    for col in identifiers:
        spec[col] = spec[col].astype("string").str.strip()

    valid = (
        np.isfinite(spec[numeric]).all(axis=1)
        & spec["z"].gt(0)
        & spec["z"].le(0.06)
        & spec["phase"].between(-11, 5)
        & spec["sys_snr"].ge(MIN_SNR["bronze"])
        & ~spec["instrument"].str.contains("SEDM", case=False, na=False)
    )

    for col in identifiers:
        valid &= spec[col].notna() & spec[col].ne("").fillna(False)

    if not valid.all():
        raise ValueError("Invalid entries in spectra_minimum.csv")

    if spec.duplicated(["sn_name", "spec_name"]).any():
        raise ValueError("Repeated spectrum identifiers")

    return spec.sort_values(["sn_name", "spec_mjd"]).reset_index(drop=True)


def nightly_photometry(project, name, z, t0):
    """Apply the photometric quality cuts and inverse-variance nightly binning."""

    path = project / "data/dr3_kris/lightcurves" / f"{name}_LC.csv"
    raw = pd.read_csv(path, sep=r"\s+", comment="#")

    numeric = ["mjd", "flux", "flux_err", "ZP", "flag"]

    for col in numeric:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw["filter"] = raw["filter"].astype("string").str.strip().str.lower()

    valid = (
        raw["filter"].isin(BANDS)
        & np.isfinite(raw[numeric]).all(axis=1)
        & raw["flux_err"].gt(0)
        & raw["flag"].ge(0)
        & (raw["flag"] % 1 == 0)
    )

    raw = raw.loc[valid].copy()
    raw = raw.loc[(raw["flag"].astype("int64") & 31) == 0].copy()

    if raw.empty:
        return pd.DataFrame()

    # Convert to a common zero-point before combining the measurements.
    correction = 10 ** (0.4 * (REFERENCE_ZP - raw["ZP"]))
    raw["flux"] *= correction
    raw["flux_err"] *= correction

    raw["night"] = np.floor(raw["mjd"]).astype("int64")
    raw["weight"] = 1 / raw["flux_err"] ** 2
    raw["weighted_flux"] = raw["weight"] * raw["flux"]
    raw["weighted_mjd"] = raw["weight"] * raw["mjd"]

    nightly = raw.groupby(["filter", "night"]).agg(
        weight=("weight", "sum"),
        weighted_flux=("weighted_flux", "sum"),
        weighted_mjd=("weighted_mjd", "sum"),
        n_observations=("mjd", "size")
    ).reset_index()

    nightly["flux"] = nightly["weighted_flux"] / nightly["weight"]
    nightly["flux_err"] = 1 / np.sqrt(nightly["weight"])
    nightly["mjd"] = nightly["weighted_mjd"] / nightly["weight"]
    nightly["phase"] = (nightly["mjd"] - t0) / (1 + z)
    nightly["snr"] = nightly["flux"] / nightly["flux_err"]
    nightly["is_detection"] = nightly["snr"] >= DETECTION_SNR
    nightly["band"] = nightly["filter"].map(BANDS)

    return nightly[[
        "band", "filter", "mjd", "phase", "flux",
        "flux_err", "snr", "is_detection", "n_observations"
    ]]


def fit_gp(phot):
    """Fit a Matern 3/2 GP to the photometry in flux space."""

    phot = phot.loc[phot["phase"].between(*PHASE_RANGE)].sort_values("phase")

    # Fit once using the least restrictive photometric requirements.
    if len(phot) < SELECTIONS["bronze"][0]:
        return None, "too_few_nights"

    if phot["is_detection"].sum() < MIN_DETECTIONS:
        return None, "too_few_detections"

    phase = phot["phase"].to_numpy()
    flux = phot["flux"].to_numpy()
    error = phot["flux_err"].to_numpy()

    # Scale the fluxes for numerical stability during optimisation.
    scale = max(float(np.percentile(np.abs(flux), 95)), 1.0)
    y = flux / scale
    yerr = np.sqrt((error / scale) ** 2 + NOISE_FLOOR ** 2)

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

    bounds = [
        (np.log(1e-4), np.log(100)),
        (np.log(1.0 ** 2), np.log(80.0 ** 2))
    ]

    fit = minimize(objective, gp.get_parameter_vector(),
                   method="L-BFGS-B", bounds=bounds)

    if not fit.success or not np.isfinite(fit.fun) or fit.fun >= 1e30:
        return None, "optimisation_failed"

    gp.set_parameter_vector(fit.x)
    gp.compute(phase, yerr)

    return (gp, y, scale, phot), "ok"


def predict(model, phase, mjd, status):
    """Calculate the GP prediction and local photometric coverage."""

    result = {
        "gp_flux_zp30": np.nan, "gp_flux_err_zp30": np.nan,
        "gp_mag_zp30": np.nan, "gp_mag_err": np.nan,
        "gp_pred_snr": np.nan, "gp_fractional_error": np.nan,
        "days_before": np.nan, "days_after": np.nan,
        "gap_days": np.nan, "bracketed": False,
        "prediction_status": status
    }

    if model is None:
        return result

    gp, y, scale, phot = model

    # Calculate the prediction before imposing the coverage requirements,
    # allowing the uncertainties of rejected epochs to be investigated.
    try:
        mean, var = gp.predict(y, np.array([phase]), return_var=True)
        flux = float(mean[0] * scale)
        error = float(np.sqrt(max(var[0], 0)) * scale)

        result.update(gp_flux_zp30=flux, gp_flux_err_zp30=error)

        if np.isfinite(flux) and np.isfinite(error) and flux > 0 and error > 0:
            fraction = error / flux

            result.update(
                gp_fractional_error=fraction,
                gp_mag_zp30=REFERENCE_ZP - 2.5 * np.log10(flux),
                gp_mag_err=(2.5 / np.log(10)) * fraction,
                gp_pred_snr=flux / error,
                prediction_status="ok"
            )
        else:
            result["prediction_status"] = "invalid_prediction"

    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        result["prediction_status"] = "prediction_failed"

    # Measure the distance to significant detections in observer-frame days.
    detections = phot.loc[phot["is_detection"], "mjd"]

    before = detections[detections <= mjd]
    after = detections[detections >= mjd]

    if not before.empty:
        result["days_before"] = float(mjd - before.max())

    if not after.empty:
        result["days_after"] = float(after.min() - mjd)

    if not before.empty and not after.empty:
        result["bracketed"] = True
        result["gap_days"] = result["days_before"] + result["days_after"]

    return result


def rejection_reason(pred, n_nights, n_detections, tier):
    """Determine whether a prediction satisfies a given quality level."""

    min_nights, max_side, max_gap, max_error = SELECTIONS[tier]

    if n_nights < min_nights:
        return "too_few_nights"

    if n_detections < MIN_DETECTIONS:
        return "too_few_detections"

    if pred["prediction_status"] != "ok":
        return pred["prediction_status"]

    if not pred["bracketed"]:
        return "not_bracketed"

    if pred["days_before"] > max_side:
        return "gap_before_too_large"

    if pred["days_after"] > max_side:
        return "gap_after_too_large"

    if pred["gap_days"] > max_gap:
        return "total_gap_too_large"

    if pred["gp_fractional_error"] > max_error:
        return "large_relative_uncertainty"

    return "ok"


def highest_tier(row):
    return next(
        (tier for tier in TIERS if row[f"eligible_{tier}"]),
        "rejected"
    )


def classify_prediction(pred, n_nights, n_detections):
    """Record cumulative eligibility for the three photometric selections."""

    quality = {}

    for tier in TIERS:
        reason = rejection_reason(pred, n_nights, n_detections, tier)
        quality[f"reason_{tier}"] = reason
        quality[f"eligible_{tier}"] = reason == "ok"

    quality["photometric_tier"] = highest_tier(quality)

    return quality


def load_review(path):
    """Load previous visual inspection decisions, if available."""

    if path is None:
        return {}

    review = pd.read_csv(path, keep_default_na=False)
    keys = ["sn_name", "spec_name", "band"]

    if review.duplicated(keys).any():
        raise ValueError("Repeated entries in visual review table")

    decisions = {}

    for row in review.itertuples(index=False):
        decision = row.review.strip().lower() or "pending"

        if decision not in ["pending", "accept", "reject", "uncertain"]:
            raise ValueError(f"Invalid review decision: {decision}")

        decisions[(row.sn_name, row.spec_name, row.band)] = (
            decision, row.notes
        )

    return decisions


def apply_review(quality, decision):
    # Visual inspection may reject a prediction but cannot promote its tier.
    if decision in ["reject", "uncertain"]:
        for tier in TIERS:
            if quality[f"eligible_{tier}"]:
                quality[f"eligible_{tier}"] = False
                quality[f"reason_{tier}"] = f"visual_review_{decision}"

        quality["photometric_tier"] = "rejected"

    return quality


def plot_diagnostic(name, nightly, spectra, models, predictions, path):
    """Plot the light curves and photometric quality at each spectral epoch."""

    epochs = list(spectra.sort_values("spec_mjd").itertuples(index=False))
    phases = np.array([sp.phase for sp in epochs])

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.91,
                        bottom=0.11, hspace=0.13)

    # Separate overlapping labels without changing the spectral epoch lines.
    positions = phases.copy()

    if len(phases) > 1:
        spacing = min(2.5, 28 / (len(phases) - 1))

        for j in range(1, len(phases)):
            positions[j] = max(positions[j], positions[j - 1] + spacing)

        positions -= positions.mean() - phases.mean()

    for ax, band in zip(axes, ["g", "r", "i"]):
        colour = COLOURS[band]

        phot = nightly.loc[
            (nightly["band"] == band)
            & nightly["phase"].between(*PHASE_RANGE)
        ]

        if not phot.empty:
            ax.errorbar(phot["phase"], phot["flux"], yerr=phot["flux_err"],
                        fmt="o", ms=2.8, lw=0.65, color=colour, alpha=0.8)

        if models[band] is not None:
            gp, y, scale, train = models[band]

            grid = np.linspace(train["phase"].min(), train["phase"].max(), 400)
            mean, var = gp.predict(y, grid, return_var=True)

            mean *= scale
            sigma = np.sqrt(np.maximum(var, 0)) * scale

            ax.plot(grid, mean, color=colour, lw=1.5)
            ax.fill_between(grid, mean - sigma, mean + sigma,
                            color=colour, alpha=0.18)

        for j, sp in enumerate(epochs):
            pred = predictions[(sp.spec_name, band)]
            tier = pred["photometric_tier"]
            c = TIER_COLOURS[tier]

            ax.axvline(sp.phase, color=c, lw=0.9, alpha=0.85,
                       ls=":" if tier == "rejected" else "--")

            if tier != "rejected":
                ax.errorbar(sp.phase, pred["gp_flux_zp30"],
                            yerr=pred["gp_flux_err_zp30"],
                            fmt="D", ms=3, lw=0.8, color=c, zorder=5)

            ax.annotate(
                TIER_CODES[tier], xy=(sp.phase, 0.91),
                xytext=(positions[j], 0.98),
                xycoords=ax.get_xaxis_transform(),
                textcoords=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9,
                fontweight="bold", color=c, zorder=8,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.45),
                arrowprops=dict(arrowstyle="-", color=c, lw=0.5)
                if abs(positions[j] - sp.phase) > 0.4 else None
            )

        label = f"ZTF {band}" + (" (diagnostic)" if band == "i" else "")

        ax.text(0.025, 0.94, label, transform=ax.transAxes,
                va="top", color=colour, fontsize=10, fontweight="medium")

        ax.set_xlim(*PHASE_RANGE)
        ax.margins(y=0.15)
        ax.tick_params(direction="out", labelsize=9)
        ax.grid(False)

    handles = [
        Line2D([], [], marker=f"${TIER_CODES[tier]}$", markersize=8,
               color=TIER_COLOURS[tier], linestyle="none",
               label=tier.capitalize())
        for tier in TIER_CODES
    ]

    axes[0].legend(handles=handles, loc="upper right", frameon=False,
                   fontsize=9, handlelength=1, handletextpad=0.35,
                   labelspacing=0.25)

    axes[-1].set_xlabel("Rest-frame phase (days)")
    fig.supylabel("Flux", x=0.035)
    fig.suptitle(f"{name} — Gaussian process interpolation", fontsize=13)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_uncertainties(long, path):
    """Compare predictive uncertainties at the spectral epochs."""

    fig, ax = plt.subplots(figsize=(8, 5))

    for band, colour in COLOURS.items():
        sample = long.loc[
            (long["band"] == band)
            & np.isfinite(long["gp_fractional_error"])
            & long["gp_fractional_error"].gt(0)
        ]

        ax.scatter(sample["phase"], 100 * sample["gp_fractional_error"],
                   s=9, alpha=0.45, color=colour, label=f"ZTF {band}")

    ax.axhline(10, color=TIER_COLOURS["gold"], ls="--", label="Gold limit")
    ax.axhline(15, color="#666666", ls="--", label="Silver / Bronze limit")

    ax.set_yscale("log")
    ax.set_xlabel("Rest-frame phase (days)")
    ax.set_ylabel("Fractional GP uncertainty (%)")
    ax.set_title("GP predictive uncertainty at spectral epochs")
    ax.legend(frameon=False)
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_comparison(summary, path):
    """Show the cumulative number of spectra recovered by each selection."""

    counts = summary["n_spectra"].to_numpy()
    increments = np.diff(np.r_[0, counts])
    x = np.arange(len(TIERS))

    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    bottom = np.zeros(len(TIERS), dtype=int)

    for j, tier in enumerate(TIERS):
        values = np.where(x >= j, increments[j], 0)

        ax.bar(x, values, bottom=bottom, width=0.58,
               color=TIER_COLOURS[tier], label=tier.capitalize())

        bottom += values

    for j, count in enumerate(counts):
        ax.text(j, count + max(1, counts.max() * 0.025),
                str(count), ha="center")

    ax.set_xticks(x, [tier.capitalize() for tier in TIERS])
    ax.set_ylabel("Number of spectra")
    ax.set_title("Spectra eligible for photometric calibration")
    ax.set_ylim(0, max(1, counts.max() * 1.22))
    ax.legend(frameon=False, loc="upper left")
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def wide_table(long):
    """Combine the individual filter predictions for each spectrum."""

    keys = [
        "sn_name", "spec_name", "spec_mjd", "phase",
        "z", "t0", "instrument", "sys_snr"
    ]

    fields = [
        "gp_flux_zp30", "gp_flux_err_zp30", "gp_mag_zp30", "gp_mag_err",
        "gp_pred_snr", "gp_fractional_error", "days_before", "days_after",
        "gap_days", "bracketed", "n_nights", "n_detections",
        "photometric_tier", "use_for_mangling", "reason", "review"
    ]

    fields += [f"eligible_{tier}" for tier in TIERS]
    fields += [f"reason_{tier}" for tier in TIERS]

    wide = long.pivot(index=keys, columns="band", values=fields)
    wide.columns = [f"{band}_{field}" for field, band in wide.columns]
    wide = wide.reset_index()

    for band in COLOURS:
        for field in ["use_for_mangling"] + [f"eligible_{t}" for t in TIERS]:
            col = f"{band}_{field}"
            wide[col] = wide[col].astype(bool)

    # Require g and r for calibration. The i band does not determine the tier.
    for tier in TIERS:
        wide[f"photometric_{tier}"] = (
            wide[f"g_eligible_{tier}"] & wide[f"r_eligible_{tier}"]
        )

        wide[f"eligible_{tier}"] = (
            wide[f"photometric_{tier}"] & wide["sys_snr"].ge(MIN_SNR[tier])
        )

    wide["photometric_tier"] = np.select(
        [wide[f"photometric_{tier}"] for tier in TIERS],
        TIERS, default="rejected"
    )

    wide["candidate_tier"] = np.select(
        [wide[f"eligible_{tier}"] for tier in TIERS],
        TIERS, default="rejected"
    )

    # Retain the columns required by the spectral mangling script.
    wide["n_bands_usable"] = (
        wide["g_use_for_mangling"].astype(int)
        + wide["r_use_for_mangling"].astype(int)
    )

    wide["ready_for_mangling"] = wide["eligible_bronze"]

    wide["visual_review_pending"] = (
        (wide["g_review"].eq("pending") | wide["r_review"].eq("pending"))
        & wide["ready_for_mangling"]
    )

    # Check that the samples remain cumulative.
    for higher, lower in zip(TIERS[:-1], TIERS[1:]):
        if (wide[f"eligible_{higher}"] & ~wide[f"eligible_{lower}"]).any():
            raise ValueError(f"{higher} spectra missing from {lower}")

    return wide


def run(args, output):
    spectra = select_spectra(args.project)

    if args.sn:
        spectra = spectra.loc[spectra["sn_name"] == args.sn]

    names = sorted(spectra["sn_name"].unique())

    if args.max_sne is not None:
        names = names[:args.max_sne]

    spectra = spectra.loc[spectra["sn_name"].isin(names)]

    if spectra.empty:
        raise ValueError("No spectra in working sample")

    decisions = load_review(args.review)
    rows, fits, nightlies = [], [], []
    gold_plots = 0

    print(f"Working sample: {len(names):,} SNe, {len(spectra):,} spectra")

    for j, (name, spec) in enumerate(spectra.groupby("sn_name"), 1):
        z, t0 = float(spec.iloc[0]["z"]), float(spec.iloc[0]["t0"])
        problem = None

        try:
            nightly = nightly_photometry(args.project, name, z, t0)
            if nightly.empty:
                problem = "no_usable_photometry"
        except (OSError, ValueError, KeyError) as exc:
            nightly = pd.DataFrame()
            problem = f"lightcurve_error: {str(exc)[:140]}"

        if not nightly.empty:
            nightlies.extend(
                {"sn_name": name, **row} for row in nightly.to_dict("records")
            )

        models, predictions = {}, {}

        for band in COLOURS:
            phot = nightly.loc[
                (nightly["band"] == band)
                & nightly["phase"].between(*PHASE_RANGE)
            ] if not nightly.empty else pd.DataFrame()

            n = len(phot)
            n_det = int(phot["is_detection"].sum()) if n else 0

            if problem:
                model, status = None, problem
            elif not n:
                model, status = None, "no_photometry"
            else:
                try:
                    model, status = fit_gp(phot)
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    model, status = None, f"gp_failed: {str(exc)[:140]}"

            models[band] = model

            fits.append({
                "sn_name": name, "band": band, "fit_status": status,
                "n_nights": n, "n_detections": n_det
            })

            for sp in spec.itertuples(index=False):
                pred = predict(model, sp.phase, sp.spec_mjd, status)
                quality = classify_prediction(pred, n, n_det)
                automatic_tier = quality["photometric_tier"]

                # Only g and r contribute to the primary calibration.
                default = (
                    "pending" if band in ["g", "r"]
                    and automatic_tier != "rejected" else "not_required"
                )

                decision, notes = decisions.get(
                    (name, sp.spec_name, band), (default, "")
                )

                if band in ["g", "r"]:
                    quality = apply_review(quality, decision)

                row = {
                    "sn_name": name, "spec_name": sp.spec_name,
                    "spec_mjd": sp.spec_mjd, "phase": sp.phase,
                    "z": sp.z, "t0": sp.t0, "instrument": sp.instrument,
                    "sys_snr": sp.sys_snr, "band": band,
                    "n_nights": n, "n_detections": n_det,
                    **pred, **quality,
                    "automatic_tier": automatic_tier,
                    "review": decision, "notes": notes,
                    "use_for_mangling":
                        band in ["g", "r"] and quality["eligible_bronze"],
                    "reason": "diagnostic_only" if band == "i"
                        else quality["reason_bronze"]
                }

                predictions[(sp.spec_name, band)] = row
                rows.append(row)

        # Prioritise inspection of spectra recovered by the relaxed cuts.
        candidate_tiers = []

        for sp in spec.itertuples(index=False):
            flags = {
                f"eligible_{tier}": (
                    predictions[(sp.spec_name, "g")][f"eligible_{tier}"]
                    and predictions[(sp.spec_name, "r")][f"eligible_{tier}"]
                    and sp.sys_snr >= MIN_SNR[tier]
                )
                for tier in TIERS
            }

            candidate_tiers.append(highest_tier(flags))

        has_candidate = any(t != "rejected" for t in candidate_tiers)
        lower_quality = any(t in ["silver", "bronze"] for t in candidate_tiers)

        plot_sn = args.sn or lower_quality or (args.all_plots and has_candidate)

        if not plot_sn and "gold" in candidate_tiers and gold_plots < args.gold_plots:
            plot_sn = True
            gold_plots += 1

        if plot_sn and not args.no_plots and not nightly.empty:
            try:
                plot_diagnostic(name, nightly, spec, models, predictions,
                                output / "figures" / f"{name}_gp.png")
            except Exception as exc:
                print(f"Plot failed for {name}: {exc}")

        if j % 25 == 0 or j == len(names):
            print(f"Processed {j}/{len(names)} SNe")

    long = pd.DataFrame(rows)
    wide = wide_table(long)

    # Record the cumulative sample sizes before mangling.
    summary, rejections = [], []

    for tier in TIERS:
        sample = wide.loc[wide[f"eligible_{tier}"]]

        summary.append({
            "tier": tier,
            "n_spectra": len(sample),
            "n_sne": sample["sn_name"].nunique(),
            "retained_percent": 100 * len(sample) / len(spectra),
            "n_review_pending": int(sample["visual_review_pending"].sum())
        })

        rejected = long.loc[~long[f"eligible_{tier}"]].copy()
        rejected["reason"] = rejected[f"reason_{tier}"].str.split(":", n=1).str[0]

        table = rejected.groupby(["band", "reason"]).size().reset_index(name="count")
        table.insert(0, "tier", tier)
        rejections.append(table)

    summary = pd.DataFrame(summary)

    # Retain the numerical predictions for visual inspection and record
    # decisions separately from the automatic photometric requirements.
    review = long.loc[
        long["band"].isin(["g", "r"]) & long["automatic_tier"].ne("rejected")
    ].copy()

    review["gp_uncertainty_percent"] = 100 * review["gp_fractional_error"]
    review["priority"] = review["automatic_tier"].map(
        {"bronze": 0, "silver": 1, "gold": 2}
    )

    review = review.sort_values(["priority", "sn_name", "phase", "band"])

    review = review[[
        "sn_name", "spec_name", "phase", "band", "automatic_tier",
        "gp_uncertainty_percent", "days_before", "days_after",
        "gap_days", "review", "notes"
    ]]

    # Save the predictions and selection statistics.
    long.to_csv(output / "gp_at_spectral_epochs_long.csv", index=False)
    wide.to_csv(output / "gp_at_spectral_epochs_wide.csv", index=False)
    pd.DataFrame(fits).to_csv(output / "gp_fit_quality.csv", index=False)

    pd.DataFrame(nightlies, columns=[
        "sn_name", "band", "filter", "mjd", "phase", "flux",
        "flux_err", "snr", "is_detection", "n_observations"
    ]).to_csv(output / "gp_nightly_photometry.csv", index=False)

    summary.to_csv(output / "selection_summary.csv", index=False)
    pd.concat(rejections).to_csv(output / "rejection_summary.csv", index=False)
    review.to_csv(output / "visual_review.csv", index=False)

    settings = {
        "selection_source": "results/selections/spectra_minimum.csv",
        "n_sne": len(names), "n_spectra": len(spectra),
        "gp_kernel": "Matern32",
        "fit_phase_range": PHASE_RANGE,
        "noise_floor_fraction": NOISE_FLOOR,
        "min_detection_nights": MIN_DETECTIONS,
        "detection_snr": DETECTION_SNR,
        "min_spectral_snr": MIN_SNR,
        "required_filters": ["g", "r"],
        "diagnostic_filters": ["i"],
        "temporal_selection": False,
        "photometric_gaps_frame": "observer",
        "pending_review_is_provisional": True,
        "selections": {
            tier: dict(zip([
                "min_nights", "max_days_each_side",
                "max_gap_days", "max_fractional_error"
            ], values))
            for tier, values in SELECTIONS.items()
        },
        "george_version": getattr(george, "__version__", "unknown")
    }

    (output / "gp_settings.json").write_text(json.dumps(settings, indent=2))

    plot_uncertainties(long, output / "gp_fractional_uncertainty.png")
    plot_comparison(summary, output / "selection_comparison.png")

    print("\nPhotometric selection before mangling")
    print(summary.round(1).to_string(index=False))

    print("\nHighest qualifying spectrum tier")
    print(wide["candidate_tier"].value_counts().to_string())

    print(f"\nSpectra ready for mangling: "
          f"{wide['ready_for_mangling'].sum():,}/{len(wide):,}")

    print(f"Spectra with pending visual review: "
          f"{wide['visual_review_pending'].sum():,}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--sn")
    parser.add_argument("--max-sne", type=int)
    parser.add_argument("--gold-plots", type=int, default=10)
    parser.add_argument("--all-plots", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--replace-production", action="store_true")

    args = parser.parse_args()

    if args.max_sne is not None and args.max_sne < 1:
        parser.error("--max-sne must be positive")

    if args.gold_plots < 0:
        parser.error("--gold-plots cannot be negative")

    root = args.project / "results/riddler"
    root.mkdir(parents=True, exist_ok=True)

    partial = args.sn is not None or args.max_sne is not None
    destination = root / ("gp_photometry_test" if partial else "gp_photometry")

    if not partial and destination.exists() and not args.replace_production:
        parser.error("Back up the existing GP results and use --replace-production")

    # Keep the previous results intact until the new analysis has completed.
    output = Path(tempfile.mkdtemp(prefix=".gp_photometry_", dir=root))
    backup = output.with_name(output.name + "_previous")

    try:
        run(args, output)

        if destination.exists():
            destination.rename(backup)

        try:
            output.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise

        if backup.exists():
            shutil.rmtree(backup)

    finally:
        if output.exists():
            shutil.rmtree(output)

    print(f"\nResults: {destination}")


if __name__ == "__main__":
    main()