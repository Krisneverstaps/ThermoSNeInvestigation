"""Estimate first light and provisional RIDDLER explosion-time priors.

Miller et al. (2020), Eq. 3: t_rise = 21.41 + 1.62*x1 (rest-frame days),
calibrated primarily for normal SNe Ia, with an alpha=2 early-rise prior.
The relation estimates FIRST OPTICAL LIGHT, not the physical explosion date.

The explosion-time interval is a deliberately broad, provisional UNIFORM prior,
NOT a measured confidence interval. It allows an uncertain first-light estimate
and a possible earlier explosion (dark phase).

Run from the project folder:
    python current/estimate_first_light.py
    python current/estimate_first_light.py --sn ZTF19aatlmbo
    python current/estimate_first_light.py --help

Outputs in results/riddler/first_light/:
    sn_first_light_estimates.csv
    accepted_spectra_first_light.csv
    riddler_explosion_priors.csv

"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
RISE_INTERCEPT = 21.41        # Miller et al. (2020), Eq. 3, rest-frame days
RISE_SLOPE = 1.62            # Rest-frame days per unit SALT2 x1
INTERCEPT_ERR = 0.03
SLOPE_ERR = 0.03
INTRINSIC_SCATTER = 0.81    # Published residual scatter, rest-frame days

# Provisional assumptions, not inferred/calibrated by Miller et al.
MIN_PRIOR_HALF_WIDTH_REST_D = 5.0
REVIEW_PRIOR_HALF_WIDTH_REST_D = 10.0
PRIOR_SIGMA_MULTIPLIER = 2.0
DARK_PHASE_ALLOWANCE_REST_D = 3.0
MODEL_AGE_MIN_REST_D = 5.0
MODEL_AGE_MAX_REST_D = 30.0


def read_table(file):
    if not file.is_file():
        raise FileNotFoundError(f"Missing {file}")
    return pd.read_csv(file)


def add_note(frame, mask, message, column="review_note"):
    """Append a semicolon-separated diagnostic to selected rows."""
    mask = pd.Series(mask, index=frame.index).fillna(False).astype(bool)
    if not mask.any():
        return
    current = frame.loc[mask, column].fillna("").astype(str)
    frame.loc[mask, column] = current.where(current.eq(""), current + "; ") + message


def make_explosion_priors(objects, accepted, *, min_half_width, review_half_width,
                          nsigma, dark_phase, model_age_min, model_age_max,
                          use_detection_bounds=True):
    """Create broad observational priors and their RIDDLER-age intersections.

    Timing is in OBSERVER-FRAME MJD unless a column explicitly says rest_d.
    A 5–30 d model age is a REST-FRAME duration, hence the factor (1+z).
    """
    objects = objects.copy()
    objects["prior_review_note"] = ""

    x1 = objects["x1"]
    x1_err = objects["x1_err"]
    t0_err = objects["t0_err"]
    valid = np.isfinite(objects["first_light_mjd"]) & np.isfinite(objects["z"])
    extraordinary_x1 = x1.abs() > 2.0
    boundary_x1 = np.isclose(x1.abs(), 5.0, atol=1e-6)
    uncertain_x1 = x1_err.isna() | (x1_err >= 1.0)
    uncertain_t0 = t0_err.isna() | (t0_err >= 2.0)

    low_fitprob = pd.Series(False, index=objects.index)
    if "fitprob" in objects:
        low_fitprob = (objects["fitprob"] < 0.01).fillna(False)

    add_note(objects, extraordinary_x1, "|x1| > 2; extrapolated Miller relation", "prior_review_note")
    add_note(objects, boundary_x1, "|x1| approximately 5; possible SALT2 fit boundary", "prior_review_note")
    add_note(objects, uncertain_x1, "large/missing x1 uncertainty", "prior_review_note")
    add_note(objects, uncertain_t0, "large/missing t0 uncertainty", "prior_review_note")
    add_note(objects, low_fitprob, "SALT2 fitprob < 0.01", "prior_review_note")
    add_note(objects, objects["first_detection_before_prior"],
             "significant detection predates Miller first light", "prior_review_note")

    # DR3 flag meanings are NOT inferred here; preserve their values for review.
    objects["prior_review_required"] = objects["prior_review_note"].ne("")
    frame_factor = 1.0 + objects["z"]
    base_half_width_rest = pd.Series(min_half_width, index=objects.index, dtype=float)
    base_half_width_rest.loc[objects["prior_review_required"]] = review_half_width
    floor_width_obs = base_half_width_rest * frame_factor
    formal_width_obs = nsigma * objects["first_light_uncertainty_obs_d"]

    # Missing formal uncertainties: retain the configurable width floor.
    half_width_obs = pd.Series(np.fmax(floor_width_obs, formal_width_obs), index=objects.index)
    half_width_obs = half_width_obs.where(valid)
    objects["prior_half_width_obs_d"] = half_width_obs
    objects["dark_phase_allowance_rest_d"] = dark_phase

    # Possible explosion can precede first optical light by up to 'dark_phase'
    # IN ADDITION TO the symmetric uncertainty allowance. It is a pragmatic
    # buffer, not a constraint on the actual astrophysical dark-phase duration.
    objects["provisional_explosion_mjd_min"] = (
        objects["first_light_mjd"] - half_width_obs - dark_phase * frame_factor
    )
    objects["provisional_explosion_mjd_max"] = (
        objects["first_light_mjd"] + half_width_obs
    )

    # Earliest reliable detection must be after the physical explosion.
    # This applies only if GP detections correspond to the *same* SN event.
    detection = pd.to_numeric(objects["first_gr_detection_mjd"], errors="coerce")
    prior_late = objects["provisional_explosion_mjd_max"]
    objects["detection_upper_bound_applied"] = (
        use_detection_bounds & valid & detection.notna() & (detection < prior_late)
    )
    if use_detection_bounds:
        objects["provisional_explosion_mjd_max"] = np.fmin(prior_late, detection)
    # For a strong Miller discrepancy, also ensure the prior has a range BEFORE
    # that detection. (Do not discard spectra or pretend the Miller prior is true.)
    objects["detection_lower_bound_extended"] = (
        use_detection_bounds & valid & detection.notna() &
        (detection - dark_phase * frame_factor < objects["provisional_explosion_mjd_min"])
    )
    if use_detection_bounds:
        objects["provisional_explosion_mjd_min"] = np.fmin(
            objects["provisional_explosion_mjd_min"],
            detection - dark_phase * frame_factor
        )
    add_note(objects, objects["detection_lower_bound_extended"],
             "prior extended earlier to accommodate observed detection", "prior_review_note")

    # All accepted spectra of a single SN must fall in the model-age domain
    # for ONE common explosion epoch:
    #   t_explosion >= max(spec_mjd - (1+z)*model_age_max)
    #   t_explosion <= min(spec_mjd - (1+z)*model_age_min)
    work = accepted[["sn_name", "spec_mjd"]].copy()
    work["spec_mjd"] = pd.to_numeric(work["spec_mjd"], errors="coerce")
    epochs = work.groupby("sn_name")["spec_mjd"].agg(
        n_accepted_spectra="size", n_valid_epochs="count",
        earliest_accepted_spec_mjd="min", latest_accepted_spec_mjd="max"
    ).reset_index()
    objects = objects.merge(epochs, on="sn_name", how="left", validate="one_to_one")
    objects["n_accepted_spectra"] = objects["n_accepted_spectra"].fillna(0).astype(int)
    objects["n_valid_epochs"] = objects["n_valid_epochs"].fillna(0).astype(int)
    objects["model_explosion_mjd_min"] = (
        objects["latest_accepted_spec_mjd"] - model_age_max * frame_factor
    )
    objects["model_explosion_mjd_max"] = (
        objects["earliest_accepted_spec_mjd"] - model_age_min * frame_factor
    )

    # Keep original proposed range separately. Only intersect for objects
    # with real, valid accepted spectral dates.
    has_epochs = ((objects["n_accepted_spectra"] > 0) &
                  (objects["n_valid_epochs"] == objects["n_accepted_spectra"]))
    intersection_min = np.fmax(objects["provisional_explosion_mjd_min"],
                               objects["model_explosion_mjd_min"])
    intersection_max = np.fmin(objects["provisional_explosion_mjd_max"],
                               objects["model_explosion_mjd_max"])
    overlap = valid & has_epochs & (intersection_min < intersection_max)

    objects["explosion_mjd_min"] = intersection_min.where(overlap)
    objects["explosion_mjd_max"] = intersection_max.where(overlap)
    objects["model_age_compatible"] = overlap
    objects["prior_width_rest_d"] = (
        (intersection_max - intersection_min) / frame_factor
    ).where(overlap)
    objects["narrow_model_prior"] = overlap & (objects["prior_width_rest_d"] < 2.0)
    objects["model_prior_truncated"] = overlap & (
        (intersection_min > objects["provisional_explosion_mjd_min"] + 1e-8) |
        (intersection_max < objects["provisional_explosion_mjd_max"] - 1e-8)
    )

    objects["prior_review_required"] = (
        objects["prior_review_required"] |
        objects["model_prior_truncated"] |
        objects["narrow_model_prior"] |
        (has_epochs & ~overlap)
    )
    add_note(objects, objects["model_prior_truncated"],
             "observational prior clipped by model-age domain", "prior_review_note")
    add_note(objects, objects["narrow_model_prior"],
             "common model-compatible prior narrower than 2 rest-frame days", "prior_review_note")
    add_note(objects, has_epochs & ~overlap & valid,
             "no common prior fits all spectra in model-age domain", "prior_review_note")
    add_note(objects, ~has_epochs & valid,
             "no accepted spectra or missing spectral dates", "prior_review_note")
    objects["prior_status"] = "valid_provisional"
    objects.loc[objects["prior_review_required"] & overlap, "prior_status"] = "valid_provisional_review"
    objects.loc[~has_epochs, "prior_status"] = "no_accepted_spectra_or_missing_epochs"
    objects.loc[has_epochs & ~overlap, "prior_status"] = "no_model_compatible_prior"
    objects.loc[~valid, "prior_status"] = "invalid_first_light_estimate"
    return objects


def estimate(project, *, min_half_width=MIN_PRIOR_HALF_WIDTH_REST_D,
             review_half_width=REVIEW_PRIOR_HALF_WIDTH_REST_D,
             nsigma=PRIOR_SIGMA_MULTIPLIER,
             dark_phase=DARK_PHASE_ALLOWANCE_REST_D,
             model_age_min=MODEL_AGE_MIN_REST_D,
             model_age_max=MODEL_AGE_MAX_REST_D,
             use_detection_bounds=True):
    if not (0 < min_half_width <= review_half_width and nsigma > 0 and
            dark_phase >= 0 and 0 <= model_age_min < model_age_max):
        raise ValueError("Invalid prior/model-age settings; see --help")

    results = project / "results"
    gp = read_table(results / "riddler/gp_photometry/gp_at_spectral_epochs_wide.csv")
    sne = read_table(results / "sn_catalogue.csv")
    required = {"sn_name", "z", "t0", "x1"}
    if required - set(sne.columns):
        raise ValueError(f"SN catalogue is missing: {sorted(required - set(sne.columns))}")
    gp_needed = {"sn_name", "spec_name", "spec_mjd", "phase"}
    if gp_needed - set(gp.columns):
        raise ValueError(f"GP spectral table missing: {sorted(gp_needed - set(gp.columns))}")
    if sne["sn_name"].duplicated().any():
        raise ValueError("Repeated SN names in sn_catalogue.csv")
    if gp.duplicated(["sn_name", "spec_name"]).any():
        raise ValueError("Repeated SN/spectrum entries in GP results")

    columns = ["sn_name", "z", "t0", "x1"]
    for optional in ("x1_err", "t0_err", "fitquality_flag", "lccoverage_flag", "fitprob"):
        if optional not in sne.columns:
            sne[optional] = np.nan
        columns.append(optional)
    objects = gp[["sn_name"]].drop_duplicates().merge(
        sne[columns], on="sn_name", how="left", validate="one_to_one"
    )
    for column in columns[1:]:
        objects[column] = pd.to_numeric(objects[column], errors="coerce")

    z, x1, t0 = objects["z"], objects["x1"], objects["t0"]
    valid = np.isfinite(z) & (z >= 0) & np.isfinite(t0) & np.isfinite(x1)
    rise = RISE_INTERCEPT + RISE_SLOPE * x1
    valid &= rise > 0
    objects["rise_time_rest_d"] = rise.where(valid)
    objects["first_light_mjd"] = (t0 - (1 + z) * rise).where(valid)

    x1_err, t0_err = objects["x1_err"], objects["t0_err"]
    errors_valid = valid & x1_err.notna() & t0_err.notna() & (x1_err >= 0) & (t0_err >= 0)
    rise_variance = (INTRINSIC_SCATTER**2 + INTERCEPT_ERR**2 +
                     (SLOPE_ERR * x1)**2 + (RISE_SLOPE * x1_err)**2)
    objects["rise_uncertainty_rest_d"] = np.sqrt(rise_variance).where(errors_valid)
    objects["first_light_uncertainty_obs_d"] = np.sqrt(
        t0_err**2 + (1 + z)**2 * rise_variance
    ).where(errors_valid)

    objects["review_note"] = ""
    add_note(objects, ~valid, "Missing/invalid z, t0 or x1")
    add_note(objects, valid & ~errors_valid, "Incomplete SALT2 uncertainties")
    add_note(objects, valid & (x1.abs() > 2), "x1 outside approximate Miller fit range")

    night_file = results / "riddler/gp_photometry/gp_nightly_photometry.csv"
    if night_file.exists():
        night = read_table(night_file)
        needed = {"sn_name", "mjd", "phase", "band", "is_detection"}
        if not needed - set(night.columns):
            detected = night["is_detection"].astype(str).str.lower().eq("true")
            phase = pd.to_numeric(night["phase"], errors="coerce")
            early = night.loc[detected & night["band"].isin(["g", "r"]) &
                              phase.between(-40, 0, inclusive="left")].copy()
            early["mjd"] = pd.to_numeric(early["mjd"], errors="coerce")
            first = early.groupby("sn_name")["mjd"].min().rename("first_gr_detection_mjd")
            objects = objects.merge(first, on="sn_name", how="left", validate="one_to_one")
    if "first_gr_detection_mjd" not in objects.columns:
        objects["first_gr_detection_mjd"] = np.nan
    objects["first_detection_before_prior"] = (
        objects["first_gr_detection_mjd"] < objects["first_light_mjd"]
    ).fillna(False)

    mangling = read_table(results / "riddler/spectral_mangling_explicit_padding/mangling_summary.csv")
    accepted = mangling.loc[mangling["status"] == "ok", ["sn_name", "spec_name"]].copy()
    if accepted.duplicated(["sn_name", "spec_name"]).any():
        raise ValueError("Repeated accepted SN/spectrum entries in mangling summary")
    accepted = accepted.merge(
        gp[["sn_name", "spec_name", "spec_mjd", "phase"]],
        on=["sn_name", "spec_name"], how="left", validate="one_to_one"
    )
    accepted["spec_mjd"] = pd.to_numeric(accepted["spec_mjd"], errors="coerce")

    objects = make_explosion_priors(
        objects, accepted, min_half_width=min_half_width,
        review_half_width=review_half_width, nsigma=nsigma,
        dark_phase=dark_phase, model_age_min=model_age_min,
        model_age_max=model_age_max, use_detection_bounds=use_detection_bounds
    )

    attach = ["sn_name", "z", "x1", "rise_time_rest_d", "rise_uncertainty_rest_d",
              "first_light_mjd", "first_light_uncertainty_obs_d", "review_note",
              "provisional_explosion_mjd_min", "provisional_explosion_mjd_max",
              "model_explosion_mjd_min", "model_explosion_mjd_max",
              "explosion_mjd_min", "explosion_mjd_max", "prior_status", "prior_review_note"]
    accepted = accepted.merge(objects[attach], on="sn_name", how="left", validate="many_to_one")
    factor = 1 + accepted["z"]
    accepted["age_since_first_light_rest_d"] = (
        accepted["spec_mjd"] - accepted["first_light_mjd"]
    ) / factor
    accepted["age_uncertainty_rest_d"] = accepted["first_light_uncertainty_obs_d"] / factor
    accepted["age_at_prior_midpoint_rest_d"] = (
        accepted["spec_mjd"] - (accepted["explosion_mjd_min"] + accepted["explosion_mjd_max"]) / 2
    ) / factor
    accepted["age_min_in_prior_rest_d"] = (
        accepted["spec_mjd"] - accepted["explosion_mjd_max"]
    ) / factor
    accepted["age_max_in_prior_rest_d"] = (
        accepted["spec_mjd"] - accepted["explosion_mjd_min"]
    ) / factor

    out = results / "riddler/first_light"
    out.mkdir(parents=True, exist_ok=True)
    objects.to_csv(out / "sn_first_light_estimates.csv", index=False)
    accepted.to_csv(out / "accepted_spectra_first_light.csv", index=False)
    priors = objects.loc[objects["n_accepted_spectra"] > 0, [
        "sn_name", "z", "x1", "t0", "first_light_mjd", "first_light_uncertainty_obs_d",
        "first_gr_detection_mjd", "n_accepted_spectra",
        "provisional_explosion_mjd_min", "provisional_explosion_mjd_max",
        "model_explosion_mjd_min", "model_explosion_mjd_max",
        "explosion_mjd_min", "explosion_mjd_max", "model_age_compatible",
        "model_prior_truncated", "prior_width_rest_d", "narrow_model_prior",
        "detection_upper_bound_applied", "detection_lower_bound_extended",
        "prior_review_required", "prior_status", "prior_review_note"
    ]].copy()
    priors.to_csv(out / "riddler_explosion_priors.csv", index=False)
    settings = (
        "PROVISIONAL RIDDLER EXPLOSION-TIME PRIORS\n"
        "Miller et al. (2020), Eq. 3: optical first light (not physical explosion).\n"
        "The resulting bounds are assumptions for a UNIFORM prior, not a confidence interval.\n"
        f"Minimum half-width: {min_half_width} rest-frame days\n"
        f"Review-case minimum half-width: {review_half_width} rest-frame days\n"
        f"First-light sigma multiplier: {nsigma}\n"
        f"Additional earlier-explosion allowance: {dark_phase} rest-frame days\n"
        f"Photometric detection bound enabled: {use_detection_bounds}\n"
        "Detection bound assumes a significant detection belongs to the same SN event.\n"
        f"Emulator rest-frame spectral-age window: {model_age_min}--{model_age_max} days\n"
        "Model-compatible priors are intersections, not observational constraints.\n"
        "Empty intersections are left blank and must be reviewed; never force a fit.\n"
        "DR3 fitquality_flag and lccoverage_flag are retained without interpreting 0/1.\n"
        "Review flags are NOT object exclusion cuts.\n"
    )
    (out / "first_light_prior_settings.txt").write_text(settings, encoding="utf-8")

    print(f"GP working sample: {len(objects)} SNe")
    print(f"First-light estimates: {objects['first_light_mjd'].notna().sum()}")
    print(f"Complete formal uncertainties: {objects['first_light_uncertainty_obs_d'].notna().sum()}")
    print(f"First g/r detection before Miller first-light estimate: {objects['first_detection_before_prior'].sum()}")
    print(f"Accepted padded spectra: {len(accepted)} ({len(priors)} SNe)")
    print(f"SNe with provisional, age-compatible RIDDLER priors: {priors['model_age_compatible'].sum()}/{len(priors)}")
    print(f"SNe whose priors were clipped by model-age range: {priors['model_prior_truncated'].sum()}")
    print(f"SNe whose common prior is narrower than 2 rest-frame days: {priors['narrow_model_prior'].sum()}")
    print(f"SNe flagged for prior review: {priors['prior_review_required'].sum()}")
    print("\nPRIOR STATUS:")
    print(priors["prior_status"].value_counts(dropna=False).to_string())
    print("\nFlagged examples:")
    print(priors.loc[priors["prior_review_required"],
                     ["sn_name", "x1", "explosion_mjd_min", "explosion_mjd_max",
                      "prior_status", "prior_review_note"]].head(12).to_string(index=False))
    print(f"\nSaved to {out}")
    return objects, accepted, out


def plot_sn(name, objects, accepted, out, project):
    import matplotlib.pyplot as plt
    chosen = objects.loc[objects["sn_name"] == name]
    if chosen.empty or not np.isfinite(chosen.iloc[0]["first_light_mjd"]):
        raise ValueError(f"No first-light estimate for {name}")
    row = chosen.iloc[0]
    phot = read_table(project / "results/riddler/gp_photometry/gp_nightly_photometry.csv")
    phot = phot.loc[phot["sn_name"] == name].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    for band, colour in [("g", "tab:green"), ("r", "tab:red")]:
        data = phot.loc[phot["band"] == band]
        if not data.empty:
            ax.errorbar(data["phase"], data["flux"], yerr=data["flux_err"],
                        fmt=".", ms=4, color=colour, alpha=0.65, label=f"ZTF {band}")
    first_phase = -float(row["rise_time_rest_d"])
    ax.axvline(first_phase, color="black", ls="--", label="Miller first-light estimate")
    if np.isfinite(row["rise_uncertainty_rest_d"]):
        ax.axvspan(first_phase - row["rise_uncertainty_rest_d"],
                   first_phase + row["rise_uncertainty_rest_d"], color="0.7",
                   alpha=0.25, label="Approx. 1-sigma first-light interval")
    if np.isfinite(row["explosion_mjd_min"]):
        a = (row["explosion_mjd_min"] - row["t0"]) / (1 + row["z"])
        b = (row["explosion_mjd_max"] - row["t0"]) / (1 + row["z"])
        ax.axvspan(a, b, color="tab:blue", alpha=0.17,
                   label="Provisional RIDDLER explosion prior")
    spectra = accepted.loc[accepted["sn_name"] == name]
    for phase in spectra["phase"].dropna():
        ax.axvline(phase, color="0.5", alpha=0.3, lw=0.8)
    ax.set(xlabel="Rest-frame days from SALT2 maximum", ylabel="Nightly flux (ZP 30)",
           title=f"{name}: first light and provisional explosion prior", xlim=(-40, 8))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out / f"{name}_first_light.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--sn", help="Also plot one SN against its early photometry")
    parser.add_argument("--min-half-width", type=float, default=MIN_PRIOR_HALF_WIDTH_REST_D,
                        help="Minimum symmetric explosion-prior half-width in rest-frame days")
    parser.add_argument("--review-half-width", type=float, default=REVIEW_PRIOR_HALF_WIDTH_REST_D,
                        help="Minimum half-width for SALT2/photometry review cases (rest-frame days)")
    parser.add_argument("--sigma", type=float, default=PRIOR_SIGMA_MULTIPLIER,
                        help="Multiply the estimated first-light error to form prior half-width")
    parser.add_argument("--dark-phase", type=float, default=DARK_PHASE_ALLOWANCE_REST_D,
                        help="Additional early-explosion allowance (rest-frame days; assumption)")
    parser.add_argument("--model-age-min", type=float, default=MODEL_AGE_MIN_REST_D,
                        help="Minimum rest-frame age supported by selected RIDDLER emulator")
    parser.add_argument("--model-age-max", type=float, default=MODEL_AGE_MAX_REST_D,
                        help="Maximum rest-frame age supported by selected RIDDLER emulator")
    parser.add_argument("--ignore-detection-bounds", action="store_true",
                        help="Flag early detections but do not use them as explosion-date bounds")
    args = parser.parse_args()
    objects, accepted, out = estimate(
        args.project, min_half_width=args.min_half_width,
        review_half_width=args.review_half_width, nsigma=args.sigma,
        dark_phase=args.dark_phase, model_age_min=args.model_age_min,
        model_age_max=args.model_age_max,
        use_detection_bounds=not args.ignore_detection_bounds
    )
    if args.sn:
        plot_sn(args.sn, objects, accepted, out, args.project)


if __name__ == "__main__":
    main()
