"""Estimate first light and provisional RIDDLER explosion-time priors.

Miller et al. (2020), Eq. 3:
    t_rise = 21.41 + 1.62*x1

The relation estimates first optical light. Explosion-time priors are calculated independently of
spectroscopy, then intersected with the RIDDLER age domain for each tier.

Run:
    python current/estimate_first_light.py
    python current/estimate_first_light.py --sn ZTF18aamvfeb
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]

TIERS = ("gold", "silver", "bronze")
MIN_SEPARATION = {"gold": 3, "silver": 2, "bronze": 1}

# Miller et al. (2020), Eq. 3, rest-frame days
RISE_INTERCEPT = 21.41
RISE_SLOPE = 1.62
INTERCEPT_ERR = 0.03
SLOPE_ERR = 0.03
INTRINSIC_SCATTER = 0.81

# Provisional observational prior assumptions, rest-frame days
MIN_PRIOR_HALF_WIDTH = 5.0
REVIEW_PRIOR_HALF_WIDTH = 10.0
PRIOR_SIGMA = 2.0
DARK_PHASE = 3.0

# RIDDLER training domain, rest-frame days after explosion
MODEL_AGE_MIN = 5.0
MODEL_AGE_MAX = 30.0


def is_true(value):
    return str(value).strip().lower() == "true"


def add_note(frame, mask, message, column="prior_review_note"):
    mask = pd.Series(mask, index=frame.index).fillna(False)
    current = frame.loc[mask, column].fillna("").astype(str)
    frame.loc[mask, column] = (current.where(current.eq(""), current + "; ") + message)


def load_sample(project):
    results = project / "results"
    gp_dir = results / "riddler/gp_photometry_final"
    gp = pd.read_csv(gp_dir / "gp_at_spectral_epochs_wide.csv")
    nightly = pd.read_csv(gp_dir / "gp_nightly_photometry.csv")
    sne = pd.read_csv(results / "sn_catalogue.csv")
    active = pd.read_csv(results / "selections/spectra_minimum.csv")
    mangling = pd.read_csv(results / "riddler/spectral_mangling_final/mangling_summary.csv")
    keys = ["sn_name", "spec_name"]
    identity = keys + ["classification"]
    if sne["sn_name"].duplicated().any():
        raise ValueError("Repeated SN names in catalogue")
    for table in (gp, active, mangling):
        if table.duplicated(keys).any() or table[identity].isna().any().any():
            raise ValueError("Invalid or repeated spectral identifiers/classifications")

    # Ensure all stages belong to the active population.
    ready = gp["ready_for_mangling"].map(is_true)
    for left, right, label in [(gp, active, "GP/selection"), (mangling, gp.loc[ready], "mangling/GP")]:
        if not left[identity].sort_values(keys).reset_index(drop=True).equals(
            right[identity].sort_values(keys).reset_index(drop=True)
        ):
            raise ValueError(f"Population mismatch: {label}")
    if not nightly["sn_name"].isin(gp["sn_name"]).all():
        raise ValueError("Nightly photometry contains objects outside GP sample")
    numeric = ["z", "t0", "x1", "x1_err", "t0_err", "fitquality_flag", "lccoverage_flag", "fitprob"]
    for col in numeric[3:]:
        if col not in sne:
            sne[col] = np.nan
    objects = gp[["sn_name"]].drop_duplicates().merge(
        sne[["sn_name", "classification", *numeric]], on="sn_name",
        how="left", validate="one_to_one")
    for col in numeric:
        objects[col] = pd.to_numeric(objects[col], errors="coerce")
    objects["classification"] = objects["classification"].astype("string").str.strip()

    # Retain the redshift and maximum epoch used in the GP phase calculation.
    check = gp[["sn_name", "z", "t0", "classification"]].merge(
        objects[["sn_name", "z", "t0", "classification"]], on="sn_name",
        how="left", suffixes=("_gp", "_catalogue"), validate="many_to_one")
    for col, tolerance in [("z", 1e-10), ("t0", 1e-6)]:
        if not np.isclose(check[f"{col}_gp"], check[f"{col}_catalogue"], rtol=0, atol=tolerance).all():
            raise ValueError(f"Inconsistent {col} in GP and SN catalogues")
    if not check["classification_gp"].eq(check["classification_catalogue"]).fillna(False).all():
        raise ValueError("Inconsistent GP and catalogue classifications")
    accepted = mangling.loc[mangling["status"].eq("ok")].copy()
    if accepted.empty:
        raise ValueError("No successfully calibrated spectra")
    flags = [f"eligible_{tier}" for tier in TIERS]
    fields = keys + ["spec_mjd", "phase", "z", "t0"] + flags
    check = accepted[fields].merge(gp[fields], on=keys, how="left",
                                   suffixes=("_mangled", "_gp"), validate="one_to_one")
    for col, tolerance in [("spec_mjd", 1e-6), ("phase", 1e-6), ("z", 1e-10), ("t0", 1e-6)]:
        if not np.isclose(check[f"{col}_mangled"], check[f"{col}_gp"], rtol=0, atol=tolerance).all():
            raise ValueError(f"Inconsistent spectral metadata: {col}")
    for col in flags:
        if not check[f"{col}_mangled"].map(is_true).eq(check[f"{col}_gp"].map(is_true)).all():
            raise ValueError(f"Inconsistent {col} selection")
        accepted[col] = accepted[col].map(is_true)
    for higher, lower in zip(TIERS[:-1], TIERS[1:]):
        if (accepted[f"eligible_{higher}"] & ~accepted[f"eligible_{lower}"]).any():
            raise ValueError(f"{higher} is not a subset of {lower}")
    if not accepted["eligible_bronze"].all():
        raise ValueError("Calibrated spectra outside bronze selection")
    phase = (accepted["spec_mjd"] - accepted["t0"]) / (1 + accepted["z"])
    if not np.isclose(phase, accepted["phase"], rtol=0, atol=1e-4).all():
        raise ValueError("Inconsistent rest-frame spectral phases")
    return objects, accepted, nightly


def estimate_first_light(objects, nightly):
    objects = objects.copy()
    z = objects["z"]
    t0 = objects["t0"]
    x1 = objects["x1"]
    rise = RISE_INTERCEPT + RISE_SLOPE * x1
    valid = (np.isfinite(z) & z.gt(0) & np.isfinite(t0) & np.isfinite(x1) & rise.gt(0))
    objects["rise_time_rest_d"] = rise.where(valid)

    # Convert the rest-frame rise time into observer-frame days.
    objects["first_light_mjd"] = (t0 - (1 + z) * rise).where(valid)
    x1_err = objects["x1_err"]
    t0_err = objects["t0_err"]
    valid_errors = (valid & np.isfinite(x1_err) & x1_err.ge(0) & np.isfinite(t0_err) & t0_err.ge(0))

    # Propagate the Miller relation scatter and SALT2 uncertainties.
    # Parameter covariances are not included.
    rise_variance = (
        INTRINSIC_SCATTER**2
        + INTERCEPT_ERR**2
        + (SLOPE_ERR * x1)**2
        + (RISE_SLOPE * x1_err)**2
    )
    objects["rise_uncertainty_rest_d"] = (np.sqrt(rise_variance).where(valid_errors))
    objects["first_light_uncertainty_obs_d"] = np.sqrt(
        t0_err**2 + (1 + z)**2 * rise_variance
    ).where(valid_errors)

    # Find the earliest significant pre-maximum g or r detection.
    # Use the quality-filtered nightly photometry, including measurements
    # outside the GP training range.
    detected = nightly["is_detection"].map(is_true)
    phase = pd.to_numeric(nightly["phase"], errors="coerce")
    mjd = pd.to_numeric(nightly["mjd"], errors="coerce")
    early = nightly.loc[
        detected
        & nightly["band"].isin(["g", "r"])
        & phase.between(-40, 0, inclusive="left")
        & np.isfinite(mjd)
    ].copy()
    early["mjd"] = mjd.loc[early.index]
    first = early.groupby("sn_name")["mjd"].min()
    objects["first_gr_detection_mjd"] = objects["sn_name"].map(first)
    objects["first_detection_before_prior"] = (
        objects["first_gr_detection_mjd"] < objects["first_light_mjd"]
    )
    objects["review_note"] = ""
    add_note(objects, ~valid, "Missing or invalid z, t0 or x1", "review_note")
    add_note(objects, valid & ~valid_errors, "Incomplete SALT2 uncertainties", "review_note")
    add_note(objects, valid & x1.abs().gt(2), "x1 outside approximate Miller fit range", "review_note")
    return objects


def observational_priors(objects, args):
    objects = objects.copy()
    valid = np.isfinite(objects["first_light_mjd"])
    factor = 1 + objects["z"]
    objects["prior_review_note"] = ""

    # The Miller relation is primarily calibrated for normal SNe Ia.
    x1, x1_err, t0_err = objects["x1"], objects["x1_err"], objects["t0_err"]
    flags = [
        (x1.abs().gt(2), "|x1| > 2; extrapolated Miller relation"),
        (np.isclose(x1.abs(), 5, atol=1e-6), "|x1| approximately 5; possible SALT2 fit boundary"),
        (~np.isfinite(x1_err) | x1_err.lt(0) | x1_err.ge(1), "large or missing x1 uncertainty"),
        (~np.isfinite(t0_err) | t0_err.lt(0) | t0_err.ge(2), "large or missing t0 uncertainty"),
        (objects["fitprob"].lt(0.01), "SALT2 fitprob < 0.01"),
        (objects["first_detection_before_prior"], "significant detection predates Miller first light")
    ]
    for mask, message in flags:
        add_note(objects, mask, message)
    flagged = objects["prior_review_note"].ne("")
    half_width_rest = np.where(flagged, args.review_half_width, args.min_half_width)

    # Adopt broad prior widths rather than treating the empirical
    # first-light relation as a precise explosion-time measurement.
    half_width_obs = np.fmax(
        half_width_rest * factor,
        args.sigma * objects["first_light_uncertainty_obs_d"]
    )
    objects["prior_half_width_obs_d"] = half_width_obs.where(valid)
    objects["dark_phase_allowance_rest_d"] = args.dark_phase

    # The explosion may precede first optical light due to photon diffusion.
    lower = (objects["first_light_mjd"] - half_width_obs - args.dark_phase * factor)
    upper = objects["first_light_mjd"] + half_width_obs
    detection = objects["first_gr_detection_mjd"]
    use_detection = not args.ignore_detection_bounds
    objects["detection_upper_bound_applied"] = (
        valid & detection.notna()
        & detection.lt(upper) & use_detection
    )
    objects["detection_lower_bound_extended"] = (
        valid & detection.notna()
        & (detection - args.dark_phase * factor).lt(lower)
        & use_detection
    )
    if use_detection:
        # A genuine SN detection must occur after the explosion.
        upper = np.fmin(upper, detection)

        # Allow an earlier explosion if the Miller estimate conflicts
        # with observed detections. Such cases require visual review.
        lower = np.fmin(lower, detection - args.dark_phase * factor)
    add_note(
        objects, objects["detection_lower_bound_extended"],
        "prior extended earlier to accommodate observed detection"
    )
    objects["provisional_explosion_mjd_min"] = lower.where(valid)
    objects["provisional_explosion_mjd_max"] = upper.where(valid)
    objects["observational_prior_width_rest_d"] = ((upper - lower) / factor).where(valid)
    objects["prior_review_required"] = (objects["prior_review_note"].ne("") | ~valid)
    return objects


def model_priors(objects, spectra, tier, args):
    priors = objects.copy()
    epochs = spectra.groupby("sn_name").agg(
        n_accepted_spectra=("spec_mjd", "size"),
        earliest_accepted_spec_mjd=("spec_mjd", "min"),
        latest_accepted_spec_mjd=("spec_mjd", "max"),
        earliest_phase=("phase", "min"),
        latest_phase=("phase", "max")
    ).reset_index()
    priors = priors.merge(epochs, on="sn_name", how="inner", validate="one_to_one")
    priors["tier"] = tier
    factor = 1 + priors["z"]
    priors["spectral_span_rest_d"] = (priors["latest_phase"] - priors["earliest_phase"])
    priors["multi_epoch_candidate"] = (
        priors["n_accepted_spectra"].ge(2)
        & priors["spectral_span_rest_d"].ge(MIN_SEPARATION[tier])
    )

    # The latest spectrum limits how early the explosion can occur.
    # The earliest spectrum limits how late the explosion can occur.
    priors["model_explosion_mjd_min"] = (priors["latest_accepted_spec_mjd"] - args.model_age_max * factor)
    priors["model_explosion_mjd_max"] = (priors["earliest_accepted_spec_mjd"] - args.model_age_min * factor)

    # Intersect the observational prior with the emulator age domain.
    lower = np.maximum(priors["provisional_explosion_mjd_min"], priors["model_explosion_mjd_min"])
    upper = np.minimum(priors["provisional_explosion_mjd_max"], priors["model_explosion_mjd_max"])
    valid = np.isfinite(priors["first_light_mjd"])
    compatible = (valid & np.isfinite(lower) & np.isfinite(upper) & lower.lt(upper))
    priors["explosion_mjd_min"] = lower.where(compatible)
    priors["explosion_mjd_max"] = upper.where(compatible)
    priors["model_age_compatible"] = compatible
    priors["prior_width_rest_d"] = ((upper - lower) / factor).where(compatible)
    priors["narrow_model_prior"] = (compatible & priors["prior_width_rest_d"].lt(2))
    priors["model_prior_truncated"] = compatible & (
        lower.gt(priors["provisional_explosion_mjd_min"] + 1e-8)
        | upper.lt(priors["provisional_explosion_mjd_max"] - 1e-8)
    )
    priors["compatible_multi_epoch"] = (compatible & priors["multi_epoch_candidate"])
    add_note(priors, priors["model_prior_truncated"], "observational prior clipped by model-age domain")
    add_note(
        priors, priors["narrow_model_prior"],
        "common model-compatible prior narrower than 2 rest-frame days"
    )
    add_note(priors, valid & ~compatible, "no common prior fits all spectra in model-age domain")
    priors["prior_review_required"] = (
        priors["prior_review_required"]
        | priors["model_prior_truncated"]
        | priors["narrow_model_prior"]
        | ~compatible
    )
    priors["prior_status"] = "valid_provisional"
    priors.loc[compatible & priors["prior_review_required"], "prior_status"] = "valid_provisional_review"
    priors.loc[valid & ~compatible, "prior_status"] = "no_model_compatible_prior"
    priors.loc[~valid, "prior_status"] = "invalid_first_light_estimate"
    return priors


def attach_priors(spectra, priors, args):
    columns = [
        "sn_name", "tier", "x1",
        "rise_time_rest_d", "rise_uncertainty_rest_d",
        "first_light_mjd", "first_light_uncertainty_obs_d",
        "provisional_explosion_mjd_min",
        "provisional_explosion_mjd_max",
        "model_explosion_mjd_min", "model_explosion_mjd_max",
        "explosion_mjd_min", "explosion_mjd_max",
        "model_age_compatible", "model_prior_truncated",
        "prior_width_rest_d", "narrow_model_prior",
        "prior_review_required", "prior_status",
        "prior_review_note", "review_note",
        "compatible_multi_epoch"
    ]
    spectra = spectra.merge(priors[columns], on="sn_name", how="left", validate="many_to_one")
    factor = 1 + spectra["z"]
    spectra["age_since_first_light_rest_d"] = (spectra["spec_mjd"] - spectra["first_light_mjd"]) / factor
    spectra["age_uncertainty_rest_d"] = (spectra["first_light_uncertainty_obs_d"] / factor)

    # A later explosion corresponds to a younger spectral age.
    spectra["age_min_in_prior_rest_d"] = (spectra["spec_mjd"] - spectra["explosion_mjd_max"]) / factor
    spectra["age_max_in_prior_rest_d"] = (spectra["spec_mjd"] - spectra["explosion_mjd_min"]) / factor
    spectra["age_at_prior_midpoint_rest_d"] = (
        spectra["age_min_in_prior_rest_d"]
        + spectra["age_max_in_prior_rest_d"]
    ) / 2

    # Check whether each spectrum is individually compatible with the
    # observational prior, independently of the other spectral epochs.
    individual_lower = np.maximum(
        spectra["provisional_explosion_mjd_min"],
        spectra["spec_mjd"] - args.model_age_max * factor
    )
    individual_upper = np.minimum(
        spectra["provisional_explosion_mjd_max"],
        spectra["spec_mjd"] - args.model_age_min * factor
    )
    spectra["individual_age_compatible"] = (
        np.isfinite(individual_lower)
        & np.isfinite(individual_upper)
        & individual_lower.lt(individual_upper)
    )
    spectra["individual_explosion_mjd_min"] = individual_lower.where(spectra["individual_age_compatible"])
    spectra["individual_explosion_mjd_max"] = individual_upper.where(spectra["individual_age_compatible"])

    # Every allowed explosion epoch must produce a valid emulator age.
    valid = spectra["model_age_compatible"]
    age_ok = (
        spectra["age_min_in_prior_rest_d"].ge(args.model_age_min - 1e-7)
        & spectra["age_max_in_prior_rest_d"].le(args.model_age_max + 1e-7)
        & spectra["age_max_in_prior_rest_d"].gt(
            spectra["age_min_in_prior_rest_d"]
        )
    )
    if (valid & ~age_ok).any():
        raise ValueError("Model-compatible prior produces invalid spectral ages")
    return spectra


def plot_sn(name, objects, accepted, priors, nightly, output):
    import matplotlib.pyplot as plt
    chosen = objects.loc[objects["sn_name"].eq(name)]
    if chosen.empty:
        raise ValueError(f"No first-light estimate for {name}")
    row = chosen.iloc[0]
    if not np.isfinite(row["first_light_mjd"]):
        raise ValueError(f"Invalid first-light estimate for {name}")
    phot = nightly.loc[nightly["sn_name"].eq(name)]
    colours = {
        "gold": "#B89432",
        "silver": "#9299A5",
        "bronze": "#B77D48"
    }
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
        layout="constrained"
    )
    for band, colour in [("g", "tab:green"), ("r", "tab:red")]:
        data = phot.loc[phot["band"].eq(band)]
        if not data.empty:
            ax.errorbar(
                data["phase"], data["flux"],
                yerr=data["flux_err"], fmt=".", ms=4,
                color=colour, alpha=0.65, label=f"ZTF {band}"
            )
    factor = 1 + row["z"]
    first_phase = -row["rise_time_rest_d"]
    sigma = row["rise_uncertainty_rest_d"]
    ax.axvline(first_phase, color="black", ls="--", label="Miller first-light estimate")
    if np.isfinite(sigma):
        ax.axvspan(
            first_phase - sigma, first_phase + sigma,
            color="0.6", alpha=0.2,
            label="Approximate rise-time uncertainty"
        )
    spectra = accepted.loc[accepted["sn_name"].eq(name)]
    for tier in TIERS:
        selected = spectra.loc[spectra["candidate_tier"].eq(tier)]
        for phase in selected["phase"]:
            ax.axvline(phase, color=colours[tier], lw=1, alpha=0.8, ls=":")
    ax.set(title=f"{name}: first light and explosion-time priors", ylabel="Nightly flux (ZP 30)")
    ax.legend(frameon=False, fontsize=8)

    # Convert observer-frame MJD intervals back into rest-frame phase.
    lower = (row["provisional_explosion_mjd_min"] - row["t0"]) / factor
    upper = (row["provisional_explosion_mjd_max"] - row["t0"]) / factor
    ax2.hlines(0, lower, upper, color="0.4", lw=5)
    for position, tier in enumerate(TIERS, 1):
        chosen = priors[tier].loc[priors[tier]["sn_name"].eq(name)]
        if chosen.empty:
            continue
        prior = chosen.iloc[0]
        if prior["model_age_compatible"]:
            lower = (prior["explosion_mjd_min"] - row["t0"]) / factor
            upper = (prior["explosion_mjd_max"] - row["t0"]) / factor
            ax2.hlines(position, lower, upper, color=colours[tier], lw=5)
        else:
            ax2.text(
                0.98, position, "Incompatible",
                transform=ax2.get_yaxis_transform(),
                ha="right", va="center",
                color="tab:red", fontsize=8
            )
    ax2.set(
        yticks=[0, 1, 2, 3],
        yticklabels=["Observational", "Gold", "Silver", "Bronze"],
        xlabel="Rest-frame days from SALT2 maximum",
        xlim=(-40, 8)
    )
    ax2.invert_yaxis()
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_first_light.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved plot: {path}")


def run(args):
    objects, accepted, nightly = load_sample(args.project)
    objects = observational_priors(estimate_first_light(objects, nightly), args)
    output = args.project / "results/riddler/first_light_final"
    output.mkdir(parents=True, exist_ok=True)
    objects.to_csv(output / "sn_first_light_estimates.csv", index=False)
    summary, tier_priors, tier_spectra = [], {}, {}

    # Construct separate priors so additional spectra cannot restrict higher tiers.
    for tier in TIERS:
        spectra = accepted.loc[accepted[f"eligible_{tier}"]].copy()
        priors = model_priors(objects, spectra, tier, args)
        spectra = attach_priors(spectra, priors, args)
        tier_priors[tier], tier_spectra[tier] = priors, spectra
        compatible = priors["model_age_compatible"]
        multi = priors["compatible_multi_epoch"]
        review = priors["prior_review_required"]
        summary.append({
            "tier": tier, "calibrated_spectra": len(spectra), "calibrated_sne": len(priors),
            "compatible_spectra": int(spectra["model_age_compatible"].sum()),
            "compatible_sne": int(compatible.sum()),
            "multi_epoch_before": int(priors["multi_epoch_candidate"].sum()),
            "multi_epoch_after": int(multi.sum()),
            "multi_epoch_no_review_flags": int((multi & ~review).sum()),
            "truncated_priors": int(priors["model_prior_truncated"].sum()),
            "narrow_priors": int(priors["narrow_model_prior"].sum()),
            "review_required": int(review.sum())
        })
        folder = output / tier
        folder.mkdir(parents=True, exist_ok=True)
        tables = {
            "riddler_explosion_priors": priors, "accepted_spectra_first_light": spectra,
            "prior_review_cases": priors.loc[review], "multi_epoch_candidates": priors.loc[multi],
            "multi_epoch_spectra": spectra.loc[spectra["compatible_multi_epoch"]],
            "incompatible_sequences": spectra.loc[~spectra["model_age_compatible"]]
        }
        for name, table in tables.items():
            table.to_csv(folder / f"{name}.csv", index=False)
    summary = pd.DataFrame(summary)
    all_priors = pd.concat(tier_priors.values(), ignore_index=True)
    comparison = all_priors.pivot(index="sn_name", columns="tier",
                                  values="model_age_compatible").reindex(columns=TIERS)
    conflicts = []
    for higher, lower in zip(TIERS[:-1], TIERS[1:]):
        names = comparison.index[comparison[higher].eq(True) & comparison[lower].eq(False)]
        recovered = tier_priors[higher].loc[tier_priors[higher]["sn_name"].isin(names)].copy()
        conflicts.append(recovered.assign(incompatible_tier=lower))
    # Retain incompatible sequences for inspection rather than dropping individual spectra.
    incompatible = pd.concat([s.loc[~s["model_age_compatible"]] for s in tier_spectra.values()],
                             ignore_index=True)
    tables = {"tier_summary": summary, "tier_explosion_priors": all_priors,
              "protected_higher_tier_sne": pd.concat(conflicts, ignore_index=True),
              "incompatible_spectral_sequences": incompatible}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    settings = {
        "first_light_relation": "Miller et al. (2020), Eq. 3",
        "population_classes": sorted(objects["classification"].unique().tolist()),
        "rise_intercept_rest_d": RISE_INTERCEPT,
        "rise_slope_rest_d": RISE_SLOPE,
        "intercept_uncertainty": INTERCEPT_ERR,
        "slope_uncertainty": SLOPE_ERR,
        "residual_scatter_rest_d": INTRINSIC_SCATTER,
        "prior_distribution": "uniform",
        "minimum_half_width_rest_d": args.min_half_width,
        "review_half_width_rest_d": args.review_half_width,
        "first_light_sigma_multiplier": args.sigma,
        "dark_phase_allowance_rest_d": args.dark_phase,
        "detection_bound_enabled": not args.ignore_detection_bounds,
        "model_age_min_rest_d": args.model_age_min,
        "model_age_max_rest_d": args.model_age_max,
        "minimum_spectral_span_rest_d": MIN_SEPARATION,
        "separate_model_priors_by_tier": True,
        "automatic_spectral_removal": False,
        "review_flags_are_exclusion_cuts": False,
        "assumptions": [
            "First optical light is not the physical explosion epoch",
            "Miller relation is primarily calibrated for normal SNe Ia",
            "Prior widths and dark-phase allowance are provisional assumptions",
            "SALT2 parameter covariance is not propagated",
            "Early detections must belong to the same SN event",
            "Model-age bounds are emulator constraints, not observations"
        ]
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print("\nFIRST-LIGHT AND EXPLOSION-TIME RESULTS")
    print(f"\nGP working sample: {len(objects):,} SNe")
    print(f"First-light estimates: {objects['first_light_mjd'].notna().sum():,}")
    print(f"Complete formal uncertainties: {objects['first_light_uncertainty_obs_d'].notna().sum():,}")
    print(f"Detections before Miller first-light estimate: "
          f"{objects['first_detection_before_prior'].sum():,}")
    print(f"\nCalibrated spectra: {len(accepted):,}")
    print(f"Unique calibrated SNe: {accepted['sn_name'].nunique():,}")
    print("\nCumulative model-compatible samples")
    print(summary.to_string(index=False))
    print("\nPRIOR STATUS")
    for tier in TIERS:
        print(f"\n{tier.capitalize()}")
        print(tier_priors[tier]["prior_status"].value_counts().to_string())
    print("\nHigher-tier protection")
    for higher, lower in zip(TIERS[:-1], TIERS[1:]):
        count = (comparison[higher].eq(True) & comparison[lower].eq(False)).sum()
        print(f"{higher.capitalize()} compatible, {lower} incompatible: {count}")
    print("\nCompatible multi-epoch prior widths (rest-frame days)")
    for tier in TIERS:
        priors = tier_priors[tier]
        widths = priors.loc[priors["compatible_multi_epoch"], "prior_width_rest_d"]
        print(f"{tier.capitalize()}: median={widths.median():.2f}, "
              f"min={widths.min():.2f}, max={widths.max():.2f}")
    print(f"\nSaved results to {output}")
    if args.sn:
        plot_sn(args.sn, objects, accepted, tier_priors, nightly, output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--sn", help="Plot one SN after calculating the full sample")
    parser.add_argument("--min-half-width", type=float, default=MIN_PRIOR_HALF_WIDTH)
    parser.add_argument("--review-half-width", type=float, default=REVIEW_PRIOR_HALF_WIDTH)
    parser.add_argument("--sigma", type=float, default=PRIOR_SIGMA)
    parser.add_argument("--dark-phase", type=float, default=DARK_PHASE)
    parser.add_argument("--model-age-min", type=float, default=MODEL_AGE_MIN)
    parser.add_argument("--model-age-max", type=float, default=MODEL_AGE_MAX)
    parser.add_argument("--ignore-detection-bounds", action="store_true")
    args = parser.parse_args()
    values = [args.min_half_width, args.review_half_width, args.sigma,
              args.dark_phase, args.model_age_min, args.model_age_max]
    if not (
        np.isfinite(values).all()
        and 0 < args.min_half_width <= args.review_half_width
        and args.sigma > 0
        and args.dark_phase >= 0
        and 0 <= args.model_age_min < args.model_age_max
    ):
        parser.error("Invalid prior or model-age settings")
    run(args)


if __name__ == "__main__":
    main()
