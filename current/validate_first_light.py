"""Validate first-light estimates and tier-specific RIDDLER explosion priors.

Compare SALT2/Miller estimates with early ZTF photometry and published
rise-time measurements from Miller et al. (2020), Tables 3 and 5.

Review flags are diagnostic.

Run:
    python current/validate_first_light.py
    python current/validate_first_light.py --offline
    python current/validate_first_light.py --refresh-miller
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]

TIERS = ("gold", "silver", "bronze")
MIN_SEPARATION = {"gold": 3, "silver": 2, "bronze": 1}

MILLER_CATALOGUE = "J/ApJ/902/47"
MILLER_SERVER = "vizier.cfa.harvard.edu"


def is_true(value):
    return str(value).strip().lower() == "true"


def mjd_year(series):
    return pd.to_datetime(
        pd.to_numeric(series, errors="coerce"),
        origin="1858-11-17", unit="D", errors="coerce"
    ).dt.year


def photometric_checks(estimates, nightly):
    """Check SALT2 parameters and first light against the early photometry."""
    table = estimates.copy()
    if table["sn_name"].duplicated().any():
        raise ValueError("Repeated SN identifiers in first-light estimates")
    # Unusual observation years can indicate an incorrect light-curve fit
    # or photometry associated with a different observing episode.
    table["ztf_identifier_year"] = pd.to_numeric(
        table["sn_name"].str.extract(r"^ZTF(\d{2})")[0],
        errors="coerce"
    ) + 2000
    table["salt2_maximum_year"] = mjd_year(table["t0"])
    table["years_after_identifier"] = (table["salt2_maximum_year"] - table["ztf_identifier_year"])
    table["unusual_year_flag"] = (table["years_after_identifier"].abs().gt(1))
    # The Miller relation was derived primarily for normal SNe Ia.
    table["extrapolated_x1_flag"] = table["x1"].abs().gt(2)
    table["extreme_x1_flag"] = table["x1"].abs().ge(3)
    table["x1_boundary_flag"] = np.isclose(table["x1"].abs(), 5, atol=1e-6)
    table["uncertain_x1_flag"] = (~np.isfinite(table["x1_err"]) | table["x1_err"].lt(0) | table["x1_err"].ge(1))
    table["uncertain_t0_flag"] = (~np.isfinite(table["t0_err"]) | table["t0_err"].lt(0) | table["t0_err"].ge(2))
    table["low_fitprob_flag"] = table["fitprob"].lt(0.01)
    table["invalid_first_light"] = (~np.isfinite(table["first_light_mjd"]))
    # Identify the cause of missing first-light estimates.
    rise = 21.41 + 1.62 * table["x1"]
    table["invalid_first_light_reason"] = np.select(
        [
            ~np.isfinite(table["z"]) | table["z"].le(0),
            ~np.isfinite(table["t0"]),
            ~np.isfinite(table["x1"]),
            rise.le(0)
        ],
        [
            "invalid_redshift",
            "missing_maximum_epoch",
            "missing_x1",
            "non_positive_rise_time"
        ],
        default="other"
    )
    table.loc[~table["invalid_first_light"], "invalid_first_light_reason"] = ""
    # Use the same detection definition as estimate_first_light.py.
    detected = nightly["is_detection"].map(is_true)
    phot = nightly.loc[
        detected
        & nightly["band"].isin(["g", "r"])
        & nightly["phase"].between(-40, 0, inclusive="left")
        & np.isfinite(nightly["mjd"])
    ].copy()
    phot = phot.merge(
        table[["sn_name", "first_light_mjd", "z"]],
        on="sn_name", how="inner", validate="many_to_one"
    )
    phot["days_before_first_light"] = (phot["first_light_mjd"] - phot["mjd"]) / (1 + phot["z"])
    before = phot.loc[phot["days_before_first_light"].gt(0)]
    early_counts = before.groupby("sn_name").size()
    table["n_pre_first_light_detections"] = (table["sn_name"].map(early_counts).fillna(0).astype(int))
    table["max_pre_first_light_snr"] = table["sn_name"].map(before.groupby("sn_name")["snr"].max())
    table["first_checked_gr_detection_mjd"] = table["sn_name"].map(phot.groupby("sn_name")["mjd"].min())
    table["n_premaximum_detections"] = (
        table["sn_name"].map(phot.groupby("sn_name").size())
        .fillna(0).astype(int)
    )
    table["early_detection_flag"] = (table["n_pre_first_light_detections"].gt(0))
    table["days_first_detection_before_prior"] = (
        (
            table["first_light_mjd"]
            - table["first_checked_gr_detection_mjd"]
        ) / (1 + table["z"])
    ).clip(lower=0)
    # Compare in observer-frame days because the first-light error
    # includes the observer-frame uncertainty in SALT2 t0.
    table["first_detection_offset_sigma"] = (
        (
            table["first_light_mjd"]
            - table["first_checked_gr_detection_mjd"]
        ).clip(lower=0)
        / table["first_light_uncertainty_obs_d"].replace(0, np.nan)
    )
    # Independently reproduce the early-detection calculation.
    if not table["early_detection_flag"].eq(table["first_detection_before_prior"].map(is_true)).all():
        raise ValueError("Early-detection checks differ from first-light results")
    flags = [
        "invalid_first_light",
        "unusual_year_flag",
        "extrapolated_x1_flag",
        "x1_boundary_flag",
        "uncertain_x1_flag",
        "uncertain_t0_flag",
        "low_fitprob_flag",
        "early_detection_flag"
    ]
    table["any_science_review_flag"] = table[flags].any(axis=1)
    return table, flags


def validate_tier(priors, spectra, table, tier, settings):
    """Check the common explosion prior for each cumulative spectral sample."""
    priors = priors.copy()
    spectra = spectra.copy()
    if priors["sn_name"].duplicated().any():
        raise ValueError(f"Repeated SN identifiers in {tier} priors")
    if spectra.duplicated(["sn_name", "spec_name"]).any():
        raise ValueError(f"Repeated spectra in {tier} sample")
    if set(priors["sn_name"]) != set(spectra["sn_name"]):
        raise ValueError(f"SN identifiers differ in {tier} outputs")
    if not set(priors["sn_name"]).issubset(set(table["sn_name"])):
        raise ValueError(f"Unknown SN identifiers in {tier} priors")
    age_min = settings["model_age_min_rest_d"]
    age_max = settings["model_age_max_rest_d"]
    separation = settings["minimum_spectral_span_rest_d"][tier]
    # Recalculate the model-age intersection from the spectral MJDs.
    epochs = spectra.groupby("sn_name").agg(
        checked_n_spectra=("spec_mjd", "size"),
        checked_earliest_mjd=("spec_mjd", "min"),
        checked_latest_mjd=("spec_mjd", "max"),
        checked_earliest_phase=("phase", "min"),
        checked_latest_phase=("phase", "max")
    ).reset_index()
    priors = priors.merge(epochs, on="sn_name", how="left", validate="one_to_one")
    if not priors["checked_n_spectra"].eq(priors["n_accepted_spectra"]).all():
        raise ValueError(f"Incorrect spectral counts in {tier} priors")
    factor = 1 + priors["z"]
    priors["checked_span_rest_d"] = (priors["checked_latest_phase"] - priors["checked_earliest_phase"])
    model_lower = (priors["checked_latest_mjd"] - age_max * factor)
    model_upper = (priors["checked_earliest_mjd"] - age_min * factor)
    obs_lower = priors["provisional_explosion_mjd_min"]
    obs_upper = priors["provisional_explosion_mjd_max"]
    lower = np.maximum(obs_lower, model_lower)
    upper = np.minimum(obs_upper, model_upper)
    compatible = (np.isfinite(lower) & np.isfinite(upper) & lower.lt(upper))
    stored = priors["model_age_compatible"].map(is_true)
    if not compatible.eq(stored).all():
        raise ValueError(f"Incorrect model-age compatibility in {tier}")
    # Verify both saved bounds, including NaNs for incompatible sequences.
    for expected, column in [
        (lower.where(compatible), "explosion_mjd_min"),
        (upper.where(compatible), "explosion_mjd_max")
    ]:
        if not np.allclose(expected, priors[column], rtol=0, atol=1e-6, equal_nan=True):
            raise ValueError(f"Incorrect {column} in {tier}")
    multi = (priors["checked_n_spectra"].ge(2) & priors["checked_span_rest_d"].ge(separation))
    if not multi.eq(priors["multi_epoch_candidate"].map(is_true)).all():
        raise ValueError(f"Incorrect multi-epoch selection in {tier}")
    if not (multi & compatible).eq(priors["compatible_multi_epoch"].map(is_true)).all():
        raise ValueError(f"Incorrect compatible multi-epoch sample in {tier}")
    # Explain why the observational and model-age intervals do not overlap.
    priors["incompatibility_reason"] = np.select(
        [
            ~np.isfinite(obs_lower) | ~np.isfinite(obs_upper),
            obs_lower.ge(obs_upper),
            model_lower.ge(model_upper),
            obs_upper.le(model_lower),
            obs_lower.ge(model_upper)
        ],
        [
            "invalid_observational_prior",
            "empty_observational_prior",
            "spectral_sequence_exceeds_model_age_range",
            "explosion_prior_too_early",
            "explosion_prior_too_late"
        ],
        default="other"
    )
    priors.loc[compatible, "incompatibility_reason"] = ""
    priors["checked_model_compatible"] = compatible
    priors["checked_multi_epoch"] = multi & compatible
    priors["checked_prior_width_rest_d"] = ((upper - lower) / factor).where(compatible)
    # Quantify the amount of observational prior retained by RIDDLER.
    obs_width = (obs_upper - obs_lower) / factor
    priors["prior_fraction_retained"] = (
        priors["checked_prior_width_rest_d"]
        / obs_width.where(obs_width.gt(0))
    )
    diagnostics = table[[
        "sn_name",
        "any_science_review_flag",
        "unusual_year_flag",
        "early_detection_flag",
        "n_pre_first_light_detections",
        "days_first_detection_before_prior"
    ]]
    priors = priors.merge(diagnostics, on="sn_name", how="left", validate="one_to_one")
    priors["observational_review"] = (
        priors["any_science_review_flag"]
        | priors["detection_lower_bound_extended"].map(is_true)
    )
    clipped = priors["model_prior_truncated"].map(is_true)
    narrow = priors["narrow_model_prior"].map(is_true)
    # Ordinary model-domain clipping is not an observational failure.
    priors["clipping_only"] = (compatible & clipped & ~priors["observational_review"] & ~narrow)
    priors["validation_category"] = np.select(
        [
            ~compatible,
            priors["observational_review"],
            narrow,
            clipped
        ],
        [
            "incompatible",
            "observational_review",
            "narrow_model_prior",
            "model_clipping_only"
        ],
        default="no_prior_concerns"
    )
    return priors


def compare_tiers(all_priors):
    """Measure changes in the allowed explosion interval between tiers."""
    comparisons = []
    columns = [
        "sn_name", "explosion_mjd_min", "explosion_mjd_max",
        "checked_prior_width_rest_d", "checked_model_compatible",
        "n_accepted_spectra", "checked_multi_epoch"
    ]
    for higher, lower in zip(TIERS[:-1], TIERS[1:]):
        high = all_priors.loc[all_priors["tier"].eq(higher), columns]
        low = all_priors.loc[all_priors["tier"].eq(lower), columns]

        comparison = high.merge(
            low, on="sn_name", how="inner",
            suffixes=("_higher", "_lower"),
            validate="one_to_one"
        )

        comparison["higher_tier"] = higher
        comparison["lower_tier"] = lower

        comparison["extra_spectra"] = (
            comparison["n_accepted_spectra_lower"]
            - comparison["n_accepted_spectra_higher"]
        )

        both = (comparison["checked_model_compatible_higher"] & comparison["checked_model_compatible_lower"])

        comparison["prior_width_reduction_rest_d"] = (
            comparison["checked_prior_width_rest_d_higher"]
            - comparison["checked_prior_width_rest_d_lower"]
        ).where(both)

        comparison["prior_narrowed"] = (comparison["prior_width_reduction_rest_d"].gt(1e-6))

        comparison["higher_tier_protected"] = (
            comparison["checked_model_compatible_higher"]
            & ~comparison["checked_model_compatible_lower"]
        )

        # Adding spectra cannot enlarge the compatible explosion interval.
        invalid = both & (
            comparison["explosion_mjd_min_lower"].lt(
                comparison["explosion_mjd_min_higher"] - 1e-6
            )
            | comparison["explosion_mjd_max_lower"].gt(
                comparison["explosion_mjd_max_higher"] + 1e-6
            )
        )

        if invalid.any():
            raise ValueError(f"Unexpected enlargement of {lower} prior")

        if comparison["extra_spectra"].lt(0).any():
            raise ValueError("Cumulative spectral selection is inconsistent")

        comparisons.append(comparison)
    return pd.concat(comparisons, ignore_index=True)


def load_miller(folder, old_folder, offline=False, refresh=False):
    """Reuse published Miller tables from the previous investigation."""
    if not refresh:
        archived = sorted(folder.parent.parent.glob("first_light_previous_*/validation"), reverse=True)
        for cache in (folder, old_folder, *archived):
            file3 = cache / "miller2020_table3_cache.csv"
            file5 = cache / "miller2020_table5_cache.csv"

            if file3.exists() and file5.exists():
                return (pd.read_csv(file3), pd.read_csv(file5), f"Local cache: {cache}")
    if offline:
        return None, None, "No cached Miller tables available"
    try:
        from astroquery.vizier import Vizier

        vizier = Vizier(columns=["**"], row_limit=-1, vizier_server=MILLER_SERVER)

        table3 = vizier.get_catalogs(f"{MILLER_CATALOGUE}/table3")[0].to_pandas()

        table5 = vizier.get_catalogs(f"{MILLER_CATALOGUE}/table5")[0].to_pandas()

        table3.to_csv(folder / "miller2020_table3_cache.csv", index=False)
        table5.to_csv(folder / "miller2020_table5_cache.csv", index=False)

        return table3, table5, "VizieR Harvard mirror"
    except Exception as exc:
        return None, None, f"Miller retrieval failed: {exc}"


def text_values(series):
    return series.map(lambda x: x.decode("utf-8") if isinstance(x, bytes) else str(x)).str.strip()


def miller_comparison(table, folder, old_folder, args):
    """Compare predicted rise times with the published Miller measurements."""
    table3, table5, source = load_miller(folder, old_folder, offline=args.offline, refresh=args.refresh_miller)
    print(f"\nMiller catalogue source: {source}")
    if table3 is None or table5 is None:
        return None
    # Table 5 contains the rise-time percentiles for the alpha=2 prior.
    tab3 = table3[["ZTF", "Rel", "Norm"]].copy()
    tab5 = table5[["ZTF", "trise5", "trise50", "trise95"]].copy()
    tab3.columns = ["sn_name", "miller_reliable", "miller_normal_flag"]
    tab5.columns = ["sn_name", "miller_rise_5_d", "miller_rise_50_d", "miller_rise_95_d"]
    for tab in (tab3, tab5):
        tab["sn_name"] = text_values(tab["sn_name"])
    for col in ["miller_reliable", "miller_normal_flag"]:
        tab3[col] = text_values(tab3[col]).str.lower()
    for col in ["miller_rise_5_d", "miller_rise_50_d", "miller_rise_95_d"]:
        tab5[col] = pd.to_numeric(tab5[col], errors="coerce")
    published = tab3.merge(tab5, on="sn_name", validate="one_to_one")
    overlap = table.merge(published, on="sn_name", how="inner", validate="one_to_one")
    overlap["delta_rise_d"] = (overlap["rise_time_rest_d"] - overlap["miller_rise_50_d"])
    overlap["absolute_delta_rise_d"] = overlap["delta_rise_d"].abs()
    # A matching identifier alone is insufficient if the DR3 light curve
    # describes a different observing episode.
    overlap["2018_epoch_match"] = (overlap["salt2_maximum_year"].eq(2018))
    overlap["reliable_normal_comparison"] = (
        overlap["2018_epoch_match"]
        & overlap["miller_reliable"].eq("y")
        & overlap["miller_normal_flag"].eq("y")
        & np.isfinite(overlap["delta_rise_d"])
    )
    overlap["within_published_90_percent_interval"] = (
        overlap["rise_time_rest_d"].between(
            overlap["miller_rise_5_d"], overlap["miller_rise_95_d"]
        )
    )
    overlap.to_csv(folder / "miller2020_crossmatch.csv", index=False)
    reliable = overlap.loc[overlap["reliable_normal_comparison"]]
    print(f"Identifier matches: {len(overlap)}")
    print(f"2018 epoch matches: {overlap['2018_epoch_match'].sum()}")
    print(f"Reliable normal comparisons: {len(reliable)}")
    if len(reliable):
        print(f"Median signed rise-time difference: " f"{reliable['delta_rise_d'].median():.3f} d")

        print(f"Median absolute rise-time difference: " f"{reliable['absolute_delta_rise_d'].median():.3f} d")

        print(f"Within published 90% interval: "
              f"{reliable['within_published_90_percent_interval'].sum()}"
              f"/{len(reliable)}")
    print("Comparison is not independent of the Miller training cohort.")
    return overlap


def gold_shortlist(priors, spectra):
    """Prioritise suitable gold sequences for the initial RIDDLER tests."""
    candidates = priors.loc[priors["checked_multi_epoch"]].copy()
    quality = spectra.groupby("sn_name").agg(
        minimum_spectral_snr=("sys_snr", "min"),
        median_spectral_snr=("sys_snr", "median"),
        maximum_shape_correction=("shape_range", "max"),
        median_fractional_spectral_error=(
            "median_common_fractional_error", "median"
        ),
        earliest_phase=("phase", "min"),
        latest_phase=("phase", "max")
    ).reset_index()
    # Earliest/latest phases are already recorded in the prior table.
    quality = quality.drop(columns=["earliest_phase", "latest_phase"])
    candidates = candidates.merge(quality, on="sn_name", how="left", validate="one_to_one")
    candidates["covers_pre_and_post_maximum"] = (
        candidates["checked_earliest_phase"].lt(0)
        & candidates["checked_latest_phase"].gt(0)
    )
    # Prioritise reliable observational estimates, multiple epochs,
    # temporal coverage and the quality of the weakest spectrum.
    candidates = candidates.sort_values(
        [
            "observational_review",
            "narrow_model_prior",
            "n_accepted_spectra",
            "covers_pre_and_post_maximum",
            "checked_span_rest_d",
            "minimum_spectral_snr"
        ],
        ascending=[True, True, False, False, False, False]
    )
    return candidates


def run(args):
    results = args.project / "results/riddler"
    folder = results / "first_light_final"
    estimates = pd.read_csv(folder / "sn_first_light_estimates.csv")
    nightly = pd.read_csv(results / "gp_photometry_final/gp_nightly_photometry.csv")
    settings = json.loads((folder / "settings.json").read_text())
    output = folder / "validation"
    output.mkdir(parents=True, exist_ok=True)
    active = pd.read_csv(args.project / "results/selections/spectra_minimum.csv")
    mangling = pd.read_csv(results / "spectral_mangling_final/mangling_summary.csv")
    identity = ["sn_name", "classification"]
    expected = active[identity].drop_duplicates().sort_values(identity).reset_index(drop=True)
    actual = estimates[identity].sort_values(identity).reset_index(drop=True)
    if not actual.equals(expected) or not nightly["sn_name"].isin(expected["sn_name"]).all():
        raise ValueError("First-light or nightly photometry population differs from active selection")
    table, flags = photometric_checks(estimates, nightly)
    all_priors = []
    spectra_by_tier = {}
    summary = []
    for tier in TIERS:
        priors = pd.read_csv(folder / tier / "riddler_explosion_priors.csv")

        spectra = pd.read_csv(folder / tier / "accepted_spectra_first_light.csv")

        keys = ["sn_name", "spec_name", "classification"]
        expected = mangling.loc[mangling["status"].eq("ok") & mangling[f"eligible_{tier}"].map(is_true), keys]
        if not spectra[keys].sort_values(keys).reset_index(drop=True).equals(
            expected.sort_values(keys).reset_index(drop=True)
        ):
            raise ValueError(f"{tier} spectra differ from current calibrated sample")
        checked = validate_tier(priors, spectra, table, tier, settings)

        multi = checked["checked_multi_epoch"]
        review = checked["observational_review"]

        summary.append({
            "tier": tier,
            "calibrated_sne": len(checked),
            "compatible_sne": int(
                checked["checked_model_compatible"].sum()
            ),
            "compatible_multi_epoch": int(multi.sum()),
            "multi_epoch_observational_review": int(
                (multi & review).sum()
            ),
            "multi_epoch_clipping_only": int(
                (multi & checked["clipping_only"]).sum()
            ),
            "multi_epoch_no_observational_flags": int(
                (multi & ~review).sum()
            ),
            "incompatible_sne": int(
                (~checked["checked_model_compatible"]).sum()
            )
        })

        checked.to_csv(output / f"{tier}_prior_validation.csv", index=False)

        all_priors.append(checked)
        spectra_by_tier[tier] = spectra
    all_priors = pd.concat(all_priors, ignore_index=True)
    summary = pd.DataFrame(summary)
    # Record calibrated sample membership in the object-level validation.
    for tier in TIERS:
        names = all_priors.loc[all_priors["tier"].eq(tier), "sn_name"]

        table[f"has_{tier}_spectra"] = table["sn_name"].isin(names)
    table.to_csv(output / "first_light_validation.csv", index=False)
    table.loc[table["any_science_review_flag"]].to_csv(output / "first_light_review_cases.csv", index=False)
    invalid = table.loc[table["invalid_first_light"]]
    invalid.to_csv(output / "invalid_first_light_estimates.csv", index=False)
    incompatible = all_priors.loc[~all_priors["checked_model_compatible"]]
    incompatible.to_csv(output / "incompatible_priors.csv", index=False)
    comparison = compare_tiers(all_priors)
    comparison.to_csv(output / "tier_prior_comparison.csv", index=False)
    shortlist = gold_shortlist(all_priors.loc[all_priors["tier"].eq("gold")], spectra_by_tier["gold"])
    shortlist.to_csv(output / "gold_modelling_shortlist.csv", index=False)
    summary.to_csv(output / "validation_summary.csv", index=False)
    print("\nFIRST-LIGHT VALIDATION")
    print(f"GP sample: {len(table):,} SNe")
    print(f"Invalid first-light estimates: {len(invalid)}")
    print("\nMissing first-light reasons")
    print(invalid["invalid_first_light_reason"].value_counts().to_string())
    print("\nObservational review flags")
    print(table[flags].sum().to_string())
    print("\nCUMULATIVE PRIOR VALIDATION")
    print(summary.to_string(index=False))
    print("\nINCOMPATIBLE BRONZE SEQUENCES")
    bronze = incompatible.loc[incompatible["tier"].eq("bronze")]
    print(bronze[[
        "sn_name", "x1", "n_accepted_spectra",
        "checked_span_rest_d", "incompatibility_reason"
    ]].to_string(index=False))
    print("\nPRIOR WIDTH CHANGES BETWEEN TIERS")
    for higher, lower in zip(TIERS[:-1], TIERS[1:]):
        compared = comparison.loc[comparison["higher_tier"].eq(higher)]

        narrowed = compared.loc[compared["prior_narrowed"]]

        print(f"\n{higher.capitalize()} to {lower}")

        print(f"SNe with additional spectra: " f"{compared['extra_spectra'].gt(0).sum()}")

        print(f"SNe with narrowed priors: {len(narrowed)}")

        print(f"Higher-tier SNe protected from incompatibility: " f"{compared['higher_tier_protected'].sum()}")

        if len(narrowed):
            reduction = narrowed["prior_width_reduction_rest_d"]

            print(f"Median prior-width reduction: {reduction.median():.3f} d")
            print(f"Maximum prior-width reduction: {reduction.max():.3f} d")
    print("\nINITIAL GOLD MODELLING SHORTLIST")
    columns = [
        "sn_name", "n_accepted_spectra", "checked_span_rest_d",
        "minimum_spectral_snr", "median_fractional_spectral_error",
        "checked_prior_width_rest_d", "observational_review"
    ]
    print(shortlist[columns].head(15).round(4).to_string(index=False))
    print("\nMILLER ET AL. (2020) COMPARISON")
    try:
        overlap = miller_comparison(table, output, results / "first_light", args)
    except (ValueError, KeyError) as exc:
        overlap = None
        print(f"Miller comparison unavailable: {exc}")
    print("\nAll model-compatible prior intersections reproduced.")
    print("No spectra or SNe removed during validation.")
    print(f"Saved results to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--refresh-miller", action="store_true")
    args = parser.parse_args()
    if args.offline and args.refresh_miller:
        parser.error("--offline and --refresh-miller cannot be combined")
    run(args)


if __name__ == "__main__":
    main()