"""Prepare calibrated ZTF DR3 spectra and associated priors for RIDDLER.

Run:
    python current/prepare_riddler_inputs.py
    python current/prepare_riddler_inputs.py --sn ZTF21aaqytjr
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results/riddler"

TIERS = ("gold", "silver", "bronze")
KEYS = ["sn_name", "spec_name"]

# Cosmology and distance uncertainty
H0 = 67.4
OMEGA_M = 0.315
PECULIAR_VELOCITY = 250.0  # km/s
DISTANCE_SIGMA = 0.15      # mag
C = 299792.458             # km/s

# Spectral fitting region and uncertainty floor, motivated by RIDDLER III
WAVE_MIN = 2000.0
WAVE_MAX = 6500.0
ERROR_FLOOR = 0.05


def prepare_spectrum(row, output):
    """Check and prepare the four-column calibrated spectrum."""

    result = {
        "file_ok": False,
        "file_problem": "",
        "spectrum_path": "",
        "n_pixels_original": 0,
        "n_pixels": 0
    }

    source = Path(str(row.riddler_output_file))

    if not source.is_absolute():
        source = PROJECT / source

    try:
        data = np.loadtxt(source, ndmin=2)
    except (OSError, ValueError) as exc:
        result["file_problem"] = str(exc)
        return result

    if data.shape[1] != 4 or len(data) < 2:
        result["file_problem"] = "Invalid four-column spectrum"
        return result

    wave, flux, error, weight = data.T

    if (not np.isfinite(data).all()
            or np.any(wave <= 0)
            or np.any(np.diff(wave) <= 0)
            or np.any(error <= 0)
            or np.any((weight < 0) | (weight > 1))):
        result["file_problem"] = "Invalid wavelength, flux, error or weight"
        return result

    result["n_pixels_original"] = len(data)

    # Select the fitting region in the rest frame while retaining
    # observer-frame wavelengths and flux densities in the saved file.
    rest_wave = wave / (1 + row.z)
    keep = (rest_wave >= WAVE_MIN) & (rest_wave <= WAVE_MAX)
    data = data[keep].copy()

    if len(data) < 2 or np.count_nonzero(data[:, 3] > 0) < 2:
        result["file_problem"] = "Insufficient fitting-region pixels"
        return result

    wave, flux, error, weight = data.T

    # Preserve larger DR3 uncertainties while imposing a 5% minimum.
    adopted_error = np.maximum(error, ERROR_FLOOR * np.abs(flux))

    scale = np.percentile(np.abs(flux[weight > 0]), 90)
    useful = (np.abs(flux) > 0.01 * scale) & (weight > 0)

    if not useful.any():
        result["file_problem"] = "No useful spectral flux"
        return result

    result.update({
        "median_original_fractional_error":
            np.median(error[useful] / np.abs(flux[useful])),
        "median_fractional_flux_error":
            np.median(adopted_error[useful] / np.abs(flux[useful])),
        "error_floor_fraction":
            np.mean(adopted_error[weight > 0] > error[weight > 0]),
        "n_pixels": len(data),
        "wavelength_rest_min_A": wave.min() / (1 + row.z),
        "wavelength_rest_max_A": wave.max() / (1 + row.z)
    })

    data[:, 2] = adopted_error

    destination = output / "spectra" / row.sn_name / row.spec_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(destination, data, fmt="%.12e")

    result["spectrum_path"] = str(destination.resolve())
    result["file_ok"] = True

    return result


def distance_uncertainty(spectra):
    """Estimate distance-modulus uncertainty from peculiar velocities."""

    z = spectra["z"]

    # Low-redshift approximation: D_L is approximately proportional to z.
    spectra["sigma_mu_pec_mag"] = (
        5 / np.log(10) * PECULIAR_VELOCITY / (C * z)
    )

    spectra["sigma_mu_prior_mag"] = np.hypot(
        spectra["sigma_mu_pec_mag"], DISTANCE_SIGMA
    )

    spectra["distance_prior_ok"] = (
        np.isfinite(spectra["distance_modulus_mag"])
        & np.isfinite(spectra["sigma_mu_prior_mag"])
        & spectra["sigma_mu_prior_mag"].gt(0)
    )

    # Redshift-based distances become increasingly uncertain nearby.
    spectra["distance_review_required"] = (
        z.lt(0.005) | spectra["sigma_mu_pec_mag"].gt(0.3)
    )

    return spectra


def prepare_tier(spectra, tier, settings):
    """Associate the cumulative spectral sample with its explosion priors."""

    folder = RESULTS / "first_light_final"

    spec = spectra.loc[spectra[f"eligible_{tier}"]].copy()

    priors = pd.read_csv(folder / tier / "riddler_explosion_priors.csv")
    epochs = pd.read_csv(folder / tier / "accepted_spectra_first_light.csv")
    validation = pd.read_csv(folder / "validation" / f"{tier}_prior_validation.csv")

    # Check that the priors were calculated for the same spectral sequence.
    epochs = epochs.loc[epochs["sn_name"].isin(spec["sn_name"])]
    identity = KEYS + ["classification"]
    if not spec[identity].sort_values(KEYS).reset_index(drop=True).equals(
            epochs[identity].sort_values(KEYS).reset_index(drop=True)):
        raise ValueError(f"Inconsistent spectral population in {tier}")


    for table in (priors, validation):
        check = spec[["sn_name", "classification"]].drop_duplicates().merge(
            table[["sn_name", "classification"]], on="sn_name", how="left",
            suffixes=("_distance", "_prior"), validate="one_to_one")
        if not check["classification_distance"].eq(check["classification_prior"]).all():
            raise ValueError(f"Inconsistent prior classifications in {tier}")

    columns = [
        "sn_name", "first_light_mjd",
        "explosion_mjd_min", "explosion_mjd_max",
        "prior_width_rest_d", "prior_status", "prior_review_note",
        "model_age_compatible", "model_prior_truncated",
        "narrow_model_prior"
    ]

    spec = spec.merge(
        priors[columns], on="sn_name", how="left", validate="many_to_one"
    )

    spec = spec.merge(
        validation[["sn_name", "observational_review"]],
        on="sn_name", how="left", validate="many_to_one"
    )

    if spec["prior_status"].isna().any() or spec["observational_review"].isna().any():
        raise ValueError(f"Missing explosion-prior information in {tier}")

    spec["tier"] = tier

    # Check that every allowed explosion epoch gives a valid spectral age.
    factor = 1 + spec["z"]

    spec["age_at_latest_explosion_rest_d"] = (
        spec["spec_mjd"] - spec["explosion_mjd_max"]
    ) / factor

    spec["age_at_earliest_explosion_rest_d"] = (
        spec["spec_mjd"] - spec["explosion_mjd_min"]
    ) / factor

    spec["age_prior_window_ok"] = (
        spec["age_at_latest_explosion_rest_d"].ge(
            settings["model_age_min_rest_d"] - 1e-7)
        & spec["age_at_earliest_explosion_rest_d"].le(
            settings["model_age_max_rest_d"] + 1e-7)
        & spec["explosion_mjd_min"].lt(spec["explosion_mjd_max"])
    )

    spec["explosion_prior_ok"] = (
        spec["model_age_compatible"] & spec["age_prior_window_ok"]
    )

    spec["spectrum_checks_passed"] = (
        spec["file_ok"]
        & spec["distance_prior_ok"]
        & spec["explosion_prior_ok"]
    )

    # Extinction is assigned during RIDDLER packaging, not applied here.
    spec["milky_way_ebv_assumed"] = np.nan
    spec["host_ebv_assumed"] = np.nan
    spec["extinction_review_required"] = True
    spec["spectrum_frame"] = "observer"
    spec["spectrum_flux_units"] = "erg/s/cm2/Angstrom"

    spec = spec.sort_values(["sn_name", "spec_mjd", "spec_name"])

    # Construct one record per SN without combining different epochs.
    columns = [
        "sn_name", "tier", "classification", "ra", "dec", "z",
        "masterlist_redshift", "masterlist_redshift_err", "masterlist_source",
        "distance_modulus_mag",
        "sigma_mu_pec_mag", "sigma_mu_prior_mag",
        "first_light_mjd", "explosion_mjd_min", "explosion_mjd_max",
        "prior_width_rest_d", "prior_status", "prior_review_note",
        "observational_review", "model_prior_truncated",
        "narrow_model_prior", "distance_review_required",
        "milky_way_ebv_assumed", "host_ebv_assumed",
        "extinction_review_required"
    ]

    sn = spec[columns].drop_duplicates("sn_name").set_index("sn_name")
    groups = spec.groupby("sn_name")

    sn["n_accepted_spectra"] = groups.size()
    sn["n_candidate_spectra"] = groups["spectrum_checks_passed"].sum()
    sn["spectral_span_rest_d"] = groups["phase"].max() - groups["phase"].min()
    sn["minimum_spectral_snr"] = groups["sys_snr"].min()
    sn["median_fractional_spectral_error"] = groups["median_fractional_flux_error"].median()
    sn["repeated_observation_times"] = groups["spec_mjd"].nunique() < groups.size()

    sn["visual_review_pending"] = groups["visual_review_pending"].any()

    # Do not remove individual epochs without recalculating the common prior.
    sn["candidate_for_riddler"] = (
        sn["n_candidate_spectra"].eq(sn["n_accepted_spectra"])
        & ~sn["repeated_observation_times"]
    )

    sn["multi_epoch_candidate"] = (
        sn["candidate_for_riddler"]
        & sn["n_accepted_spectra"].ge(2)
        & sn["spectral_span_rest_d"].ge(
            settings["minimum_spectral_span_rest_d"][tier])
    )

    sn["single_spectrum_candidate"] = (
        sn["candidate_for_riddler"] & sn["n_accepted_spectra"].eq(1)
    )

    sn["review_recommended"] = (
        ~sn["candidate_for_riddler"]
        | sn["observational_review"]
        | sn["distance_review_required"]
        | sn["visual_review_pending"]
        | sn["narrow_model_prior"]
        | sn["model_prior_truncated"]
        | sn["extinction_review_required"]
    )

    sn["spectral_file_paths"] = groups["spectrum_path"].agg(" ; ".join)

    spec["candidate_for_riddler"] = spec["sn_name"].map(sn["candidate_for_riddler"])
    spec["multi_epoch_candidate"] = spec["sn_name"].map(sn["multi_epoch_candidate"])

    return sn.reset_index(), spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sn", help="Prepare only one SN for testing")
    args = parser.parse_args()

    distances = RESULTS / "distances_final"
    output = RESULTS / "input_preparation_final"

    if args.sn:
        output = output / "tests" / args.sn

    output.mkdir(parents=True, exist_ok=True)

    settings = json.loads(
        (RESULTS / "first_light_final/settings.json").read_text()
    )

    cosmology = json.loads((distances / "settings.json").read_text())

    if not (np.isclose(cosmology["H0_km_s_Mpc"], H0)
            and np.isclose(cosmology["Omega_m"], OMEGA_M)):
        raise ValueError("Incorrect cosmology in distance table")

    spectra = pd.read_csv(distances / "mangled_spectra_distances.csv")
    spectra = spectra.loc[spectra["status"].eq("ok")].copy()

    # Distances must refer to the current successfully calibrated sample.
    accepted = pd.read_csv(RESULTS / "spectral_mangling_final/accepted_spectra.csv")
    identity = KEYS + ["classification"]
    if not spectra[identity].sort_values(KEYS).reset_index(drop=True).equals(
            accepted[identity].sort_values(KEYS).reset_index(drop=True)):
        raise ValueError("Distance and calibrated samples differ; rerun distance_modulus.py")
    active = pd.read_csv(PROJECT / "results/selections/spectra_minimum.csv")
    check = spectra[identity].merge(active[identity], on=KEYS, how="left",
                                    suffixes=("_distance", "_active"), validate="one_to_one")
    if not check["classification_distance"].eq(check["classification_active"]).all():
        raise ValueError("Calibrated sample differs from active selection")

    if args.sn:
        spectra = spectra.loc[spectra["sn_name"].eq(args.sn)]

    if spectra.empty or spectra.duplicated(KEYS).any():
        raise ValueError("Empty sample or repeated spectral identifiers")

    if not spectra["z"].gt(0).all():
        raise ValueError("Invalid redshift in calibrated sample")

    spectra = distance_uncertainty(spectra)

    # Prepare each unique spectrum once and reuse it across the tiers.
    checks = []

    print(f"\nPreparing {len(spectra):,} calibrated spectra")

    for i, row in enumerate(spectra.itertuples(index=False), 1):
        checks.append(prepare_spectrum(row, output))

        if i % 100 == 0 or i == len(spectra):
            print(f"Processed {i:,}/{len(spectra):,} spectra")

    spectra = pd.concat([
        spectra.reset_index(drop=True), pd.DataFrame(checks)
    ], axis=1)

    summary = []

    for tier in TIERS:
        if not spectra[f"eligible_{tier}"].any():
            continue

        sn, spec = prepare_tier(spectra, tier, settings)

        folder = output / tier
        folder.mkdir(exist_ok=True)

        sn.to_csv(folder / "riddler_sn_manifest.csv", index=False)
        spec.to_csv(folder / "riddler_spectrum_manifest.csv", index=False)

        multi = sn["multi_epoch_candidate"]

        summary.append({
            "tier": tier,
            "calibrated_spectra": len(spec),
            "calibrated_sne": len(sn),
            "valid_spectral_files": spec["file_ok"].sum(),
            "candidate_sne": sn["candidate_for_riddler"].sum(),
            "multi_epoch_sne": multi.sum(),
            "multi_epoch_spectra": spec["multi_epoch_candidate"].sum(),
            "single_spectrum_sne": sn["single_spectrum_candidate"].sum(),
            "multi_epoch_no_observational_flags":
                (multi & ~sn["observational_review"]).sum(),
            "multi_epoch_distance_review":
                (multi & sn["distance_review_required"]).sum()
        })

    summary = pd.DataFrame(summary)
    summary.to_csv(output / "tier_summary.csv", index=False)

    valid = spectra.loc[spectra["file_ok"]]

    print("\nRIDDLER INPUT PREPARATION")
    print(summary.to_string(index=False))

    if not valid.empty:
        print("\nSpectral uncertainty diagnostics")
        print(f"Median original error: "
              f"{100 * valid['median_original_fractional_error'].median():.2f}%")
        print(f"Median adopted error: "
              f"{100 * valid['median_fractional_flux_error'].median():.2f}%")
        print(f"Spectra affected by error floor: "
              f"{valid['error_floor_fraction'].gt(0).sum()}/{len(valid)}")
        print(f"Median retained pixel fraction: "
              f"{(valid['n_pixels'] / valid['n_pixels_original']).median():.2%}")

    failed = spectra.loc[~spectra["file_ok"]]

    if not failed.empty:
        print("\nFailed spectral files")
        print(failed[KEYS + ["file_problem"]].to_string(index=False))

    print("\nDistance-modulus uncertainty distribution")
    print(spectra.drop_duplicates("sn_name")["sigma_mu_prior_mag"]
          .describe().round(4).to_string())

    preparation_settings = {
        "population_classes": sorted(spectra["classification"].unique().tolist()),
        "H0": H0,
        "Omega_m": OMEGA_M,
        "wave_min_rest_A": WAVE_MIN,
        "wave_max_rest_A": WAVE_MAX,
        "fractional_error_floor": ERROR_FLOOR,
        "peculiar_velocity_kms": PECULIAR_VELOCITY,
        "extra_distance_sigma_mag": DISTANCE_SIGMA,
        "model_age_min_rest_d": settings["model_age_min_rest_d"],
        "model_age_max_rest_d": settings["model_age_max_rest_d"],
        "spectrum_frame": "observer",
        "extinction_corrected": False,
        "extinction_assigned_at_packaging": True,
        "masterlist_redshift_error_used": False
    }

    (output / "settings.json").write_text(
        json.dumps(preparation_settings, indent=2)
    )

    print("\nExtinction and spectral visual review remain pending.")
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()