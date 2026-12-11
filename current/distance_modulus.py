"""Calculate redshift-based luminosity distances for the active spectral sample."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results/riddler"
GP_INPUT = RESULTS / "gp_photometry_final/gp_at_spectral_epochs_wide.csv"
MANGLING_INPUT = RESULTS / "spectral_mangling_final/mangling_summary.csv"
OUTPUT = RESULTS / "distances_final"

# Cosmology adopted in RIDDLER III
H0, OMEGA_M = 67.4, 0.315
TIERS = ("gold", "silver", "bronze")
KEYS = ["sn_name", "spec_name"]
Z_TOL = 1e-8


def check_population(left, right, label):
    columns = KEYS + ["classification"]
    for table in (left, right):
        if table.duplicated(KEYS).any() or table[columns].isna().any().any():
            raise ValueError(f"Invalid spectrum identifiers or classifications: {label}")

    if not left[columns].sort_values(KEYS).reset_index(drop=True).equals(
        right[columns].sort_values(KEYS).reset_index(drop=True)
    ):
        raise ValueError(f"Population mismatch: {label}")


def main():
    gp = pd.read_csv(GP_INPUT)
    active = pd.read_csv(PROJECT / "results/selections/spectra_minimum.csv")
    summary = pd.read_csv(MANGLING_INPUT)
    catalogue = pd.read_csv(PROJECT / "results/sn_catalogue.csv")

    check_population(gp, active, "GP and active selection")
    ready = gp["ready_for_mangling"].astype(str).str.lower().eq("true")
    check_population(summary, gp.loc[ready], "mangling and GP candidates")

    # Use the same redshift as the spectral phase and GP calculations.
    gp["z"] = pd.to_numeric(gp["z"], errors="coerce")

    if gp.empty or not (np.isfinite(gp["z"]) & gp["z"].gt(0) & gp["z"].le(0.06)).all():
        raise ValueError("Invalid redshifts in GP sample")

    if gp.groupby("sn_name")[["z", "classification"]].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Inconsistent redshift or classification within a SN")

    sne = gp[["sn_name", "z", "classification"]].drop_duplicates("sn_name").copy()

    # Preserve catalogue measurements without substituting a different redshift.
    metadata = ["sn_name", "ra", "dec", "masterlist_redshift",
                "masterlist_redshift_err", "masterlist_source"]

    sne = sne.merge(catalogue[metadata], on="sn_name", how="left", validate="one_to_one")

    for column in ["masterlist_redshift", "masterlist_redshift_err"]:
        sne[column] = pd.to_numeric(sne[column], errors="coerce")

    error = sne["masterlist_redshift_err"]
    sne["masterlist_redshift_err"] = error.where(np.isfinite(error) & error.gt(0))

    sne["masterlist_redshift_available"] = (
        np.isfinite(sne["masterlist_redshift"])
        & sne["masterlist_redshift"].gt(0)
    )

    sne["redshift_matches_masterlist"] = (
        sne["masterlist_redshift_available"]
        & np.isclose(sne["z"], sne["masterlist_redshift"], rtol=0, atol=Z_TOL)
    )

    cosmology = FlatLambdaCDM(H0=H0, Om0=OMEGA_M)
    z = sne["z"].to_numpy()
    distance = cosmology.luminosity_distance(z)

    sne["luminosity_distance_Mpc"] = distance.to_value(u.Mpc)
    sne["luminosity_distance_cm"] = distance.to_value(u.cm)
    sne["distance_modulus_mag"] = cosmology.distmod(z).value

    # Associate the distances with accepted spectra only.
    mangled = summary.loc[summary["status"].eq("ok")].copy()

    if mangled.empty:
        raise ValueError("No successfully calibrated spectra")

    mangled["z"] = pd.to_numeric(mangled["z"], errors="coerce")
    expected_z = mangled["sn_name"].map(sne.set_index("sn_name")["z"])

    if not np.isclose(mangled["z"], expected_z, rtol=0, atol=1e-10).all():
        raise ValueError("Redshift mismatch between GP and mangling samples")

    mangled = mangled.merge(
        sne.drop(columns=["z", "classification"]),
        on="sn_name", how="left", validate="many_to_one"
    )

    if not np.isfinite(mangled["luminosity_distance_cm"]).all():
        raise ValueError("Missing distances for calibrated spectra")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    sne.to_csv(OUTPUT / "sn_distances.csv", index=False)
    mangled.to_csv(OUTPUT / "mangled_spectra_distances.csv", index=False)

    settings = {
        "cosmology": "FlatLambdaCDM",
        "H0_km_s_Mpc": H0,
        "Omega_m": OMEGA_M,
        "Omega_lambda": 1 - OMEGA_M,
        "gp_input": str(GP_INPUT),
        "mangling_input": str(MANGLING_INPUT),
        "population_classes": sorted(sne["classification"].unique().tolist()),
        "distance_method": "Redshift-based cosmological luminosity distance",
        "redshift_source": "Redshift used in SALT2 phase calculations",
        "masterlist_match_tolerance": Z_TOL,
        "peculiar_velocity_correction_applied": False,
        "distance_uncertainty_included": False,
        "distance_uncertainty_stage": "prepare_riddler_inputs.py",
        "masterlist_redshift_error_used_in_distance": False
    }

    (OUTPUT / "settings.json").write_text(json.dumps(settings, indent=2))

    print(f"\nFlat Lambda-CDM: H0={H0}, Om0={OMEGA_M}")
    print(f"Distances calculated for {len(sne):,} SNe")
    print(f"Calibrated spectra with distances: {len(mangled):,}")
    print(f"Unique calibrated SNe: {mangled['sn_name'].nunique():,}")

    print("\nCumulative samples with luminosity distances")

    for tier in TIERS:
        selected = mangled.loc[mangled[f"eligible_{tier}"].astype(str).str.lower().eq("true")]
        print(f"{tier.capitalize()}: {len(selected):,} spectra, "
              f"{selected['sn_name'].nunique():,} SNe")

    calibrated = mangled.drop_duplicates("sn_name")
    available = calibrated["masterlist_redshift_available"]
    matching = calibrated["redshift_matches_masterlist"]

    print("\nRedshift provenance (calibrated SNe)")
    print(f"Missing masterlist redshifts: {(~available).sum():,}")
    print(f"Different masterlist redshifts: {(available & ~matching).sum():,}")
    print(f"Matching redshifts with reported uncertainty: "
          f"{(matching & calibrated['masterlist_redshift_err'].notna()).sum():,}")
    print(f"Nearby SNe (z < 0.005): {calibrated['z'].lt(0.005).sum():,}")

    columns = ["z", "luminosity_distance_Mpc", "distance_modulus_mag"]

    print("\nDistance distribution for calibrated SNe")
    print(calibrated[columns].describe().round(4).to_string())
    print(f"\nSaved results to {OUTPUT}")


if __name__ == "__main__":
    main()
