"""Package one ZTF supernova for RIDDLER.

Run:
    python current/build_riddler.py
    python current/build_riddler.py --sn ZTF21aaqytjr --tier gold
"""

from pathlib import Path
import argparse
import shutil
import tempfile
import json

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_RIDDLER = Path(r"C:\riddler")
DEFAULT_SN = "ZTF21aaqytjr"

TIERS = ("gold", "silver", "bronze")

RV = 3.1
SFD_SCALE = 0.86  # Schlafly & Finkbeiner (2011) recalibration

PROPERTY_COLUMNS = [
    "Redshift", "Distance_modulus", "Distance_modulus_err",
    "E(B-V)_MW", "Rv_MW", "E(B-V)_host", "E(B-V)_host_err",
    "Rv_host", "Rv_host_err", "t_exp_min", "t_exp_max"
]


def is_true(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def galactic_reddening(project, name, args):
    """Estimate Galactic reddening along the SN line of sight."""

    # Allow a separately verified Galactic E(B-V) measurement.
    if args.mw_ebv is not None:
        if not np.isfinite(args.mw_ebv) or args.mw_ebv < 0:
            raise ValueError("Invalid Galactic E(B-V)")
        print(f"Using supplied Galactic E(B-V): {args.mw_ebv:.5f} mag")
        return args.mw_ebv

    from sfdmap2 import sfdmap

    if args.ra is not None and args.dec is not None:
        ra, dec = args.ra, args.dec

    else:
        catalogue = pd.read_csv(project / "results/sn_catalogue.csv")
        catalogue.columns = catalogue.columns.str.strip().str.lower()

        selected = catalogue.loc[catalogue["sn_name"].eq(name)]

        if len(selected) != 1:
            raise ValueError(f"Expected one catalogue entry for {name}")

        if not {"ra", "dec"}.issubset(catalogue.columns):
            raise ValueError(
                "SN coordinates unavailable in catalogue. "
                "Supply --ra and --dec in degrees."
            )

        ra = float(selected.iloc[0]["ra"])
        dec = float(selected.iloc[0]["dec"])

    if not (np.isfinite(ra) and np.isfinite(dec)
            and 0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("Invalid SN coordinates")

    dust_map = sfdmap.SFDMap(
        str(project / "data/sfddata-master"),
        scaling=1.0
    )

    sfd_ebv = float(dust_map.ebv(ra, dec))
    ebv = SFD_SCALE * sfd_ebv

    if not np.isfinite(ebv) or ebv < 0:
        raise ValueError("Invalid dust-map reddening")

    print(f"Coordinates: RA={ra:.6f}, Dec={dec:.6f} deg")
    print(f"SFD reddening: {sfd_ebv:.5f} mag")
    print(f"Recalibrated Galactic E(B-V): {ebv:.5f} mag")

    return ebv


def package(args):
    """Package a complete tier-specific spectral sequence."""

    project = args.project
    riddler = args.riddler
    name = args.sn
    tier = args.tier

    root = project / "results/riddler/input_preparation_final"
    source = root / tier

    sne = pd.read_csv(source / "riddler_sn_manifest.csv")
    spectra = pd.read_csv(source / "riddler_spectrum_manifest.csv")
    settings = json.loads((root / "settings.json").read_text())

    selected = sne.loc[sne["sn_name"].eq(name)]

    if len(selected) != 1:
        raise ValueError(f"Expected one manifest entry for {name}")

    sn = selected.iloc[0]

    if not is_true(sn["candidate_for_riddler"]):
        raise ValueError(f"{name} is not a valid {tier} candidate")

    observations = spectra.loc[spectra["sn_name"].eq(name)].copy()

    if observations.empty or not observations["candidate_for_riddler"].map(is_true).all():
        raise ValueError("Incomplete candidate spectral sequence")

    observations = observations.sort_values(
        ["spec_mjd", "spec_name"]
    ).reset_index(drop=True)

    if observations["spec_name"].duplicated().any():
        raise ValueError("Repeated spectral filenames")

    if len(observations) != sn["n_accepted_spectra"]:
        raise ValueError("Spectral count differs from SN manifest")

    z = float(sn["z"])
    mu = float(sn["distance_modulus_mag"])
    sigma_mu = float(sn["sigma_mu_prior_mag"])
    t_min = float(sn["explosion_mjd_min"])
    t_max = float(sn["explosion_mjd_max"])

    if (not np.isfinite([z, mu, sigma_mu, t_min, t_max]).all()
            or z <= 0 or sigma_mu <= 0 or t_min >= t_max):
        raise ValueError("Invalid redshift, distance or explosion prior")

    times = observations["spec_mjd"].to_numpy(dtype=float)

    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Spectral times must be strictly increasing")

    # Check the complete explosion interval against the emulator ages.
    age_min = (times - t_max) / (1 + z)
    age_max = (times - t_min) / (1 + z)

    if (np.any(age_min < settings["model_age_min_rest_d"] - 1e-5)
            or np.any(age_max > settings["model_age_max_rest_d"] + 1e-5)):
        raise ValueError("Explosion prior extends outside the model age range")

    mw_ebv = galactic_reddening(project, name, args)

    # RIDDLER uses -999 in both host E(B-V) fields for an exponential prior.
    # Galactic extinction is supplied to RIDDLER, not applied to the input flux.
    properties = dict(zip(PROPERTY_COLUMNS, [
        z, mu, sigma_mu,
        mw_ebv, RV,
        -999.0, -999.0, RV, 0.0,
        t_min, t_max
    ]))

    # Keep distinct spectral selections and existing fit checkpoints separate.
    object_name = args.object_name or f"{name}_{tier}"
    if not object_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                              for c in object_name):
        raise ValueError("Invalid RIDDLER object name")

    objects_dir = riddler / "Inputs/Objects"
    destination = objects_dir / object_name

    if not objects_dir.is_dir():
        raise FileNotFoundError(objects_dir)

    if destination.exists():
        raise FileExistsError(f"{destination} already exists")

    with tempfile.TemporaryDirectory(dir=objects_dir) as tmp:
        staged = Path(tmp) / object_name
        staged.mkdir()

        for i, row in enumerate(observations.itertuples(index=False), 1):
            path = Path(row.spectrum_path)

            if not path.is_absolute():
                path = project / path

            data = np.loadtxt(path, ndmin=2)

            if data.shape[1] != 4 or len(data) < 2:
                raise ValueError(f"Invalid four-column spectrum: {path}")

            wave, flux, error, weight = data.T

            if (not np.isfinite(data).all()
                    or np.any(wave <= 0)
                    or np.any(np.diff(wave) <= 0)
                    or np.any(error <= 0)
                    or np.any((weight < 0) | (weight > 1))):
                raise ValueError(f"Invalid spectral values: {path}")

            # The prepared files remain in the observer frame.
            rest_wave = wave / (1 + z)

            if (rest_wave.min() < settings["wave_min_rest_A"] - 1e-5
                    or rest_wave.max() > settings["wave_max_rest_A"] + 1e-5):
                raise ValueError(f"Spectrum outside fitting range: {path}")

            # Chronological prefixes align lexical filename ordering
            # with the observation times supplied to RIDDLER.
            filename = f"{object_name}_{i:03d}_{Path(row.spec_name).stem}.dat"

            np.savetxt(
                staged / filename, data,
                delimiter=",", fmt="%.12e",
                header="wavelength,flux,flux_err,weight",
                comments=""
            )

        pd.DataFrame({"Time": times}).to_csv(
            staged / f"{object_name}_times.csv", index=False
        )

        pd.DataFrame([properties], columns=PROPERTY_COLUMNS).to_csv(
            staged / f"{object_name}_properties.csv", index=False
        )

        shutil.move(str(staged), str(destination))

    print("\nRIDDLER INPUT PACKAGE")
    print(f"SN: {name}")
    print(f"Tier: {tier}")
    print(f"Classification: {sn['classification']}")
    print(f"RIDDLER object: {object_name}")
    print(f"Spectra: {len(observations)}")
    print(f"Rest-frame spectral span: {(times[-1]-times[0])/(1+z):.3f} d")
    print(f"Redshift: {z:.6f}")
    print(f"Distance modulus: {mu:.4f} +/- {sigma_mu:.4f} mag")
    print(f"Explosion prior: [{t_min:.5f}, {t_max:.5f}] MJD")
    print(f"Prior width: {(t_max-t_min)/(1+z):.3f} rest-frame days")
    print(f"Galactic E(B-V): {mw_ebv:.5f} mag")
    print("Host E(B-V): exponential prior (RIDDLER -999 convention)")

    print("\nSpectral sequence")

    for i, row in enumerate(observations.itertuples(index=False), 1):
        print(f"{i:03d}. MJD {row.spec_mjd:.5f} | "
              f"Phase {row.phase:+.3f} d | {row.spec_name}")

    if is_true(sn["distance_review_required"]):
        print("\nWARNING: Redshift-based distance requires review.")

    if is_true(sn["observational_review"]):
        print("WARNING: Explosion prior requires observational review.")

    if is_true(sn["visual_review_pending"]):
        print("WARNING: Spectral visual review pending.")

    print(f"\nCreated: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--riddler", type=Path, default=DEFAULT_RIDDLER)
    parser.add_argument("--sn", default=DEFAULT_SN)
    parser.add_argument("--tier", choices=TIERS, default="gold")
    parser.add_argument("--object-name", help="Optional distinct RIDDLER object identifier")
    parser.add_argument("--ra", type=float)
    parser.add_argument("--dec", type=float)
    parser.add_argument("--mw-ebv", type=float)

    args = parser.parse_args()

    if (args.ra is None) != (args.dec is None):
        parser.error("Supply both RA and Dec in degrees")

    package(args)


if __name__ == "__main__":
    main()
