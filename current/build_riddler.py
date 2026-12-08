"""Package one ZTF supernova for the cloned RIDDLER repository.

Run from the project root:
    python current/build_riddler.py

Creates C:\\riddler\\Inputs\\Objects\\ZTF21aaqytjr with:
    - one headered, comma-separated .dat file per accepted spectrum
    - ZTF21aaqytjr_times.csv (MJD, same chronological file order)
    - ZTF21aaqytjr_properties.csv (RIDDLER's exact example columns)

This copies/reformats existing data
"""
from pathlib import Path
import argparse
import shutil
import tempfile

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_RIDDLER = Path(r"C:\riddler")
DEFAULT_SN = "ZTF21aaqytjr"
PROPERTY_COLUMNS = [
    "Redshift", "Distance_modulus", "Distance_modulus_err",
    "E(B-V)_MW", "Rv_MW", "E(B-V)_host", "E(B-V)_host_err",
    "Rv_host", "Rv_host_err", "t_exp_min", "t_exp_max",
]


def is_true(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def input_path(value, project):
    path = Path(str(value))
    if path.is_file():
        return path
    if not path.is_absolute() and (project / path).is_file():
        return project / path
    raise FileNotFoundError(f"Cannot find spectrum: {value}")


def required_number(row, key):
    value = pd.to_numeric(row[key], errors="coerce")
    if not np.isfinite(value):
        raise ValueError(f"Invalid {key}: {row[key]}")
    return float(value)


def package(project, riddler, name):
    source = project / "results" / "riddler" / "input_preparation"
    sne_path = source / "riddler_sn_manifest.csv"
    spec_path = source / "riddler_spectrum_manifest.csv"
    for path in (sne_path, spec_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run prepare_riddler_inputs.py first")

    sne = pd.read_csv(sne_path)
    spectra = pd.read_csv(spec_path)
    object_row = sne.loc[sne["sn_name"] == name]
    if len(object_row) != 1:
        raise ValueError(f"Expected one supernova manifest record for {name}; got {len(object_row)}")
    sn = object_row.iloc[0]
    if not is_true(sn["candidate_for_riddler"]):
        raise ValueError(f"{name} is not a current candidate: {sn.get('review_reason', '')}")

    observations = spectra.loc[spectra["sn_name"] == name].copy()
    if observations.empty or not observations["candidate_for_riddler"].map(is_true).all():
        raise ValueError(f"No complete set of candidate spectra for {name}")
    if observations["spec_name"].duplicated().any():
        raise ValueError("Duplicate spectral filenames for this object")
    observations["spec_mjd"] = pd.to_numeric(observations["spec_mjd"], errors="coerce")
    if observations["spec_mjd"].isna().any():
        raise ValueError("Missing/non-numeric spectral observation times")
    observations = observations.sort_values(["spec_mjd", "spec_name"]).reset_index(drop=True)

    z = required_number(sn, "z")
    mu = required_number(sn, "distance_modulus_mag")
    sigma_mu = required_number(sn, "sigma_mu_prior_mag")
    t_min = required_number(sn, "explosion_mjd_min")
    t_max = required_number(sn, "explosion_mjd_max")
    if z <= 0 or sigma_mu <= 0 or t_min >= t_max:
        raise ValueError("Invalid redshift, distance uncertainty, or explosion prior")

    times = observations["spec_mjd"].to_numpy(dtype=float)
    # Cross-check the assumed 5--30 rest-frame-day model window at BOTH prior ends.
    # This is preliminary until the specific model family is inspected.
    age_if_earliest = (times - t_min) / (1 + z)
    age_if_latest = (times - t_max) / (1 + z)
    if np.any(age_if_earliest > 30 + 1e-5) or np.any(age_if_latest < 5 - 1e-5):
        raise ValueError("Explosion interval allows at least one spectral age outside 5--30 days")

    properties = dict(zip(PROPERTY_COLUMNS, [
        z, mu, sigma_mu,
        0.0, 3.1,          # temporary fixed Milky Way extinction
        0.0, 0.0, 3.1, 0.0,  # temporary fixed host extinction
        t_min, t_max,
    ]))

    objects_dir = riddler / "Inputs" / "Objects"
    if not objects_dir.is_dir():
        raise FileNotFoundError(f"RIDDLER Inputs/Objects directory not found: {objects_dir}")
    destination = objects_dir / name
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; inspect it before replacing anything")

    with tempfile.TemporaryDirectory(prefix="_riddler_pack_", dir=objects_dir) as tmp:
        staged = Path(tmp) / name
        staged.mkdir()
        for i, row in enumerate(observations.itertuples(index=False), start=1):
            original_file = input_path(row.spectrum_path, project)
            values = np.loadtxt(original_file, comments="#", ndmin=2)
            if values.shape[1] != 4 or len(values) < 2:
                raise ValueError(f"Expected a four-column numeric spectrum: {original_file}")
            wavelength, flux, flux_err, weight = values.T
            if (not np.isfinite(values).all() or np.any(np.diff(wavelength) <= 0)
                    or np.any(wavelength <= 0) or np.any(flux_err <= 0)
                    or np.any((weight < 0) | (weight > 1))):
                raise ValueError(f"Invalid spectral values: {original_file}")
            # Prefix chronologically to make lexical ordering agree with times.csv.
            filename = f"{name}_{i:02d}_{Path(row.spec_name).stem}.dat"
            outfile = staged / filename
            np.savetxt(outfile, values, delimiter=",", fmt="%.10e",
                       header="wavelength,flux,flux_err,weight", comments="")
            # Check the exact CSV layout of the copied input file.
            reloaded = pd.read_csv(outfile)
            if (reloaded.columns.tolist() != ["wavelength", "flux", "flux_err", "weight"]
                    or len(reloaded) != len(values)
                    or not np.allclose(reloaded.to_numpy(), values, rtol=1e-9, atol=0)):
                raise ValueError(f"Converted spectral file failed readback: {outfile}")

        pd.DataFrame({"Time": times}).to_csv(staged / f"{name}_times.csv", index=False)
        pd.DataFrame([properties], columns=PROPERTY_COLUMNS).to_csv(
            staged / f"{name}_properties.csv", index=False)
        # A local sanity check: filename chronology and times row count agree.
        converted = sorted(staged.glob("*.dat"))
        if len(converted) != len(times) or np.any(np.diff(times) <= 0):
            raise ValueError("Unexpected spectral ordering or duplicate observation times")
        shutil.move(str(staged), str(destination))

    print(f"Created: {destination}")
    print(f"Spectra: {len(observations)}; observations ordered by MJD")
    print(f"Redshift: {z:.6f}; mu: {mu:.5f} +/- {sigma_mu:.5f} mag")
    print(f"Explosion epoch (MJD): [{t_min:.6f}, {t_max:.6f}]")
    print("MW/host E(B-V): fixed to 0 for this preliminary fit")
    print("\nFile and observation-time mapping:")
    for i, (row, mjd) in enumerate(zip(observations.itertuples(index=False), times), start=1):
        print(f"  {i:02d}. MJD {mjd:.5f} | {row.spec_name}")
    print("\nPackage generated.")
    


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--riddler", type=Path, default=DEFAULT_RIDDLER)
    parser.add_argument("--sn", default=DEFAULT_SN)
    args = parser.parse_args()
    package(args.project.resolve(), args.riddler.resolve(), args.sn)


if __name__ == "__main__":
    main()
