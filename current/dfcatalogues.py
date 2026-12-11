from pathlib import Path
import numpy as np
import pandas as pd

# Data locations
project = Path(__file__).resolve().parents[1]
data = project / "data" / "dr3_kris"
results = project / "results"
results.mkdir(exist_ok=True)

# Find the light curves
files = sorted((data / "lightcurves").glob("*_LC.csv"))

sn = pd.DataFrame({
    "sn_name": [p.name.removesuffix("_LC.csv") for p in files],
    "lc_file": [str(p) for p in files]
})

# Add the SALT2 light-curve parameters
salt = pd.read_csv(
    data / "tables/saltfit/ztfdr3_salt2-T21params_gri.csv"
)

salt.columns = salt.columns.str.strip()
salt = salt.rename(columns={"ztfname": "sn_name"})
salt["sn_name"] = salt["sn_name"].str.strip()

sn = sn.merge(salt, on="sn_name", how="left", validate="one_to_one")

# Add object metadata from the DR3 masterlist without replacing SALT2 redshifts.
master_files = sorted(
    p for p in (data / "tables/object_lists").rglob("*.csv")
    if "masterlist" in p.stem.lower().replace("_", "").replace("-", "")
)

if len(master_files) != 1:
    raise ValueError(f"Expected one DR3 masterlist, found: {master_files}")

master = pd.read_csv(master_files[0])
master.columns = master.columns.str.strip()

master = master.rename(columns={
    "ztfname": "sn_name",
    "redshift": "masterlist_redshift",
    "redshift_err": "masterlist_redshift_err",
    "source": "masterlist_source",
    "specs": "masterlist_specs"
})

master["sn_name"] = master["sn_name"].str.strip()

metadata = [
    "sn_name", "TNS_prefix", "TNS", "ra", "dec", "classification",
    "probability", "masterlist_redshift", "masterlist_redshift_err",
    "masterlist_source", "masterlist_specs"
]

master = master[metadata].copy()

for column in ["ra", "dec", "masterlist_redshift",
               "masterlist_redshift_err", "probability"]:
    master[column] = pd.to_numeric(master[column], errors="coerce")

# Invalid coordinates cannot be used for Galactic extinction estimates.
invalid_coords = (
    ~master["ra"].between(0, 360, inclusive="left")
    | ~master["dec"].between(-90, 90)
)

master.loc[invalid_coords, ["ra", "dec"]] = np.nan

overlap = (set(sn.columns) & set(metadata)) - {"sn_name"}

if overlap:
    raise ValueError(f"Overlapping SALT2 and masterlist columns: {sorted(overlap)}")

sn = sn.merge(master, on="sn_name", how="left", validate="one_to_one")

# Read the official DR3 spectroscopic log
spec = pd.read_csv(
    data / "tables/object_lists/ztfdr3_spectroscopic_log.csv"
)

spec.columns = spec.columns.str.strip()

spec = spec.rename(columns={
    "filename": "spec_name",
    "ztfname": "sn_name",
    "mjd_obs": "spec_mjd",
    "s2n_stat": "stat_snr",
    "s2n_sys": "sys_snr"
})

for column in ["spec_name", "sn_name", "telescope", "instrument"]:
    spec[column] = spec[column].str.strip()

# Locate each spectrum and add its supernova properties
spec["spec_file"] = spec["spec_name"].apply(
    lambda name: str(data / "spectra/standardised" / name)
)

spec = spec.merge(
    sn[["sn_name", "z", "t0", "t0_err", "fitquality_flag"]],
    on="sn_name",
    how="left",
    validate="many_to_one"
)

# Calculate rest-frame phase relative to SALT2 maximum
for column in ["z", "t0", "t0_err"]:
    spec[column] = pd.to_numeric(spec[column], errors="coerce")

for column in ["spec_mjd", "stat_snr", "sys_snr"]:
    spec[column] = pd.to_numeric(spec[column], errors="coerce")

spec["phase"] = (spec["spec_mjd"] - spec["t0"]) / (1 + spec["z"])
spec["phase_err_t0"] = spec["t0_err"] / (1 + spec["z"])

spec.loc[
    (spec["z"] <= -1) | ~np.isfinite(spec["phase"]),
    "phase"
] = np.nan

# Save the catalogues
sn.to_csv(results / "sn_catalogue.csv", index=False)
spec.to_csv(results / "spectrum_catalogue.csv", index=False)

print(f"Supernovae: {len(sn):,}")
print(f"Spectra: {len(spec):,}")
print(f"Spectra without phase: {spec['phase'].isna().sum():,}")
print(f"Spectra without valid systematic SNR: "
      f"{(spec['sys_snr'].isna() | (spec['sys_snr'] <= 0)).sum():,}")
print(f"Supernovae without valid coordinates: "
      f"{sn[['ra', 'dec']].isna().any(axis=1).sum():,}")
print(f"Supernovae without masterlist classification: "
      f"{sn['classification'].isna().sum():,}")
