from pathlib import Path
import numpy as np
import pandas as pd

# Data locations
project = Path(__file__).resolve().parents[2]
data = project / "data" / "dr3_kris"
results = Path(__file__).resolve().parent / "results"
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
