from pathlib import Path
import pandas as pd

# Check that catalogue matching and light-curve fits provide usable phases.
results = Path(__file__).resolve().parent / "results"
sn = pd.read_csv(results / "sn_catalogue.csv")
spec = pd.read_csv(results / "spectrum_catalogue.csv")

print("Supernovae:", len(sn))
print("Spectra:", len(spec))
print("Unique SN names:", sn["sn_name"].nunique())
print("Unique spectra:", spec["spec_name"].nunique())
print("Spectra unmatched to SNe:", (~spec["sn_name"].isin(sn["sn_name"])).sum())
print("Missing redshifts:", sn["z"].isna().sum())
print("Missing maximum-light times:", sn["t0"].isna().sum())

# Investigate the missing maximum-light uncertainties.
missing = sn[sn["t0_err"].isna()]
affected = spec[spec["sn_name"].isin(missing["sn_name"])]
print("\nSNe missing t0 uncertainty:", len(missing))
print("Affected spectra:", len(affected))
print("Affected spectra between -11 and +5 d:", affected["phase"].between(-11, 5).sum())

print("\nFit quality flags for those SNe:")
print(missing["fitquality_flag"].value_counts(dropna=False))
print("\nLight-curve coverage flags for those SNe:")
print(missing["lccoverage_flag"].value_counts(dropna=False))
print("\nMissing fitted probabilities:", missing["fitprob"].isna().sum())

# Examples of rest-frame spectral phases, sorted by object.
columns = ["sn_name", "instrument", "z", "spec_mjd", "t0", "phase", "phase_err_t0"]
print("\nExample phases:")
print(spec[columns].dropna(subset=["phase"]).head(10).round(3).to_string(index=False))

# Missing uncertainty does not by itself mean the fitted t0 is unavailable.
