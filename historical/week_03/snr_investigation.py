from pathlib import Path
import pandas as pd
import numpy as np

# Inspect statistical and systematic spectral SNR values in the DR3 log.
results = Path(__file__).resolve().parent / "results"
spec = pd.read_csv(results / "spectrum_catalogue.csv")

for col in ["stat_snr", "sys_snr"]:
    spec[col] = pd.to_numeric(spec[col], errors="coerce")

# A negative flag such as -9 is not a physical negative SNR.
missing_stat = spec[spec["stat_snr"].isna() | (spec["stat_snr"] <= 0)]
missing_sys = spec[spec["sys_snr"].isna() | (spec["sys_snr"] <= 0)]
print("Spectra with unavailable statistical SNR:", len(missing_stat))
print("Spectra with unavailable systematic SNR:", len(missing_sys))
print("\nStatistical SNR flags:")
print(missing_stat["stat_snr"].value_counts(dropna=False).head(10))

print("\nInstrument distribution of unavailable statistical SNR:")
print(missing_stat["instrument"].value_counts().head(15))
print("\nStatistical versus systematic SNR availability:")
print(pd.crosstab(spec["stat_snr"] > 0, spec["sys_snr"] > 0))

# Examine an example EFOSC2 spectrum with a missing statistical estimate.
example = spec[
    (spec["instrument"] == "EFOSC2") & (spec["stat_snr"] <= 0)
]
if not example.empty:
    row = example.iloc[0]
    spectrum = pd.read_csv(
        row["spec_file"], sep=r"\s+", comment="#", header=None,
        usecols=[0, 1, 2, 3], names=["wave", "flux", "stat_err", "sys_err"]
    )
    print("\nExample spectrum:", row["spec_name"])
    print("Valid statistical uncertainties:", (spectrum["stat_err"] > 0).sum())
    print("Valid systematic uncertainties:", (spectrum["sys_err"] > 0).sum())

# Availability differs by instrument, so the SNR columns need checking.


# Check the flux-based estimate on spectra with and without statistical errors.
for name in ["2023suz", "ZTF18aabssme"]:
    matches = spec[spec["sn_name"] == name]
    if name == "ZTF18aabssme":
        matches = matches[matches["stat_snr"] > 0]

    if matches.empty:
        print(f"\n{name}: no suitable spectrum found")
        continue

    row = matches.iloc[0]
    spectrum = pd.read_csv(
        row["spec_file"], sep=r"\s+", comment="#", header=None,
        usecols=[1], names=["flux"]
    )

    # Use the median flux divided by its standard deviation in each group of ten.
    flux = spectrum["flux"].to_numpy(dtype=float)
    estimates = []
    for i in range(0, len(flux) - 9, 10):
        group = flux[i:i + 10]
        signal = np.median(group)
        noise = np.std(group, ddof=1)
        if np.isfinite(signal) and np.isfinite(noise) and signal > 0 and noise > 0:
            estimates.append(signal / noise)

    estimate = np.mean(estimates) if estimates else np.nan
    print(f"\n{name}: {row['spec_name']}")
    print(f"Empirical SNR: {estimate:.2f}")
    print(f"Statistical SNR: {row['stat_snr']}")
    print(f"Systematic SNR: {row['sys_snr']}")


# Check two spectra of ZTF18aaasvcd
names = [
    "ZTF18aaasvcd_0_20180216_SEDM.DAT",
    "ZTF18aaasvcd_1_20180216_SEDM.DAT"
]

print("\nEmpirical SNR for ZTF18aaasvcd:")

for name in names:

    row = spec[spec["spec_name"] == name]

    if row.empty:
        print(f"Spectrum not found: {name}")
        continue

    file = row.iloc[0]["spec_file"]

    flux = np.loadtxt(
        file,
        usecols=1,
        comments="#"
    )

    estimates = []

    for i in range(0, len(flux) - 9, 10):

        values = flux[i:i + 10]

        if not np.all(np.isfinite(values)):
            continue

        signal = np.median(values)
        noise = np.std(values, ddof=1)

        if signal > 0 and noise > 0:
            estimates.append(signal / noise)

    snr = np.mean(estimates) if estimates else np.nan

    print(f"{name}: {snr:.2f}")