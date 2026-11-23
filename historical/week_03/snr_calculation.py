from pathlib import Path
import numpy as np
import pandas as pd

# Estimate spectral SNR from the flux variation in groups of 10 points.
# This is approximate: real spectral features can contribute to the variation.
results = Path(__file__).resolve().parent / "results"
spec = pd.read_csv(results / "spectrum_catalogue.csv")

snr_values = []
valid_groups = []

for i, file in enumerate(spec["spec_file"], 1):
    try:
        spectrum = pd.read_csv(
            file, sep=r"\s+", comment="#", header=None,
            usecols=[1], names=["flux"]
        )
        flux = spectrum["flux"].to_numpy(dtype=float)
        estimates = []
        for j in range(0, len(flux) - 9, 10):
            values = flux[j:j + 10]
            signal = np.median(values)
            noise = np.std(values, ddof=1)
            if np.isfinite(signal) and np.isfinite(noise) and signal > 0 and noise > 0:
                estimates.append(signal / noise)
        snr_values.append(np.mean(estimates) if estimates else np.nan)
        valid_groups.append(len(estimates))
    except (OSError, ValueError):
        snr_values.append(np.nan)
        valid_groups.append(0)

    if i % 2000 == 0:
        print(f"Processed {i:,} of {len(spec):,} spectra")

spec["snr_empirical"] = snr_values
spec["snr_groups"] = valid_groups
spec.to_csv(results / "spectrum_catalogue_snr.csv", index=False)
print("Spectra analysed:", len(spec))
print("Missing empirical SNR:", spec["snr_empirical"].isna().sum())
