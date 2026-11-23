from pathlib import Path
import pandas as pd

# Test preliminary redshift, rest-frame phase and empirical SNR cuts.
results = Path(__file__).resolve().parent / "results"
output = results / "historical_empirical_snr"
output.mkdir(exist_ok=True)
spec = pd.read_csv(results / "spectrum_catalogue_snr.csv")

max_z = 0.06
phase_min = -11
phase_max = 5
min_snr = 10

nearby = spec[spec["z"].between(0, max_z)]
phased = nearby[nearby["phase"].between(phase_min, phase_max)]
selected = phased[phased["snr_empirical"] >= min_snr]
counts = selected["sn_name"].value_counts()
multi = selected[selected["sn_name"].isin(counts[counts >= 2].index)]

stages = [
    ("Full DR3", spec),
    ("Redshift <= 0.06", nearby),
    ("Phase -11 to +5 days", phased),
    ("Empirical SNR >= 10", selected),
    ("At least 2 spectra per SN", multi)
]
cutflow = pd.DataFrame([
    {"selection": label, "n_sne": part["sn_name"].nunique(), "n_spectra": len(part)}
    for label, part in stages
])

print(cutflow.to_string(index=False))
print(f"\nFinal selection: {multi['sn_name'].nunique():,} SNe and {len(multi):,} spectra")
cutflow.to_csv(output / "cutflow_empirical.csv", index=False)
