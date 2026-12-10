from pathlib import Path
import numpy as np
import pandas as pd

# Selection settings
max_z = 0.06
phase_min = -11
phase_max = 5
min_snr = 10
min_snr_extended = 9
epoch_gaps = [1, 2, 3, 4, 5]   # Minimum separation in rest-frame days

# Data locations
project = Path(__file__).resolve().parents[1]
results = project / "results"
output = results / "selections"
output.mkdir(exist_ok=True)

spec = pd.read_csv(results / "spectrum_catalogue.csv")

# Apply the selection cuts in order
nearby = spec[spec["z"].between(0, max_z)]
phased = nearby[nearby["phase"].between(phase_min, phase_max)]
selected = phased[phased["sys_snr"] >= min_snr]

# Find SNe with at least two qualifying spectrum files
counts = selected["sn_name"].value_counts()
multi = selected[selected["sn_name"].isin(counts[counts >= 2].index)]

# Keep a wider sample for investigating unusual SNe
discovery = spec[
    spec["phase"].between(phase_min, phase_max)
    & (spec["sys_snr"] >= min_snr)
]

# Record how many SNe and spectra remain after each cut
stages = [
    ("Full DR3", spec),
    (f"z <= {max_z}", nearby),
    (f"Phase {phase_min} to +{phase_max} d", phased),
    (f"Systematic SNR >= {min_snr}", selected),
    ("At least 2 spectra", multi)
]

cutflow = pd.DataFrame([
    {
        "selection": label,
        "n_sne": df["sn_name"].nunique(),
        "n_spectra": len(df)
    }
    for label, df in stages
])

print("\nSpectral selection")
print(cutflow.to_string(index=False))


# Count observing epochs separated by at least a chosen number of days
def count_epochs(phases, gap):
    phases = np.sort(phases)
    count = 1
    last = phases[0]

    for phase in phases[1:]:
        if phase - last >= gap:
            count += 1
            last = phase

    return count


# Measure the spectral time coverage of each SN
rows = []

for name, group in selected.groupby("sn_name"):
    phases = np.sort(group["phase"].to_numpy())

    row = {
        "sn_name": name,
        "n_spectra": len(phases),
        "first_phase": phases[0],
        "last_phase": phases[-1],
        "phase_span_days": phases[-1] - phases[0],
        "median_sys_snr": group["sys_snr"].median()
    }

    for gap in epoch_gaps:
        row[f"epochs_{gap}d"] = count_epochs(phases, gap)

    rows.append(row)

epochs = pd.DataFrame(rows)

print("\nSpectral time coverage")
print(f"SNe with at least 2 spectra: {len(multi['sn_name'].unique()):,}")

for gap in epoch_gaps:
    column = f"epochs_{gap}d"
    print(f"{gap}-day separation: "
          f"{(epochs[column] >= 2).sum():,} SNe with >=2 epochs; "
          f"{(epochs[column] >= 3).sum():,} with >=3 epochs")


# Compare the official systematic SNR between instruments
instrument_tables = []

for label, sample in [("Full DR3", spec), ("Selected", selected)]:
    sample = sample.copy()
    sample["valid_snr"] = sample["sys_snr"].where(sample["sys_snr"] > 0)

    table = (
        sample.groupby("instrument")
        .agg(
            n_spectra=("spec_name", "size"),
            n_sne=("sn_name", "nunique"),
            n_valid_snr=("valid_snr", "count"),
            mean_snr=("valid_snr", "mean"),
            median_snr=("valid_snr", "median")
        )
        .reset_index()
    )

    table.insert(0, "sample", label)
    instrument_tables.append(table)

instruments = pd.concat(instrument_tables, ignore_index=True)

print("\nInstrument SNR (full DR3)")
print(
    instruments[instruments["sample"] == "Full DR3"]
    .sort_values("n_spectra", ascending=False)
    .head(12)
    .round(2)
    .to_string(index=False)
)


# One row per SN in the wider discovery sample
discovery_sne = (
    discovery.groupby("sn_name")
    .agg(
        n_spectra=("spec_name", "size"),
        z=("z", "first"),
        median_sys_snr=("sys_snr", "median")
    )
    .reset_index()
    .sort_values("n_spectra", ascending=False)
)

# Save the tables used for further analysis
cutflow.to_csv(output / "cutflow.csv", index=False)
selected.to_csv(output / "spectra_snr.csv", index=False)
discovery.to_csv(output / "spectra_discovery.csv", index=False)
discovery_sne.to_csv(output / "sne_discovery.csv", index=False)
epochs.to_csv(output / "sne_epoch_spacing.csv", index=False)
instruments.to_csv(output / "instrument_snr.csv", index=False)


# Broader sample for photometric calibration
# I keep the original SNR >= 10 selection for comparison with the earlier work.
# The minimum sample includes individual spectra with SNR >= 8, so that the
# temporal cuts can be applied after mangling rather than before it.

minimum = spec.copy()

for column in ["z", "phase", "sys_snr", "spec_mjd", "t0"]:
    minimum[column] = pd.to_numeric(minimum[column], errors="coerce")

for column in ["sn_name", "spec_name", "instrument"]:
    minimum[column] = minimum[column].astype("string").str.strip()

nearby_minimum = minimum[
    minimum["z"].gt(0) & minimum["z"].le(max_z)
]

phased_minimum = nearby_minimum[
    nearby_minimum["phase"].between(phase_min, phase_max)
]

snr_minimum = phased_minimum[
    np.isfinite(phased_minimum["sys_snr"])
    & (phased_minimum["sys_snr"] >= min_snr_extended)
]


# SEDM is excluded as a provisional safeguard against low spectral resolution.
# This does not guarantee that every remaining spectrum has R >= 300.

is_sedm = snr_minimum["instrument"].str.contains(
    "SEDM", case=False, regex=False, na=False
)

non_sedm = snr_minimum.loc[~is_sedm]


# Check the metadata needed for GP interpolation and distance calculations
valid = (
    np.isfinite(non_sedm["spec_mjd"])
    & np.isfinite(non_sedm["t0"])
)

for column in ["sn_name", "spec_name", "instrument"]:
    valid &= (
        non_sedm[column].notna()
        & non_sedm[column].ne("").fillna(False)
    )

minimum = non_sedm.loc[valid].copy()

if minimum.duplicated(["sn_name", "spec_name"]).any():
    raise ValueError("Repeated SN and spectrum name pairs in minimum selection")

minimum = minimum.sort_values(
    ["sn_name", "spec_mjd"]
).reset_index(drop=True)


# Record the selection cuts for the broader sample
minimum_stages = [
    ("Full DR3", spec),
    (f"0 < z <= {max_z}", nearby_minimum),
    (f"Phase {phase_min} to +{phase_max} d", phased_minimum),
    (f"Systematic SNR >= {min_snr_extended}", snr_minimum),
    ("Exclude SEDM", non_sedm),
    ("Valid metadata", minimum)
]

minimum_cutflow = pd.DataFrame([
    {
        "selection": label,
        "n_sne": df["sn_name"].nunique(),
        "n_spectra": len(df)
    }
    for label, df in minimum_stages
])

print("\nMinimum spectroscopic selection for GP interpolation")
print(minimum_cutflow.to_string(index=False))


# Compare the two SNR limits without imposing any temporal requirement
standard_snr = minimum[minimum["sys_snr"] >= min_snr]
lower_snr = minimum[minimum["sys_snr"] < min_snr]

print(f"\nSNR >= {min_snr}: {len(standard_snr):,} spectra, "
      f"{standard_snr['sn_name'].nunique():,} SNe")

print(f"{min_snr_extended} <= SNR < {min_snr}: "
      f"{len(lower_snr):,} spectra, "
      f"{lower_snr['sn_name'].nunique():,} SNe")

print(f"Additional SNe at lower SNR limit: "
      f"{minimum['sn_name'].nunique() - standard_snr['sn_name'].nunique():,}")


# Save the minimum selection for the photometric calibration pipeline
minimum.to_csv(output / "spectra_minimum.csv", index=False)
minimum_cutflow.to_csv(output / "cutflow_minimum.csv", index=False)

print(f"\nSaved selection tables in {output}")