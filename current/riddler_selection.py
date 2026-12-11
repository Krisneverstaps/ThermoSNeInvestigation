from pathlib import Path
import numpy as np
import pandas as pd

# Spectroscopic selection settings
max_z = 0.06
phase_min, phase_max = -11, 5
min_snr = 10
min_snr_extended = 9
epoch_gaps = [1, 2, 3, 4, 5]

# Catalogue classifications included in the active research sample
population_classes = ["Ia", "SN Ia", "Ia-norm", "Ia;Ia-norm"]

project = Path(__file__).resolve().parents[1]
results = project / "results"
output = results / "selections"
output.mkdir(exist_ok=True)

spec = pd.read_csv(results / "spectrum_catalogue.csv")
sn = pd.read_csv(results / "sn_catalogue.csv")

for column in ["z", "phase", "sys_snr", "spec_mjd", "t0"]:
    spec[column] = pd.to_numeric(spec[column], errors="coerce")

for column in ["sn_name", "spec_name", "instrument"]:
    spec[column] = spec[column].astype("string").str.strip()

sn["sn_name"] = sn["sn_name"].astype("string").str.strip()
sn["classification"] = sn["classification"].astype("string").str.strip()
sn["classification"] = sn["classification"].replace("", pd.NA)


def save_cutflow(stages, filename):
    table = pd.DataFrame([
        {"selection": label, "n_sne": sample["sn_name"].nunique(),
         "n_spectra": len(sample)}
        for label, sample in stages
    ])
    table.to_csv(output / filename, index=False)
    print(table.to_string(index=False))


def count_epochs(phases, gap):
    count = 0
    last = -np.inf

    for phase in phases:
        if phase - last >= gap:
            count += 1
            last = phase

    return count


# Original spectroscopic selection for comparison with earlier results
phase_ok = spec["phase"].between(phase_min, phase_max)
snr_ok = np.isfinite(spec["sys_snr"]) & spec["sys_snr"].ge(min_snr)

nearby = spec[spec["z"].between(0, max_z)]
phased = nearby.loc[phase_ok]
selected = phased.loc[snr_ok]

counts = selected["sn_name"].value_counts()
multi = selected[selected["sn_name"].isin(counts[counts >= 2].index)]
discovery = spec[phase_ok & snr_ok]

print("\nSpectral selection: all classifications")

save_cutflow([
    ("Full DR3", spec),
    (f"0 <= z <= {max_z}", nearby),
    (f"Phase {phase_min} to +{phase_max} d", phased),
    (f"Systematic SNR >= {min_snr}", selected),
    ("At least 2 spectra", multi)
], "cutflow.csv")

# Spectral time coverage before photometric calibration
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

epochs = pd.DataFrame(rows, columns=[
    "sn_name", "n_spectra", "first_phase", "last_phase",
    "phase_span_days", "median_sys_snr",
    *[f"epochs_{gap}d" for gap in epoch_gaps]
])

print("\nSpectral time coverage")
print(f"SNe with at least 2 spectra: {multi['sn_name'].nunique():,}")

for gap in epoch_gaps:
    column = f"epochs_{gap}d"
    print(f"{gap}-day separation: {(epochs[column] >= 2).sum():,} "
          f"SNe with >=2 epochs; {(epochs[column] >= 3).sum():,} with >=3 epochs")

# Compare systematic SNR between instruments
instrument_tables = []

for label, sample in [("Full DR3", spec), ("Selected", selected)]:
    valid_snr = sample["sys_snr"].where(
        np.isfinite(sample["sys_snr"]) & sample["sys_snr"].gt(0)
    )

    table = sample.assign(valid_snr=valid_snr).groupby("instrument").agg(
        n_spectra=("spec_name", "size"),
        n_sne=("sn_name", "nunique"),
        n_valid_snr=("valid_snr", "count"),
        mean_snr=("valid_snr", "mean"),
        median_snr=("valid_snr", "median")
    ).reset_index()

    table.insert(0, "sample", label)
    instrument_tables.append(table)

instruments = pd.concat(instrument_tables, ignore_index=True)

print("\nInstrument SNR (full DR3)")
print(instruments[instruments["sample"] == "Full DR3"]
      .sort_values("n_spectra", ascending=False)
      .head(12).round(2).to_string(index=False))

discovery_sne = discovery.groupby("sn_name").agg(
    n_spectra=("spec_name", "size"),
    z=("z", "first"),
    median_sys_snr=("sys_snr", "median")
).reset_index().sort_values("n_spectra", ascending=False)

# Minimum spectroscopic sample for GP interpolation.
# Single spectra and SNR >= 9 are retained before photometric calibration.
nearby_minimum = nearby[nearby["z"].gt(0)]
phased_minimum = nearby_minimum.loc[phase_ok]

snr_minimum = phased_minimum[
    np.isfinite(phased_minimum["sys_snr"])
    & phased_minimum["sys_snr"].ge(min_snr_extended)
]

# SEDM exclusion is a resolution proxy, not a guarantee of R >= 300.
non_sedm = snr_minimum[~snr_minimum["instrument"].str.contains(
    "SEDM", case=False, regex=False, na=False
)]

valid = np.isfinite(non_sedm[["spec_mjd", "t0"]]).all(axis=1)

for column in ["sn_name", "spec_name", "instrument"]:
    valid &= non_sedm[column].notna() & non_sedm[column].ne("").fillna(False)

minimum_all = non_sedm.loc[valid].copy()

if minimum_all.duplicated(["sn_name", "spec_name"]).any():
    raise ValueError("Repeated SN and spectrum name pairs in minimum selection")

# Adopt the classifications supplied by the DR3 masterlist.
minimum_all = minimum_all.merge(
    sn[["sn_name", "classification"]],
    on="sn_name", how="left", validate="many_to_one"
)

minimum_all["classification"] = minimum_all["classification"].fillna("Unknown")

minimum_all = minimum_all.sort_values(
    ["sn_name", "spec_mjd"]
).reset_index(drop=True)

# Establish a reference population before investigating peculiar SNe Ia.
# Adopt normal-compatible Ia classifications from the DR3 masterlist.
minimum = minimum_all[
    minimum_all["classification"].isin(population_classes)
].copy()

other = minimum_all[
    ~minimum_all["classification"].isin(population_classes)
].copy()

if minimum.empty:
    raise ValueError(f"No spectra found for classifications {population_classes}")

classification_counts = minimum_all.groupby("classification").agg(
    n_sne=("sn_name", "nunique"),
    n_spectra=("spec_name", "size")
).reset_index().sort_values("n_sne", ascending=False)

print("\nMinimum sample by classification")
print(classification_counts.to_string(index=False))

print("\nMinimum spectroscopic selection for GP interpolation")

save_cutflow([
    ("Full DR3", spec),
    (f"0 < z <= {max_z}", nearby_minimum),
    (f"Phase {phase_min} to +{phase_max} d", phased_minimum),
    (f"Systematic SNR >= {min_snr_extended}", snr_minimum),
    ("Exclude SEDM", non_sedm),
    ("Valid metadata", minimum_all),
    (f"Classification: {', '.join(population_classes)}", minimum)
], "cutflow_minimum.csv")

# Compare the SNR limits within the active population
standard_snr = minimum[minimum["sys_snr"].ge(min_snr)]
lower_snr = minimum[minimum["sys_snr"].lt(min_snr)]

print(f"\nActive classifications: {', '.join(population_classes)}")

print(f"SNR >= {min_snr}: {len(standard_snr):,} spectra, "
      f"{standard_snr['sn_name'].nunique():,} SNe")

print(f"{min_snr_extended} <= SNR < {min_snr}: "
      f"{len(lower_snr):,} spectra, "
      f"{lower_snr['sn_name'].nunique():,} SNe")

print(f"Additional SNe at lower SNR limit: "
      f"{minimum['sn_name'].nunique() - standard_snr['sn_name'].nunique():,}")

print(f"\nAll classifications: {len(minimum_all):,} spectra, "
      f"{minimum_all['sn_name'].nunique():,} SNe")

print(f"Active sample: {len(minimum):,} spectra, "
      f"{minimum['sn_name'].nunique():,} SNe")

print(f"Excluded classifications: {len(other):,} spectra, "
      f"{other['sn_name'].nunique():,} SNe")

# Save the selection and diagnostic tables
for name, table in {
    "spectra_snr": selected,
    "spectra_discovery": discovery,
    "sne_discovery": discovery_sne,
    "sne_epoch_spacing": epochs,
    "instrument_snr": instruments,
    "spectra_minimum_all": minimum_all,
    "spectra_minimum": minimum,
    "spectra_minimum_other": other,
    "classification_minimum": classification_counts
}.items():
    table.to_csv(output / f"{name}.csv", index=False)

print(f"\nSaved selection tables in {output}")
