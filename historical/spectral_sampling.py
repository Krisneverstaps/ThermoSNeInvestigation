from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings and files
# --------------------------------------------------
project = Path(__file__).resolve().parents[1]
results = project / "results"
output = results / "resolution_audit"
output.mkdir(parents=True, exist_ok=True)

max_z, phase_min, phase_max, min_snr = 0.06, -11, 5, 10
epoch_gap = 3
fine_step, medium_step = 3, 10  # Wavelength spacing as a preliminary resolution proxy (Å)

# False = reuse earlier measurements; True = read all spectra again.
# Set True if the source spectra or catalogue have changed.
rescan_spectra = False
cache = output / "spectra_with_sampling.csv"

# --------------------------------------------------
# Measure the wavelength spacing
# --------------------------------------------------
if cache.is_file() and not rescan_spectra:
    print(f"Reusing saved wavelength measurements from {cache}")
    spec = pd.read_csv(cache)
else:
    spec = pd.read_csv(results / "spectrum_catalogue.csv")
    rows = []
    print(f"Reading {len(spec):,} DR3 spectra...")

    for i, row in enumerate(spec.itertuples(index=False), 1):
        file = Path(row.spec_file)
        measured = dict.fromkeys([
            "wavelength_points", "wave_min_A", "wave_max_A",
            "median_step_A", "step_near_6000_A", "grid_R_6000"
        ], np.nan)

        if file.is_file():
            try:
                wave = np.loadtxt(file, usecols=0, comments="#", ndmin=1)
                wave = np.sort(np.unique(wave[np.isfinite(wave)]))

                if len(wave) >= 3:
                    steps = np.diff(wave)
                    measured["wavelength_points"] = len(wave)
                    measured["wave_min_A"] = wave.min()
                    measured["wave_max_A"] = wave.max()
                    measured["median_step_A"] = np.median(steps)

                    near = (wave[:-1] >= 5900) & (wave[1:] <= 6100)
                    if near.any():
                        step = np.median(steps[near])
                        measured["step_near_6000_A"] = step
                        measured["grid_R_6000"] = 6000 / step
            except (OSError, ValueError):
                pass

        rows.append(measured)
        if i % 2000 == 0:
            print(f"Checked {i:,}/{len(spec):,} spectra")

    spec = pd.concat([spec.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

for col in ["z", "phase", "sys_snr", "median_step_A"]:
    spec[col] = pd.to_numeric(spec[col], errors="coerce")

# The spacing cut is a proxy, not an independently measured instrumental resolution.
spec["sampling_group"] = "Missing"
spec.loc[spec["median_step_A"] <= fine_step, "sampling_group"] = "Fine"
spec.loc[
    spec["median_step_A"].between(fine_step, medium_step, inclusive="right"),
    "sampling_group"
] = "Medium"
spec.loc[spec["median_step_A"] > medium_step, "sampling_group"] = "Coarse"

if not cache.is_file() or rescan_spectra:
    spec.to_csv(cache, index=False)

# --------------------------------------------------
# Selection cutflow
# --------------------------------------------------
nearby = spec[spec["z"].between(0, max_z)]
phased = nearby[nearby["phase"].between(phase_min, phase_max)]
selected = phased[phased["sys_snr"] >= min_snr]

stages = [
    ("Full DR3", spec), ("Redshift", nearby),
    ("Phase", phased), ("Systematic SNR", selected)
]
groups = ["Fine", "Medium", "Coarse", "Missing"]
cutflow_rows = []

for group in groups:
    for stage, sample in stages:
        part = sample[sample["sampling_group"] == group]
        cutflow_rows.append({
            "sampling_group": group, "selection": stage,
            "n_sne": part["sn_name"].nunique(), "n_spectra": len(part)
        })

    part = selected[selected["sampling_group"] == group]
    counts = part["sn_name"].value_counts()
    multi = part[part["sn_name"].isin(counts[counts >= 2].index)]
    cutflow_rows.append({
        "sampling_group": group, "selection": "At least 2 spectra",
        "n_sne": multi["sn_name"].nunique(), "n_spectra": len(multi)
    })

cutflow = pd.DataFrame(cutflow_rows)

# --------------------------------------------------
# Independent observing epochs
# --------------------------------------------------
def count_epochs(phases, gap):
    phases = np.sort(np.asarray(phases, dtype=float))
    phases = phases[np.isfinite(phases)]
    if len(phases) == 0:
        return 0

    count, last = 1, phases[0]
    for phase in phases[1:]:
        if phase - last >= gap:
            count += 1
            last = phase
    return count

coverage_rows = []
for group in groups:
    part = selected[selected["sampling_group"] == group]
    counts = part.groupby("sn_name").size()
    epochs = part.groupby("sn_name")["phase"].apply(
        lambda phases: count_epochs(phases, epoch_gap)
    )
    coverage_rows.append({
        "sampling_group": group,
        "n_sne": part["sn_name"].nunique(),
        "n_spectra": len(part),
        "sne_2_spectra": int((counts >= 2).sum()),
        "sne_2_epochs_3d": int((epochs >= 2).sum()),
        "sne_3_epochs_3d": int((epochs >= 3).sum())
    })

coverage = pd.DataFrame(coverage_rows)

# --------------------------------------------------
# Instrument comparison and output tables
# --------------------------------------------------
instruments = (
    selected.groupby("instrument", dropna=False)
    .agg(n_spectra=("spec_name", "size"),
         n_scored=("median_step_A", "count"),
         median_step_A=("median_step_A", "median"),
         median_grid_R_6000=("grid_R_6000", "median"),
         wave_min_A=("wave_min_A", "median"),
         wave_max_A=("wave_max_A", "median"))
    .reset_index()
    .sort_values("n_spectra", ascending=False)
)

instruments.to_csv(output / "instrument_sampling.csv", index=False)
cutflow.to_csv(output / "sampling_cutflow.csv", index=False)
coverage.to_csv(output / "sampling_epochs.csv", index=False)

print("\nWavelength spacing by instrument:")
print(instruments.head(15).round(2).to_string(index=False))
print("\nSelection for each sampling group:")
print(coverage.to_string(index=False))
print("\nSpectra without readable wavelength data:", spec["median_step_A"].isna().sum())

# --------------------------------------------------
# Figures
# --------------------------------------------------
plot = instruments.head(12).dropna(subset=["median_step_A"])
fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
ax.barh(plot["instrument"], plot["median_step_A"])
ax.invert_yaxis()
ax.set_xlabel("Median wavelength spacing (Å per point)")
ax.set_title("Wavelength sampling in ZTF DR3 spectra")
fig.savefig(output / "instrument_sampling.png", dpi=300)
fig.savefig(output / "instrument_sampling.pdf")

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.bar(coverage["sampling_group"], coverage["sne_2_spectra"])
ax.set_ylabel("SNe with at least 2 qualifying spectra")
ax.set_xlabel("Wavelength sampling group")
fig.savefig(output / "sampling_groups.png", dpi=300)
fig.savefig(output / "sampling_groups.pdf")

print(f"\nSaved results to {output}")
plt.show()
