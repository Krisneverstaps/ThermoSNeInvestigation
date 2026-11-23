from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings and data locations
# --------------------------------------------------
project = Path(__file__).resolve().parents[1]
results = project / "results"
output = results / "resolution_audit" / "sedm_exclusion"
figures = project / "figures"
output.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

max_z = 0.06
phase_min, phase_max = -11, 5
min_snr = 10
min_spectra = 2
epoch_gaps = [1, 2, 3, 4, 5]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white"
})

# --------------------------------------------------
# Read DR3 catalogue and identify SEDM spectra
# --------------------------------------------------
file = results / "spectrum_catalogue.csv"
if not file.exists():
    raise FileNotFoundError(f"Missing {file}. Run dfcatalogues.py first.")

spec = pd.read_csv(file)
required = ["sn_name", "instrument", "z", "phase", "sys_snr"]
missing = set(required) - set(spec.columns)
if missing:
    raise ValueError(f"Missing catalogue columns: {sorted(missing)}")

for column in ("z", "phase", "sys_snr"):
    spec[column] = pd.to_numeric(spec[column], errors="coerce")
for column in ("sn_name", "instrument"):
    spec[column] = spec[column].astype("string").str.strip()

# Match labels such as SEDM or SEDM-P60.
is_sedm = spec["instrument"].str.contains("SEDM", case=False, regex=False, na=False)

print("=" * 65)
print("ZTF DR3: EXCLUDING SEDM FROM THE RIDDLER SELECTION")
print("=" * 65)
print(f"\nFull catalogue: {len(spec):,} spectra")
print(f"Unique SNe: {spec['sn_name'].nunique():,}")
print("\nInstrument counts before selection:")
print(spec["instrument"].value_counts(dropna=False).head(20).to_string())
print(f"\nSEDM spectra in full catalogue: {is_sedm.sum():,}")
if spec["instrument"].isna().any():
    print(f"WARNING: {spec['instrument'].isna().sum():,} missing instrument labels")

# --------------------------------------------------
# Apply the same cuts to both samples
# --------------------------------------------------
def apply_selection(data):
    nearby = data.loc[data["z"].between(0, max_z)]
    phased = nearby.loc[nearby["phase"].between(phase_min, phase_max)]
    selected = phased.loc[phased["sys_snr"] >= min_snr]
    counts = selected["sn_name"].value_counts()
    multi = selected.loc[selected["sn_name"].isin(counts[counts >= min_spectra].index)]
    return {
        "Full sample": data,
        "Redshift": nearby,
        "Phase": phased,
        "Systematic SNR": selected,
        "At least 2 spectra": multi
    }


datasets = {
    "Original selection": spec,
    "Excluding SEDM": spec.loc[~is_sedm].copy()
}

selected_samples = {}
rows = []
for label, data in datasets.items():
    stages = apply_selection(data)
    selected_samples[label] = stages["At least 2 spectra"]
    for stage, part in stages.items():
        rows.append({
            "sample": label, "stage": stage,
            "n_sne": part["sn_name"].nunique(), "n_spectra": len(part)
        })

cutflow = pd.DataFrame(rows)
cutflow.to_csv(output / "sedm_selection_cutflow.csv", index=False)
print("\nSELECTION CUTFLOW\n" + "-" * 65)
print(cutflow.to_string(index=False))

original = selected_samples["Original selection"]
non_sedm = selected_samples["Excluding SEDM"]
n_original_sne, n_original_spec = original["sn_name"].nunique(), len(original)
n_non_sedm_sne, n_non_sedm_spec = non_sedm["sn_name"].nunique(), len(non_sedm)

print("\nFINAL SELECTION\n" + "-" * 65)
print(f"Original:       {n_original_sne:,} SNe, {n_original_spec:,} spectra")
print(f"Without SEDM:   {n_non_sedm_sne:,} SNe, {n_non_sedm_spec:,} spectra")
if n_original_sne and n_original_spec:
    print(f"\nSNe retained:     {100 * n_non_sedm_sne / n_original_sne:.1f}%")
    print(f"Spectra retained: {100 * n_non_sedm_spec / n_original_spec:.1f}%")

if (n_original_sne, n_original_spec) == (1051, 2706):
    print("\nBaseline matches the previous RIDDLER selection.")
else:
    print("\nWARNING: Baseline differs from 1,051 SNe / 2,706 spectra.")
    print("Check dfcatalogues.py and the input catalogue.")

non_sedm.to_csv(output / "selected_non_sedm_spectra.csv", index=False)

# --------------------------------------------------
# Count distinct rest-frame observing epochs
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


rows = []
for label, selected in selected_samples.items():
    for gap in epoch_gaps:
        counts = selected.groupby("sn_name")["phase"].apply(
            lambda phases: count_epochs(phases, gap)
        )
        rows.append({
            "sample": label, "gap_days": gap,
            "sne_2_epochs": int((counts >= 2).sum()),
            "sne_3_epochs": int((counts >= 3).sum())
        })

epochs = pd.DataFrame(rows)
epochs.to_csv(output / "sedm_temporal_coverage.csv", index=False)
print("\nTEMPORAL COVERAGE\n" + "-" * 65)
print(epochs.to_string(index=False))

# --------------------------------------------------
# Figure: Original sample versus excluding SEDM
# --------------------------------------------------
colours = {"Original selection": "#555555", "Excluding SEDM": "#0072B2"}
fig, axes = plt.subplots(2, 1, figsize=(8.2, 9.5), sharex=True)

panels = [
    ("sne_2_epochs", "At least 2 distinct spectral epochs"),
    ("sne_3_epochs", "At least 3 distinct spectral epochs")
]

for ax, (column, title) in zip(axes, panels):
    all_values = []
    for label in datasets:
        part = epochs.loc[epochs["sample"] == label].sort_values("gap_days")
        x, y = part["gap_days"].to_numpy(), part[column].to_numpy()
        all_values.extend(y)
        ax.plot(x, y, "o-", markersize=7, linewidth=2,
                color=colours[label], label=label)

        offset = (0, 10) if label == "Original selection" else (0, -17)
        for xx, yy in zip(x, y):
            ax.annotate(f"{yy:,}", (xx, yy), xytext=offset,
                        textcoords="offset points", ha="center", fontsize=10,
                        fontweight="bold", color=colours[label])

    ax.set_title(title, fontsize=12, pad=13)
    ax.set_ylabel("Number of supernovae")
    ax.set_xticks(epoch_gaps)
    ax.set_xlim(0.75, 5.25)
    ax.set_ylim(bottom=0, top=max(all_values) * 1.16 if max(all_values) > 0 else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.25)

axes[0].legend(frameon=False, loc="upper right", fontsize=10)
axes[0].tick_params(axis="x", labelbottom=True)
for ax in axes:
    ax.set_xlabel("Minimum rest-frame epoch separation (days)")

fig.suptitle("Effect of excluding SEDM on spectral temporal coverage", fontsize=13, y=0.98)
fig.text(0.5, 0.055,
         f"Original: {n_original_sne:,} SNe / {n_original_spec:,} spectra     |     "
         f"Without SEDM: {n_non_sedm_sne:,} SNe / {n_non_sedm_spec:,} spectra",
         ha="center", fontsize=10)
fig.text(0.5, 0.032,
         "z <= 0.06  |  Phase -11 to +5 d  |  Systematic SNR >= 10"
         "  |  Minimum 2 spectra per SN",
         ha="center", fontsize=9, color="0.4")
fig.tight_layout(rect=(0, 0.09, 1, 0.95), h_pad=2.5)

fig.savefig(figures / "SEDM_exclusion_temporal_coverage.png", dpi=300, bbox_inches="tight")
fig.savefig(figures / "SEDM_exclusion_temporal_coverage.pdf", bbox_inches="tight")

print("\nSAVED OUTPUTS\n" + "-" * 65)
print(figures / "SEDM_exclusion_temporal_coverage.png")
print(figures / "SEDM_exclusion_temporal_coverage.pdf")
for name in ("sedm_selection_cutflow.csv", "sedm_temporal_coverage.csv", "selected_non_sedm_spectra.csv"):
    print(output / name)

plt.show()
