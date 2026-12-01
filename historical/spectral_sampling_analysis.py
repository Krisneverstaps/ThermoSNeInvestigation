from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings and data
# --------------------------------------------------

project = Path(__file__).resolve().parents[1]
results = project / "results"
output = results / "resolution_audit" / "selection_analysis"
output.mkdir(parents=True, exist_ok=True)

max_z = 0.06
phase_min, phase_max = -11, 5
min_snr = 10
epoch_gaps = [1, 2, 3, 4, 5]
fine_limit, medium_limit = 3, 10  # Wavelength spacing in Å (resolution proxy)

colours = {
    "All spectra": "#555555", "Spacing ≤10 Å": "#0072B2",
    "Spacing ≤3 Å": "#009E73", "Fine": "#009E73",
    "Medium": "#E69F00", "Coarse": "#D55E00", "Missing": "#999999"
}
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
    "savefig.facecolor": "white"
})

spec = pd.read_csv(results / "resolution_audit" / "spectra_with_sampling.csv")
for col in ["z", "phase", "sys_snr", "median_step_A", "wave_min_A", "wave_max_A"]:
    spec[col] = pd.to_numeric(spec[col], errors="coerce")

print(f"Spectral records: {len(spec):,}")
print(f"Unique SNe: {spec['sn_name'].nunique():,}")
if spec["median_step_A"].isna().any():
    print("Missing sampling measurements:", spec["median_step_A"].isna().sum())

# Sampling group is based on grid spacing, not measured instrumental resolution.
spec["sampling_group"] = "Missing"
spec.loc[spec["median_step_A"] <= fine_limit, "sampling_group"] = "Fine"
spec.loc[spec["median_step_A"].between(fine_limit, medium_limit, inclusive="right"),
         "sampling_group"] = "Medium"
spec.loc[spec["median_step_A"] > medium_limit, "sampling_group"] = "Coarse"
spec["wavelength_span_A"] = spec["wave_max_A"] - spec["wave_min_A"]


# --------------------------------------------------
# Apply the established DR3 selection
# --------------------------------------------------

def apply_selection(data):
    nearby = data[data["z"].between(0, max_z)]
    phased = nearby[nearby["phase"].between(phase_min, phase_max)]
    selected = phased[phased["sys_snr"] >= min_snr]
    counts = selected["sn_name"].value_counts()
    multi = selected[selected["sn_name"].isin(counts[counts >= 2].index)]
    return [
        ("Full sample", data), ("Redshift", nearby),
        ("Phase", phased), ("Systematic SNR", selected),
        ("At least 2 spectra", multi)
    ]


# Cumulative spacing restrictions, plus disjoint sampling groups.
samples = {
    "All spectra": spec,
    "Spacing ≤10 Å": spec[spec["median_step_A"] <= medium_limit],
    "Spacing ≤3 Å": spec[spec["median_step_A"] <= fine_limit]
}
groups = {
    name: spec[spec["sampling_group"] == name]
    for name in ["Fine", "Medium", "Coarse", "Missing"]
}

cutflow = pd.DataFrame([
    {"sample": name, "selection": stage,
     "n_sne": part["sn_name"].nunique(), "n_spectra": len(part)}
    for name, data in {**samples, **groups}.items()
    for stage, part in apply_selection(data)
])
cutflow.to_csv(output / "sampling_selection_cutflow.csv", index=False)

summary = cutflow[cutflow["selection"] == "At least 2 spectra"].copy()
baseline = summary[summary["sample"] == "All spectra"].iloc[0]
summary["sne_retained_pct"] = 100 * summary["n_sne"] / baseline["n_sne"]
summary["spectra_retained_pct"] = 100 * summary["n_spectra"] / baseline["n_spectra"]
summary.to_csv(output / "sampling_selection_summary.csv", index=False)
print("\nSelection results:")
print(summary[["sample", "n_sne", "n_spectra", "sne_retained_pct",
               "spectra_retained_pct"]].round(1).to_string(index=False))


# --------------------------------------------------
# Count independent observing epochs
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


epoch_rows = []
for name, data in samples.items():
    selected = apply_selection(data)[3][1]  # After z, phase and SNR cuts
    for gap in epoch_gaps:
        counts = selected.groupby("sn_name")["phase"].apply(
            lambda phases: count_epochs(phases, gap)
        )
        epoch_rows.append({
            "sample": name, "gap_days": gap,
            "sne_2_epochs": int((counts >= 2).sum()),
            "sne_3_epochs": int((counts >= 3).sum())
        })

epochs = pd.DataFrame(epoch_rows)
epochs.to_csv(output / "sampling_epoch_comparison.csv", index=False)
print("\nTemporal coverage:")
print(epochs.to_string(index=False))


# --------------------------------------------------
# Instrument composition and wavelength coverage
# --------------------------------------------------

selected_all = apply_selection(spec)[3][1].copy()
instrument_stats = (
    selected_all.groupby(["sampling_group", "instrument"])
    .agg(n_spectra=("spec_name", "size"), n_sne=("sn_name", "nunique"),
         median_step_A=("median_step_A", "median"),
         median_span_A=("wavelength_span_A", "median"))
    .reset_index()
)
instrument_stats.to_csv(output / "sampling_instruments.csv", index=False)

coverage = (
    selected_all.groupby("sampling_group")
    .agg(n_spectra=("spec_name", "size"), n_sne=("sn_name", "nunique"),
         median_spacing_A=("median_step_A", "median"),
         median_wave_min_A=("wave_min_A", "median"),
         median_wave_max_A=("wave_max_A", "median"),
         median_span_A=("wavelength_span_A", "median"))
    .reset_index()
)
coverage.to_csv(output / "sampling_wavelength_coverage.csv", index=False)
print("\nWavelength coverage:")
print(coverage.round(1).to_string(index=False))

mixed = (
    selected_all.groupby("sn_name")
    .agg(n_spectra=("spec_name", "size"),
         n_sampling_groups=("sampling_group", "nunique"),
         groups=("sampling_group", lambda x: ", ".join(sorted(x.unique()))))
    .reset_index()
)
mixed = mixed[mixed["n_sampling_groups"] > 1]
mixed.to_csv(output / "mixed_sampling_sne.csv", index=False)
print(f"\nSNe with spectra from multiple sampling groups: {len(mixed):,}")


# --------------------------------------------------
# Figure 1: Sample remaining after the spacing cuts
# --------------------------------------------------

stage_names = ["Full sample", "Redshift", "Phase", "Systematic SNR", "At least 2 spectra"]
stage_labels = ["Starting sample", "z ≤ 0.06", "−11 ≤ phase ≤ +5 d",
                "Systematic SNR ≥ 10", "At least 2 spectra"]
y = np.arange(len(stage_names))
bar_height = 0.23
fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

for ax, quantity, title in zip(axes, ["n_sne", "n_spectra"], ["Supernovae", "Spectra"]):
    for j, name in enumerate(samples):
        values = (cutflow[cutflow["sample"] == name]
                  .set_index("selection").loc[stage_names, quantity].to_numpy())
        positions = y + (j - 1) * bar_height
        ax.barh(positions, values, height=bar_height, color=colours[name], label=name)
        ax.text(values[-1] + max(values) * 0.012, positions[-1],
                f"{values[-1]:,}", va="center", fontsize=9)

    ax.set_yticks(y, stage_labels)
    ax.invert_yaxis()
    ax.set_title(title, weight="bold")
    ax.set_xlabel("Number remaining")
    ax.set_xlim(0, cutflow[quantity].max() * 1.15)
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)

axes[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("Effect of wavelength sampling on the DR3 selection", fontsize=14, weight="bold")
fig.savefig(output / "sampling_selection_cutflow.png", dpi=300)
fig.savefig(output / "sampling_selection_cutflow.pdf")


# --------------------------------------------------
# Figure 2: Number of distinct observing epochs
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for ax, column, title in zip(axes, ["sne_2_epochs", "sne_3_epochs"],
                             ["At least 2 distinct epochs", "At least 3 distinct epochs"]):
    for name in samples:
        data = epochs[epochs["sample"] == name]
        ax.plot(data["gap_days"], data[column], marker="o", markersize=6,
                linewidth=2, color=colours[name], label=name)
    ax.set_title(title)
    ax.set_xlabel("Minimum epoch separation (rest-frame days)")
    ax.set_ylabel("Number of SNe")
    ax.set_xticks(epoch_gaps)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)

axes[0].legend(frameon=False, fontsize=9)
fig.suptitle("Temporal coverage after the wavelength sampling requirements",
             fontsize=14, weight="bold")
fig.savefig(output / "sampling_epoch_comparison.png", dpi=300)
fig.savefig(output / "sampling_epoch_comparison.pdf")


# --------------------------------------------------
# Figure 3: Instrument contributions to each group
# --------------------------------------------------

composition = selected_all.groupby(["sampling_group", "instrument"]).size().unstack(fill_value=0)
composition = composition.reindex(["Fine", "Medium", "Coarse"], fill_value=0)
top_instruments = composition.sum().sort_values(ascending=False).head(8).index.tolist()
plot_data = composition[top_instruments].copy()
plot_data["Other"] = composition.sum(axis=1) - plot_data.sum(axis=1)

palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
           "#D55E00", "#8C78A8", "#7A9E9F", "#BBBBBB"]
fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
left = np.zeros(len(plot_data))

for instrument, colour in zip(plot_data.columns, palette):
    values = plot_data[instrument].to_numpy()
    ax.barh(plot_data.index, values, left=left, color=colour,
            label=instrument, height=0.55)
    left += values

for i, total in enumerate(left):
    ax.text(total + max(left) * 0.012, i, f"{int(total):,}", va="center", fontsize=10)

ax.invert_yaxis()
ax.set_xlim(0, max(left) * 1.13)
ax.set_xlabel("Number of spectra")
ax.set_ylabel("Wavelength sampling group")
ax.set_title("Instrument contributions after redshift, phase and SNR cuts", weight="bold")
ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center",
          bbox_to_anchor=(0.5, -0.17))
fig.savefig(output / "sampling_instrument_composition.png", dpi=300, bbox_inches="tight")
fig.savefig(output / "sampling_instrument_composition.pdf", bbox_inches="tight")

print(f"\nSaved all results to {output}")
plt.show()
