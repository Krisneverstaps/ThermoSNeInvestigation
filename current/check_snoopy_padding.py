"""Test how the SNooPy mangling changes with the assumed flux outside a spectrum.

Compare zero padding with constant-edge padding for spectra recovered by the
explicit-padding run. This is a numerical sensitivity check, not an independent
validation of the absolute flux scale.

Run from the project root:
    python current/check_snoopy_padding.py
"""
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import snoopy_mangle_dr3 as snoopy


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results" / "riddler"
OLD = RESULTS / "spectral_mangling" / "mangling_summary.csv"
NEW = RESULTS / "spectral_mangling_explicit_padding" / "mangling_summary.csv"
OUTPUT = RESULTS / "spectral_mangling_explicit_padding"
ORIGINAL_PAD = snoopy.pad_for_mangling


def constant_edge_padding(wave, flux, bands):
    """Extend using the nearest measured flux, instead of zero flux."""
    padded_wave, padded_flux, original = ORIGINAL_PAD(wave, flux, bands)
    padded_flux[:original.start] = flux[0]
    padded_flux[original.stop:] = flux[-1]
    return padded_wave, padded_flux, original


def plot_largest_difference(example):
    """Save a comparison of the two calibrations for the most sensitive spectrum."""
    wave = example["wave"]
    zero = example["zero"]
    edge = example["edge"]
    good = example["good"]
    scale = np.percentile(np.abs(zero), 90)

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}, layout="constrained"
    )
    ax.plot(wave, zero / scale, lw=1, label="Zero padding")
    ax.plot(wave, edge / scale, lw=1, label="Constant-edge padding")
    ax.set(ylabel="Flux / reference flux", title=example["spec_name"])
    ax.legend(frameon=False)

    fractional_difference = np.full(len(wave), np.nan)
    fractional_difference[good] = 100 * (edge[good] / zero[good] - 1)
    ax2.plot(wave, fractional_difference, lw=1)
    ax2.axhline(0, color="0.5", lw=1, ls="--")
    ax2.set(xlabel="Observed wavelength (Å)",
            ylabel="Flux difference (%)")

    filename = OUTPUT / "figures" / "padding_largest_difference.png"
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=300)
    plt.close(fig)
    return filename


def main():
    old = pd.read_csv(OLD)
    new = pd.read_csv(NEW)
    keys = ["sn_name", "spec_name"]

    combined = old[keys + ["status"]].merge(
        new, on=keys, suffixes=("_old", "_new"), validate="one_to_one"
    )
    recovered = combined[
        (combined["status_old"] != "ok") &
        (combined["status_new"] == "ok")
    ]
    print(f"Recovered spectra to test: {len(recovered)}")

    sample = snoopy.load_sample().set_index(keys)
    offsets = snoopy.check_filters()
    rows = []
    largest = None
    largest_p95 = -1.0

    for number, (_, item) in enumerate(recovered.iterrows(), 1):
        name, spec = item["sn_name"], item["spec_name"]
        result = {
            "sn_name": name,
            "spec_name": spec,
            "padded_bands": item["padded_bands"],
            "median_difference_pct": np.nan,
            "p95_difference_pct": np.nan,
            "max_mag_difference": np.nan,
            "status": "ok",
        }
        try:
            row = sample.loc[(name, spec)]
            wave, flux, _, _ = snoopy.load_spectrum(row)
            bands, mags, _ = snoopy.usable_bands(row, wave)
            before = np.array([snoopy.ab_mag(wave, flux, b) for b in bands])
            valid = np.isfinite(before)
            bands = [b for b, keep in zip(bands, valid) if keep]
            mags = mags[valid]
            if len(bands) < 2:
                raise ValueError("Fewer than two valid filters")

            with redirect_stdout(io.StringIO()):
                zero, zero_mags, _, _ = snoopy.calibrate(
                    wave, flux, bands, mags, offsets
                )
                with patch.object(snoopy, "pad_for_mangling", constant_edge_padding):
                    edge, edge_mags, _, _ = snoopy.calibrate(
                        wave, flux, bands, mags, offsets
                    )

            # Avoid dividing by nearly zero flux in deep absorption regions.
            scale = np.percentile(np.abs(zero), 90)
            good = (np.isfinite(zero) & np.isfinite(edge) &
                    (np.abs(zero) > 0.1 * scale))
            if not good.any():
                raise ValueError("No suitable flux points for comparison")

            difference = 100 * np.abs(edge[good] / zero[good] - 1)
            p95 = float(np.percentile(difference, 95))
            result["median_difference_pct"] = float(np.median(difference))
            result["p95_difference_pct"] = p95
            result["max_mag_difference"] = float(
                np.max(np.abs(edge_mags - zero_mags))
            )

            if p95 > largest_p95:
                largest_p95 = p95
                largest = {"wave": wave, "zero": zero, "edge": edge,
                           "good": good, "spec_name": spec}

        except Exception as exc:
            result["status"] = f"{type(exc).__name__}: {exc}"

        rows.append(result)
        if number % 10 == 0 or number == len(recovered):
            print(f"Tested {number}/{len(recovered)} spectra")

    df = pd.DataFrame(rows).sort_values(
        "p95_difference_pct", ascending=False, na_position="last"
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_file = OUTPUT / "padding_sensitivity.csv"
    df.to_csv(csv_file, index=False)

    passed = df[df["status"] == "ok"]
    failed = df[df["status"] != "ok"]
    lines = [
        f"Recovered spectra tested: {len(df)}",
        f"Both padding methods successful: {len(passed)}",
        f"Alternative calibration failures: {len(failed)}",
    ]
    if not passed.empty:
        p95 = passed["p95_difference_pct"]
        lines.extend([
            f"Median 95th-percentile flux difference: {p95.median():.4f}%",
            f"Maximum 95th-percentile flux difference: {p95.max():.4f}%",
            f"Spectra above 1%: {(p95 > 1).sum()}",
            f"Spectra above 5%: {(p95 > 5).sum()}",
        ])
    summary_file = OUTPUT / "padding_sensitivity_summary.txt"
    summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print("\nTen largest differences:")
    print(df[["sn_name", "spec_name", "padded_bands",
              "p95_difference_pct", "status"]].head(10).to_string(index=False))
    print(f"\nSaved: {csv_file}")
    print(f"Saved: {summary_file}")
    if largest is not None:
        print(f"Saved: {plot_largest_difference(largest)}")


if __name__ == "__main__":
    main()
