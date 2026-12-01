"""Convert mangled observed-frame spectra to rest-frame spectral luminosity.

Run: python current/rest_frame_luminosity.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results/riddler"
OUTPUT = RESULTS / "rest_frame_luminosity"

mangled = pd.read_csv(RESULTS / "spectral_mangling/mangling_summary.csv")
mangled = mangled[mangled["status"] == "ok"].copy()
distances = pd.read_csv(RESULTS / "distances/sn_distances.csv")
if distances["sn_name"].duplicated().any():
    raise ValueError("More than one distance per SN")

rows = mangled.merge(
    distances[["sn_name", "z", "luminosity_distance_cm"]],
    on="sn_name", how="left", validate="many_to_one"
)
OUTPUT.mkdir(parents=True, exist_ok=True)
summary = []
example = None

for row in rows.itertuples(index=False):
    try:
        z = float(row.z)
        distance_cm = float(row.luminosity_distance_cm)
        if not (np.isfinite(z) and z > 0 and np.isfinite(distance_cm) and distance_cm > 0):
            raise ValueError("Invalid redshift or distance")

        data = np.loadtxt(row.output_file, comments="#", ndmin=2)
        wave, flux = data[:, 0], data[:, 1]
        if not (np.isfinite(wave).all() and np.isfinite(flux).all() and (wave > 0).all()):
            raise ValueError("Invalid wavelength or flux")

        rest_wave = wave / (1 + z)
        luminosity = 4 * np.pi * distance_cm**2 * (1 + z) * flux
        file = OUTPUT / "spectra" / row.sn_name / f"{Path(row.spec_name).stem}_luminosity.dat"
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(file, np.column_stack([rest_wave, luminosity]), fmt="%.10e",
                   header="wavelength_rest_A L_lambda_rest_erg_s^-1_A^-1")

        summary.append({"sn_name": row.sn_name, "spec_name": row.spec_name,
                        "z": z, "output_file": str(file), "status": "ok"})
        if example is None:
            example = (rest_wave, luminosity, row.sn_name)
    except (OSError, ValueError, TypeError) as exc:
        summary.append({"sn_name": row.sn_name, "spec_name": row.spec_name,
                        "status": f"failed: {exc}"})

pd.DataFrame(summary).to_csv(OUTPUT / "luminosity_summary.csv", index=False)
print(f"Converted {sum(r['status'] == 'ok' for r in summary)}/{len(rows)} spectra")

if example is not None:
    wave, luminosity, name = example
    plt.figure(figsize=(9, 4.5))
    plt.plot(wave, luminosity, lw=1)
    plt.xlabel("Rest-frame wavelength (Å)")
    plt.ylabel(r"Spectral luminosity $L_\lambda$ (erg s$^{-1}$ Å$^{-1}$)")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(OUTPUT / "example_rest_luminosity.png", dpi=300)
    plt.show()
