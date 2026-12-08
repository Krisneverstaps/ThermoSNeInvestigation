"""Calculate redshift-based luminosity distances for the GP sample.

Run: python current/distance_modulus.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results/riddler"
H0 = 70.0             # km/s/Mpc
OMEGA_M = 0.30


gp = pd.read_csv(RESULTS / "gp_photometry/gp_at_spectral_epochs_wide.csv")
gp["z"] = pd.to_numeric(gp["z"], errors="coerce")
if gp.groupby("sn_name")["z"].nunique(dropna=False).gt(1).any():
    raise ValueError("Different redshifts are listed for the same SN")

sne = gp[["sn_name", "z"]].drop_duplicates("sn_name").copy()
valid = np.isfinite(sne["z"]) & (sne["z"] > 0)
cosmology = FlatLambdaCDM(H0=H0, Om0=OMEGA_M)

z = sne.loc[valid, "z"].to_numpy()
distance = cosmology.luminosity_distance(z)
distance_cm = distance.to_value(u.cm)

sne["luminosity_distance_Mpc"] = np.nan
sne["luminosity_distance_cm"] = np.nan
sne["distance_modulus_mag"] = np.nan

sne.loc[valid, "luminosity_distance_Mpc"] = distance.to_value(u.Mpc)
sne.loc[valid, "luminosity_distance_cm"] = distance_cm
sne.loc[valid, "distance_modulus_mag"] = cosmology.distmod(z).value

out = RESULTS / "distances"
out.mkdir(parents=True, exist_ok=True)
sne.to_csv(out / "sn_distances.csv", index=False)

mangling_file = PROJECT / "results/riddler/spectral_mangling_explicit_padding/mangling_summary.csv"
if mangling_file.exists():
    mangled = pd.read_csv(mangling_file)
    mangled = mangled[mangled["status"] == "ok"]
    mangled = mangled.merge(sne, on="sn_name", how="left", validate="many_to_one")
    mangled.to_csv(out / "mangled_spectra_distances.csv", index=False)
    print(f"Mangled spectra with distances: {len(mangled)}")

print(f"Distances calculated for {valid.sum()}/{len(sne)} SNe")
print(f"Flat Lambda-CDM: H0={H0}, Om0={OMEGA_M}")
print(sne[["sn_name", "z", "distance_modulus_mag", "luminosity_distance_Mpc"]]
      .head(8).to_string(index=False))
print(f"Saved to {out}")
