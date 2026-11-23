from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Location of the ZTF DR2 light curves
project = Path(__file__).resolve().parents[2]
data_path = project / "data" / "ztfsniadr2_lite"
lc_path = data_path / "lightcurves"

# Check how many light curves are available
files = sorted(lc_path.glob("*_lc.csv"))
print("Number of light curves:", len(files))

# Choose an individual supernova to investigate
sn_name = "ZTF17aadlxmv"
file_path = lc_path / f"{sn_name}_lc.csv"

# Despite the CSV extension, the measurements are whitespace separated
# Comment lines beginning with # are ignored
df = pd.read_csv(file_path, sep=r"\s+", comment="#")

# Inspect the columns and first few observations when needed
# print("\nSupernova:", sn_name)
# print("Number of observations:", len(df))
# print("Columns:", df.columns.tolist())
# print(df.head(10))

# Plot flux against observation time for each ZTF filter
plt.figure(figsize=(10, 6))

for band, colour in [("ztfg", "green"), ("ztfr", "red"), ("ztfi", "orange")]:
    data = df[df["filter"] == band]

    plt.errorbar(
        data["mjd"], data["flux"],
        yerr=data["flux_err"],
        fmt="o", markersize=3,
        color=colour, label=band, alpha=0.7
    )

plt.xlabel("Modified Julian Date (MJD)")
plt.ylabel("Flux")
plt.title(f"Light Curve of {sn_name}")
plt.xlim(58800, 59000)
plt.ylim(-10000, 110000)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Now look at a spectrum of a different supernova
spec_path = data_path / "spectra"
spec_name = "ZTF18aaasvcd_20180216_SEDm_1.ascii"
spec_file = spec_path / spec_name

# First column: wavelength; second column: spectral flux
spectrum = np.loadtxt(spec_file, usecols=(0, 1))
wavelength = spectrum[:, 0]
flux = spectrum[:, 1]

# Inspect the wavelength grid if needed
# print(wavelength)

plt.figure(figsize=(11, 5))
plt.plot(wavelength, flux, color="grey", linewidth=2)
plt.xlabel("Wavelength (Å)")
plt.ylabel("Flux")
plt.title(spec_name)
plt.tight_layout()
plt.show()
