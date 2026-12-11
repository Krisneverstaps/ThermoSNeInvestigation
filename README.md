# Exploring the Extremes of the Thermonuclear Supernova Family

Code developed for my final-year Physics with Astrophysics Master's research project at Lancaster University, supervised by Dr Georgios Dimitriadis.

The project investigates thermonuclear supernovae using spectra and light curves from ZTF Data Release 3 (DR3). The initial analysis focuses on normal Type Ia supernovae to establish a reference population before investigating peculiar objects and their possible explosion mechanisms using RIDDLER.

## Project structure

- `current/` – current analysis scripts.
- `historical/` – earlier scripts and investigations.
- `data/` – locally stored observational data.
- `results/` – generated tables and processed spectra.
- `figures/` – generated figures.

The observational data and generated results are not included in this repository.

## Analysis

The initial DR3 catalogue contains 10,195 supernovae and 16,745 spectra.

Spectra are selected within a redshift range of 0 < z ≤ 0.06 and a rest-frame phase range of −11 to +5 days. SEDM spectra are excluded due to their low resolution.

The current sample uses the catalogue classifications `Ia`, `SN Ia`, `Ia-norm` and `Ia;Ia-norm`. Other classifications are retained separately for future investigation.

Gaussian processes with a Matérn-3/2 kernel are fitted to the ZTF light curves to estimate photometric fluxes at the spectral epochs. SNooPy is then used to calibrate the spectra against the g and r photometry, with the i band retained as an independent diagnostic.

Three cumulative selections are used to investigate the effect of relaxing the photometric and spectral quality requirements.

| Selection | Gold | Silver | Bronze |
|---|---:|---:|---:|
| Minimum spectral SNR | 10 | 10 | 9 |
| Maximum GP fractional uncertainty | 10% | 15% | 15% |
| Minimum spectral time span (days) | 3 | 2 | 1 |

Luminosity distances are calculated using a flat ΛCDM cosmology with H₀ = 67.4 km/s/Mpc and Ωₘ = 0.315.

First-light estimates are obtained using the rise-time relation from Miller et al. (2020). These are used alongside the early photometry to construct provisional explosion-time priors within the RIDDLER model-age range.

The final spectra retain their observed wavelengths and flux densities. A minimum fractional flux uncertainty of 5% is adopted. Galactic extinction is estimated using the SFD dust maps through `sfdmap2`, with the Schlafly and Finkbeiner (2011) recalibration. Host extinction is included as a fitted parameter in RIDDLER.

## Current results

Results as of 11 December 2026:

| Selection | Gold | Silver | Bronze |
|---|---:|---:|---:|
| Spectra with suitable GP predictions | 851 | 1,144 | 1,173 |
| Successfully calibrated spectra | 717 | 948 | 974 |
| Calibrated supernovae | 583 | 767 | 791 |
| Multi-epoch RIDDLER candidates | 42 | 72 | 93 |
| Spectra within multi-epoch candidates | 131 | 205 | 247 |

These selections are cumulative. The candidates remain provisional pending visual inspection and further validation.

## Running the analysis

Run the main scripts in the following order from the project directory:

```text
python current/dfcatalogues.py
python current/riddler_selection.py
python current/photometric_gp.py
python current/snoopy_mangle_dr3.py
python current/distance_modulus.py
python current/estimate_first_light.py
python current/validate_first_light.py
python current/prepare_riddler_inputs.py
```

To prepare an individual supernova for RIDDLER:

```text
python current/build_riddler.py --sn ZTF21aaqytjr --tier gold
```

Existing GP and mangling results are protected against accidental overwriting. Use `--replace-production` and `--overwrite` respectively when intentionally repeating the analysis, after backing up previous results.

RIDDLER is installed separately from this repository.

## Data and dependencies

The scripts expect the DR3 data in `data/dr3_kris/` and the SFD dust maps in `data/sfddata-master/`.

The Python dependencies are listed in `requirements.txt` and can be installed using:

```text
python -m pip install -r requirements.txt
```

## Development history

Earlier approaches, tests and selection methods are preserved in `historical/`. Some exploratory plotting scripts also remain in `current/` and use outputs from earlier stages of the project.

The research logbook contains further details of the methods, results, limitations and changes made throughout the investigation.