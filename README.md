# Exploring the Extremes of the Thermonuclear Supernova Family

Code developed for my final-year Physics with Astrophysics Master's research project at Lancaster University, supervised by Dr Georgios Dimitriadis.

The project investigates thermonuclear supernovae using spectroscopy and light curves from ZTF Data Release 3 (DR3), with particular interest in unusual objects and their potential physical origins. The longer-term aim is to investigate these objects using the RIDDLER radiative-transfer emulator.

This repository contains the data processing, sample selection, photometric interpolation and spectral calibration investigations carried out during the project.

## Project structure

- `current/` — latest working versions of the analysis scripts.
- `historical/` — preserved earlier scripts documenting the development of the investigation.
- `data/` — local ZTF DR3 data (not uploaded).
- `results/` — generated catalogues, tables and analysis outputs (not uploaded).
- `figures/` — generated figures (not uploaded).
- `filter_responses/` — locally stored ZTF filter transmission curves.

The historical scripts document earlier approaches, including investigations that were subsequently revised or abandoned. The current scripts are maintained for reproducibility, although some represent exploratory tests rather than methods adopted for the final analysis.

## Current scripts

| Script | Purpose |
|---|---|
| `dfcatalogues.py` | Combines DR3 light-curve information, SALT2 parameters and the spectroscopic log. |
| `riddler_selection.py` | Applies the preliminary spectral selection and investigates temporal coverage. |
| `plot_survey.py` | Plots the spectral selection and epoch coverage. |
| `plot_dr3.py` | Processes and plots ZTF light curves and spectra, including nightly binning and limiting magnitudes. |
| `photometric_gp.py` | Fits Gaussian processes to ZTF light curves and estimates photometric magnitudes at spectral observation times. |
| `gp_figure.py` | Plots the GP-interpolated light curves, uncertainties and spectral observation epochs. |
| `snoopy_mangle_dr3.py` | Applies SNooPy spectral mangling using GP-interpolated photometry. |
| `plot_snoopy.py` | Compares original and mangled spectra and their synthetic-photometry residuals. |
| `distance_modulus.py` | Calculates luminosity distances and distance moduli using the catalogue redshifts. |
| `rest_frame_luminosity.py` | Converts mangled spectra into rest-frame spectral luminosities. |
| `spectral_figures.py` | Produces additional figures from the earlier wavelength-sampling investigation. |

## Data and selection

The initial matched DR3 catalogue contains 10,195 supernovae and 16,745 spectra.

The preliminary RIDDLER sample uses:

- Redshift: 0 ≤ z ≤ 0.06
- Rest-frame spectral phase: −11 to +5 days relative to SALT2 maximum
- Systematic spectral SNR ≥ 10
- At least two qualifying spectra per supernova

These cuts yield 1,051 supernovae with 2,706 spectra.

A wider discovery sample is also retained for investigating unusual objects.

For the current GP and mangling analysis, SEDM spectra are excluded, and supernovae must have at least two qualifying spectra spanning three or more rest-frame days. This produces a working sample of 159 supernovae with 561 spectra.

The photometric analysis excludes observations with any of the first five quality-flag bits set, using `(flag & 31) == 0`. The remaining observations are normalised to a common zero point of 30 and combined into nightly bins using inverse-variance weighting. Detections and 5σ sensitivity limits are then calculated from the binned flux measurements.

## Wavelength sampling investigation

The earlier wavelength-spacing analysis compares spectra with median sampling intervals of ≤10 Å and ≤3 Å.

Wavelength spacing is used as a preliminary estimate or proxy for spectral resolution in this investigation, rather than as a direct measurement of instrumental resolving power.

The effect of these requirements on sample retention, observing epochs and instrument contributions was investigated separately. The corresponding scripts are preserved in `historical/`.

## Gaussian-process interpolation

Gaussian-process regression is used to estimate photometric fluxes and magnitudes at the times of the spectral observations.

The analysis uses the `george` package with a Matérn-3/2 covariance kernel, fitting the ZTF g, r and i light curves independently in flux space.

The GP fits use observations between −25 and +65 rest-frame days relative to SALT2 maximum. A minimum of eight photometric nights and three significant detections are required for each filter.

Additional requirements are applied to avoid predictions across large photometric gaps. The analysis requires nearby detections bracketing each spectral epoch and a maximum fractional GP uncertainty of 15%.

Of the 561 spectra in the working sample, 213 have suitable GP predictions in at least two photometric bands.

The GP predictions, fitting information and nightly photometry are saved in `results/riddler/gp_photometry/`.

## Synthetic photometry and mangling

Synthetic AB magnitudes are calculated by integrating observed-frame spectra through the ZTF transmission curves.

The earlier photometric comparison used nightly-binned light curves and linear interpolation in flux to estimate measurements at spectral observation times. A preliminary two-parameter mangling experiment then applied a smooth wavelength-dependent multiplicative correction to match the available photometry.

These exploratory scripts are preserved in `historical/`.

The current approach uses GP-interpolated photometry and SNooPy's `mangle_spectrum2()` routine to correct the spectral continuum shape and flux normalisation.

SNooPy's built-in ZTF g, r and i filter responses are used to calculate synthetic magnitudes. Spectra require sufficient wavelength coverage in at least two filters before mangling is attempted.

The `spline` mangling method is used to apply a smooth wavelength-dependent correction. An additional normalisation is calculated using the GP-predicted AB magnitudes to place the corrected spectra on a photometric flux scale.

The initial mangling analysis successfully corrected 72 spectra from 43 supernovae. Of these, nine supernovae retain at least two mangled spectra separated by three or more rest-frame days.

The corrected spectra and accompanying diagnostic outputs are saved in `results/riddler/spectral_mangling/`.

The absolute flux calibration and treatment of spectral uncertainties still require further verification before physical modelling. In particular, the agreement between corrected synthetic magnitudes and GP photometry is not an independent validation of the calibration.

## Luminosity distances and rest-frame spectra

Luminosity distances and distance moduli are calculated from the catalogue redshifts using Astropy's `FlatLambdaCDM` cosmology.

The current calculations adopt:

- Hubble constant: H₀ = 70 km s⁻¹ Mpc⁻¹
- Matter density parameter: Ωₘ = 0.30

The calculated distances are saved in `results/riddler/distances/`.

The successfully mangled spectra are then converted into rest-frame wavelength and spectral luminosity density using the corresponding redshifts and luminosity distances.

These calculations currently assume that the mangled spectra are correctly calibrated in physical flux units. Galactic and host-galaxy extinction corrections have not yet been applied.

The rest-frame spectra are saved in `results/riddler/rest_frame_luminosity/`.

These are preliminary outputs, and the required spectral input format for RIDDLER is still being investigated.

## Running the code

Python 3.13.5 was used for the current analysis. Package versions are recorded in `requirements.txt`, including NumPy, pandas, Matplotlib, SciPy, george, SNooPy and Astropy.

Install the dependencies using:

```bash
python -m pip install -r requirements.txt
```

The main workflow begins with:

```bash
python current/dfcatalogues.py
python current/riddler_selection.py
python current/plot_survey.py
```

The Gaussian-process interpolation is then performed using:

```bash
python current/photometric_gp.py
```

A smaller test can be run using:

```bash
python current/photometric_gp.py --max-sne 5
```

The GP results can be inspected using:

```bash
python current/gp_figure.py
```

The spectral mangling analysis uses:

```bash
python current/snoopy_mangle_dr3.py --check-install
python current/snoopy_mangle_dr3.py
```

The `--check-install` option checks the SNooPy ZTF filter definitions before processing the spectra. The `--overwrite` option can be used to regenerate previously saved mangled spectra.

The results can be inspected using:

```bash
python current/plot_snoopy.py
```

The distance and rest-frame luminosity calculations are then performed using:

```bash
python current/distance_modulus.py
python current/rest_frame_luminosity.py
```

The earlier wavelength-sampling, synthetic-photometry and preliminary mangling investigations are preserved in `historical/` and can be run separately where the required input files are available.

Some scripts allow the supernova, selection settings or plotting ranges to be changed near the beginning of the file.

## Data availability and filter responses

The original DR3 data and generated catalogues are stored locally and are not included in this repository. Reproducing the full analysis requires authorised access to the corresponding data.

The scripts expect the DR3 data in `data/dr3_kris/`, with light curves in `lightcurves/`, standardised spectra in `spectra/standardised/`, and the corresponding catalogue tables in `tables/`.

ZTF g, r and i transmission curves were downloaded from the Spanish Virtual Observatory (SVO) Filter Profile Service, under the Palomar/ZTF filter set.

SVO Filter Profile Service:
https://svo2.cab.inta-csic.es/theory/fps3/

The transmission curves should be placed in `filter_responses/` and named `ZTF_g.dat`, `ZTF_r.dat` and `ZTF_i.dat` before running the earlier spectral-photometry scripts.

The current SNooPy mangling script uses the ZTF filter definitions provided by SNooPy rather than these locally stored files.

## Development history

The `historical/` directory preserves earlier stages of the analysis, including initial light-curve processing, empirical SNR calculations, wavelength-sampling investigations, revisions to the DR3 selection and preliminary spectral mangling.

The accompanying research logbook records the chronology of the investigations, intermediate results, unsuccessful approaches and subsequent methodological changes.

Git version tracking began on 23 November 2026. Earlier research development was recorded locally and in the contemporary logbook.

