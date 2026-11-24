
# Exploring the Extremes of the Thermonuclear Supernova Family

Code developed for my final-year Physics with Astrophysics Master's research project at Lancaster University, supervised by Dr Georgios Dimitriadis.

The project investigates thermonuclear supernovae using spectroscopy and light curves from ZTF Data Release 3 (DR3), with particular interest in unusual objects and their potential physical origins. The longer-term aim is to investigate these objects using the RIDDLER radiative-transfer emulator.

This repository contains the preliminary data processing, sample selection and spectral investigations carried out during the initial stages of the project.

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
| `spectral_sampling.py` | Measures wavelength spacing across the available spectra. |
| `spectral_sampling_analysis.py` | Investigates how wavelength-spacing requirements affect sample size and temporal coverage. |
| `spectral_figures.py` | Produces additional figures from the sampling analysis. |
| `Selection_cut_test.py` | Tests the effect of excluding SEDM spectra from the selection. |
| `spectral_photometry.py` | Compares synthetic AB magnitudes from spectra with interpolated light-curve photometry. |
| `spectral_mangling.py` | Tests a preliminary two-parameter wavelength-dependent flux correction. |

## Data and selection

The initial matched DR3 catalogue contains 10,195 supernovae and 16,745 spectra.

The preliminary RIDDLER sample uses:

- Redshift: 0 ≤ z ≤ 0.06
- Rest-frame spectral phase: −11 to +5 days relative to SALT2 maximum
- Systematic spectral SNR ≥ 10
- At least two qualifying spectra per supernova

These cuts yield 1,051 supernovae with 2,706 spectra.

A wider discovery sample is also retained for investigating unusual objects.

The photometric analysis excludes observations with any of the first five quality-flag bits set, using `(flag & 31) == 0`. The remaining observations are normalised to a common zero point of 30 and combined into nightly bins using inverse-variance weighting. Detections and 5σ sensitivity limits are then calculated from the binned flux measurements.

## Wavelength sampling investigation

The wavelength-spacing analysis compares spectra with median sampling intervals of ≤10 Å and ≤3 Å.

Wavelength spacing is used as a preliminary estimate or proxy for spectral resolution in this investigation, rather than as a direct measurement of instrumental resolving power.

The effect of these requirements on sample retention, observing epochs and instrument contributions is investigated separately.

## Synthetic photometry and mangling

Synthetic AB magnitudes are calculated by integrating observed-frame spectra through the ZTF transmission curves.

The photometric comparison uses nightly-binned light curves and linear interpolation in flux to estimate measurements at spectral observation times.

A preliminary two-parameter mangling experiment applies a smooth wavelength-dependent multiplicative correction to match available photometry.

This is an exploratory test, not the final spectral calibration method. In particular, fitting two parameters to two photometric bands does not provide an independent validation of the corrected spectrum.

The calculations currently assume the released spectral fluxes are in the required physical units. This assumption is to be confirmed with the project supervisor before physical modelling.

## Running the code

Python 3.13.5 was used for the current analysis. Package versions are recorded in `requirements.txt`.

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

The wavelength-sampling investigation then uses:

```bash
python current/spectral_sampling.py
python current/spectral_sampling_analysis.py
python current/spectral_figures.py
```

Other investigations can be run individually:

```bash
python current/Selection_cut_test.py
python current/plot_dr3.py
python current/spectral_photometry.py
python current/spectral_mangling.py
```

`plot_dr3.py` must be run for the chosen supernova before `spectral_photometry.py`, because it produces the nightly-binned photometry used in the comparison. The mangling script then uses the saved spectral-photometry results.

Some scripts allow the supernova, selection settings or plotting ranges to be changed near the beginning of the file.

## Data availability and filter responses

The original DR3 data and generated catalogues are stored locally and are not included in this repository. Reproducing the full analysis requires authorised access to the corresponding data.

The scripts expect the DR3 data in `data/dr3_kris/`, with light curves in `lightcurves/`, standardised spectra in `spectra/standardised/`, and the corresponding catalogue tables in `tables/`.

ZTF g, r and i transmission curves were downloaded from the Spanish Virtual Observatory (SVO) Filter Profile Service, under the Palomar/ZTF filter set.

SVO Filter Profile Service:
https://svo2.cab.inta-csic.es/theory/fps3/

The transmission curves should be placed in `filter_responses/` and named `ZTF_g.dat`, `ZTF_r.dat` and `ZTF_i.dat` before running the spectral-photometry scripts.

## Development history

The `historical/` directory preserves earlier stages of the analysis, including initial light-curve processing, empirical SNR calculations and revisions to the DR3 selection.

The accompanying research logbook records the chronology of the investigations, intermediate results, unsuccessful approaches and subsequent methodological changes.

Git version tracking began on 23 November 2026. Earlier research development was recorded locally and in the contemporary logbook.

