"""Link and validate provisional ZTF DR3 input data for RIDDLER.

From C:\\ThermoSNeInvestigation:
    python current/prepare_riddler_inputs.py
    python current/prepare_riddler_inputs.py --sn ZTF19aatlmbo

Uses:
    results/riddler/distances/mangled_spectra_distances.csv
    results/riddler/gp_photometry/gp_at_spectral_epochs_wide.csv
    results/riddler/first_light/riddler_explosion_priors.csv

Writes to results/riddler/input_preparation/:
    riddler_sn_manifest.csv        (one record per SN)
    riddler_spectrum_manifest.csv  (one record per accepted spectrum)
    riddler_input_review.csv       (SNe not currently suitable for handoff)
    input_preparation_summary.txt
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

DEFAULT_PROJECT = Path(__file__).resolve().parents[1]
MODEL_AGE_MIN = 5.0
MODEL_AGE_MAX = 30.0
EXTRA_DISTANCE_SIGMA_MAG = 0.15  # provisional independent contribution
PECULIAR_VELOCITY_SIGMA_KMS = 250.0  # explicitly assumed 1-sigma velocity dispersion
SPEED_OF_LIGHT_KMS = 299792.458


def read_csv(path, required):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the upstream script first.")
    frame = pd.read_csv(path)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def locate_spectrum(raw_path, root, sn, filename):
    """Prefer manifest's path; fall back to the known project subdirectory."""
    if pd.notna(raw_path) and str(raw_path).strip():
        path = Path(str(raw_path))
        if path.is_file():
            return path.resolve()
        if not path.is_absolute():
            candidate = root / path
            if candidate.is_file():
                return candidate.resolve()
    return root / 'results/riddler/spectral_mangling_explicit_padding/spectra_riddler' / str(sn) / str(filename)


def inspect_spectrum(path, z):
    """Check basic observational input integrity; do not alter arrays."""
    outcome = dict(file_ok=False, n_pixels=0, wavelength_obs_min_A=np.nan,
                   wavelength_obs_max_A=np.nan, wavelength_rest_min_A=np.nan,
                   wavelength_rest_max_A=np.nan, weight_nonzero_pixels=0,
                   median_fractional_flux_error=np.nan, file_problem='')
    if not path.is_file():
        outcome['file_problem'] = 'missing four-column file'
        return outcome
    try:
        data = np.loadtxt(path, comments='#', ndmin=2)
    except (ValueError, OSError) as exc:
        outcome['file_problem'] = f'cannot read spectrum: {exc}'
        return outcome
    if data.shape[0] < 2 or data.shape[1] != 4:
        outcome['file_problem'] = f'expected >=2 rows x 4 columns; got {data.shape}'
        return outcome
    w, f, e, weights = data.T
    if not np.isfinite(data).all():
        outcome['file_problem'] = 'nonfinite values'
    elif np.any(np.diff(w) <= 0) or np.any(w <= 0):
        outcome['file_problem'] = 'wavelength is not strictly increasing and positive'
    elif np.any(e <= 0):
        outcome['file_problem'] = 'flux error is not strictly positive'
    elif np.any(weights < 0) or np.any(weights > 1):
        outcome['file_problem'] = 'weight outside [0, 1]'
    elif not np.isfinite(z) or z <= 0:
        outcome['file_problem'] = 'invalid redshift'
    else:
        outcome['file_ok'] = True
    outcome['n_pixels'] = len(w)
    outcome['wavelength_obs_min_A'] = float(w.min())
    outcome['wavelength_obs_max_A'] = float(w.max())
    if np.isfinite(z) and z > 0:
        outcome['wavelength_rest_min_A'] = float(w.min() / (1 + z))
        outcome['wavelength_rest_max_A'] = float(w.max() / (1 + z))
    outcome['weight_nonzero_pixels'] = int(np.count_nonzero(weights > 0))
    # Avoid divisions by near-zero flux when checking fractional error.
    good_scale = np.percentile(np.abs(f), 90)
    useful = (np.abs(f) > 0.01 * good_scale) if good_scale > 0 else np.zeros(len(f), dtype=bool)
    if useful.any():
        outcome['median_fractional_flux_error'] = float(np.median(e[useful] / np.abs(f[useful])))
    return outcome


def build(project, sn_name=None, extra_distance_sigma=EXTRA_DISTANCE_SIGMA_MAG,
          model_age_min=MODEL_AGE_MIN, model_age_max=MODEL_AGE_MAX,
          peculiar_velocity_sigma=PECULIAR_VELOCITY_SIGMA_KMS):
    if (not np.isfinite(extra_distance_sigma) or extra_distance_sigma < 0
            or not np.isfinite(peculiar_velocity_sigma) or peculiar_velocity_sigma < 0
            or not (0 <= model_age_min < model_age_max)):
        raise ValueError('Invalid distance uncertainty, peculiar velocity, or model age settings')
    dist = read_csv(
        project / 'results/riddler/distances/mangled_spectra_distances.csv',
        ['sn_name', 'spec_name', 'status', 'riddler_output_file', 'z',
         'distance_modulus_mag'])
    gp = read_csv(
        project / 'results/riddler/gp_photometry/gp_at_spectral_epochs_wide.csv',
        ['sn_name', 'spec_name', 'spec_mjd', 'phase'])
    priors = read_csv(
        project / 'results/riddler/first_light/riddler_explosion_priors.csv',
        ['sn_name', 'first_light_mjd', 'explosion_mjd_min', 'explosion_mjd_max',
         'prior_status', 'prior_review_note'])
    dist = dist.loc[dist['status'] == 'ok'].copy()

    # The existing distance_modulus.py computes mu(z) but does NOT produce a
    # peculiar-velocity uncertainty. Construct a clearly labelled provisional
    # estimate when that optional column is absent. Use z (not the spectral
    # phase) and the standard first-order, low-z formula for magnitude error.
    redshift = pd.to_numeric(dist['z'], errors='coerce')
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_pec_estimate = (
            (5.0 / np.log(10.0)) * peculiar_velocity_sigma
            / (SPEED_OF_LIGHT_KMS * redshift)
        )
    sigma_pec_estimate = sigma_pec_estimate.where(
        np.isfinite(redshift) & (redshift > 0)
    )
    if 'sigma_mu_pec_mag' not in dist.columns:
        dist['sigma_mu_pec_mag'] = sigma_pec_estimate
        dist['sigma_mu_pec_source'] = 'estimated_from_redshift_assumed_velocity'
    else:
        dist['sigma_mu_pec_mag'] = pd.to_numeric(
            dist['sigma_mu_pec_mag'], errors='coerce'
        )
        valid_input_sigma = (
            np.isfinite(dist['sigma_mu_pec_mag'])
            & (dist['sigma_mu_pec_mag'] >= 0)
        )
        dist['sigma_mu_pec_source'] = np.where(
            valid_input_sigma,
            'provided_by_distance_table',
            'estimated_from_redshift_assumed_velocity'
        )
        dist['sigma_mu_pec_mag'] = dist['sigma_mu_pec_mag'].where(
            valid_input_sigma, sigma_pec_estimate
        )
    if sn_name:
        dist = dist.loc[dist['sn_name'] == sn_name].copy()
        if dist.empty:
            raise ValueError(f'{sn_name} has no accepted calibrated spectra')
    if dist.duplicated(['sn_name', 'spec_name']).any():
        raise ValueError('Repeated SN+spec key in accepted distance table')
    if gp.duplicated(['sn_name', 'spec_name']).any():
        raise ValueError('Repeated SN+spec key in GP table')
    if priors['sn_name'].duplicated().any():
        raise ValueError('Repeated SN key in explosion-time priors')

    # Select only columns required downstream to avoid accidental duplicate names.
    gp_cols = gp[['sn_name', 'spec_name', 'spec_mjd', 'phase']]
    prior_cols = ['sn_name', 'first_light_mjd', 'explosion_mjd_min',
                  'explosion_mjd_max', 'prior_status', 'prior_review_note']
    for name in ('model_prior_truncated', 'prior_review_required'):
        if name in priors:
            prior_cols.append(name)
    spec = dist.merge(gp_cols, on=['sn_name', 'spec_name'], how='left', validate='one_to_one')
    spec = spec.merge(priors[prior_cols], on='sn_name', how='left', validate='many_to_one')

    numbers = ['spec_mjd', 'phase', 'z', 'distance_modulus_mag',
               'sigma_mu_pec_mag', 'first_light_mjd',
               'explosion_mjd_min', 'explosion_mjd_max']
    for name in numbers:
        spec[name] = pd.to_numeric(spec[name], errors='coerce')
    spec['sigma_mu_extra_mag_assumed'] = extra_distance_sigma
    spec['sigma_mu_prior_mag'] = np.sqrt(
        spec['sigma_mu_pec_mag'] ** 2 + extra_distance_sigma ** 2)
    spec['milky_way_ebv_assumed'] = 0.0
    spec['host_ebv_assumed'] = 0.0
    spec['spectrum_frame'] = 'observer'
    spec['spectrum_flux_units'] = 'erg/s/cm2/Angstrom'
    spec['weight_policy'] = 'unity; no masks yet'

    age_factor = 1 + spec['z']
    spec['age_at_earliest_explosion_rest_d'] = (
        spec['spec_mjd'] - spec['explosion_mjd_min']) / age_factor
    spec['age_at_latest_explosion_rest_d'] = (
        spec['spec_mjd'] - spec['explosion_mjd_max']) / age_factor
    spec['age_prior_window_ok'] = (
        np.isfinite(spec['age_at_earliest_explosion_rest_d']) &
        np.isfinite(spec['age_at_latest_explosion_rest_d']) &
        (spec['age_at_earliest_explosion_rest_d'] <= model_age_max + 1e-7) &
        (spec['age_at_latest_explosion_rest_d'] >= model_age_min - 1e-7) &
        (spec['explosion_mjd_min'] < spec['explosion_mjd_max']))
    checks = []
    for row in spec.itertuples(index=False):
        path = locate_spectrum(row.riddler_output_file, project, row.sn_name, row.spec_name)
        z = float(row.z)
        checks.append(dict(spectrum_path=str(path), **inspect_spectrum(path, z)))
    spec = pd.concat([spec.reset_index(drop=True), pd.DataFrame(checks)], axis=1)
    spec['distance_prior_ok'] = (
        np.isfinite(spec['distance_modulus_mag']) &
        np.isfinite(spec['sigma_mu_prior_mag']) & (spec['sigma_mu_prior_mag'] > 0))
    spec['explosion_prior_ok'] = spec['prior_status'].isin(
        ['valid_provisional', 'valid_provisional_review']) & spec['age_prior_window_ok']
    spec['candidate_for_riddler'] = (
        spec['file_ok'] & spec['distance_prior_ok'] & spec['explosion_prior_ok'])

    # One row per supernova. These are *candidate* packages, not an API file.
    groups = spec.groupby('sn_name', sort=True)
    sn = groups.first().reset_index()
    sn['n_accepted_spectra'] = groups.size().to_numpy()
    sn['n_candidate_spectra'] = groups['candidate_for_riddler'].sum().to_numpy()
    sn['n_failed_spectrum_checks'] = (sn['n_accepted_spectra'] - sn['n_candidate_spectra'])
    sn['candidate_for_riddler'] = (
        (sn['n_candidate_spectra'] == sn['n_accepted_spectra']) &
        (sn['n_accepted_spectra'] > 0))
    sn['review_recommended'] = sn['prior_status'].eq('valid_provisional_review')
    sn['review_reason'] = sn['prior_review_note'].fillna('')
    sn.loc[sn['n_failed_spectrum_checks'] > 0, 'review_reason'] = (
        sn.loc[sn['n_failed_spectrum_checks'] > 0, 'review_reason'] +
        '; missing/invalid spectrum, distance or age/prior').str.strip('; ')
    sn['spectral_file_paths'] = groups['spectrum_path'].agg(lambda s: ' ; '.join(s)).to_numpy()

    keep_sn = [
        'sn_name', 'z', 'distance_modulus_mag', 'sigma_mu_pec_mag',
        'sigma_mu_pec_source', 'sigma_mu_extra_mag_assumed', 'sigma_mu_prior_mag',
        'first_light_mjd', 'explosion_mjd_min', 'explosion_mjd_max',
        'prior_status', 'prior_review_note', 'n_accepted_spectra',
        'n_candidate_spectra', 'candidate_for_riddler',
        'review_recommended', 'review_reason', 'spectral_file_paths',
        'milky_way_ebv_assumed', 'host_ebv_assumed']
    keep_spec = [
        'sn_name', 'spec_name', 'spectrum_path', 'spec_mjd', 'phase',
        'z', 'distance_modulus_mag', 'sigma_mu_pec_mag', 'sigma_mu_pec_source', 'sigma_mu_prior_mag',
        'explosion_mjd_min', 'explosion_mjd_max', 'prior_status',
        'age_at_latest_explosion_rest_d', 'age_at_earliest_explosion_rest_d',
        'age_prior_window_ok', 'n_pixels', 'weight_nonzero_pixels',
        'wavelength_obs_min_A', 'wavelength_obs_max_A',
        'wavelength_rest_min_A', 'wavelength_rest_max_A',
        'median_fractional_flux_error', 'file_ok', 'file_problem',
        'distance_prior_ok', 'explosion_prior_ok', 'candidate_for_riddler',
        'spectrum_frame', 'spectrum_flux_units', 'weight_policy']

    out = project / 'results/riddler/input_preparation'
    if sn_name:
        out = out / 'tests' / sn_name
    out.mkdir(parents=True, exist_ok=True)
    sn[keep_sn].to_csv(out / 'riddler_sn_manifest.csv', index=False)
    spec[keep_spec].to_csv(out / 'riddler_spectrum_manifest.csv', index=False)
    sn.loc[~sn['candidate_for_riddler'] | sn['review_recommended'], keep_sn].to_csv(
        out / 'riddler_input_review.csv', index=False)
    summary = [
        'PROVISIONAL RIDDLER INPUT ASSEMBLY',
        f'Accepted spectra linked: {len(spec)} across {len(sn)} SNe',
        f'Four-column spectra passing file checks: {int(spec.file_ok.sum())}/{len(spec)}',
        f'SNe with usable provisional packages: {int(sn.candidate_for_riddler.sum())}/{len(sn)}',
        f'Candidate spectra: {int(spec.candidate_for_riddler.sum())}/{len(spec)}',
        f'SNe requiring prior review despite valid candidate: {int((sn.candidate_for_riddler & sn.review_recommended).sum())}',
        f'Peculiar-velocity 1-sigma ASSUMED where missing: {peculiar_velocity_sigma:.1f} km/s, converted via low-z 5/ln(10) * sigma_v/(c*z)',
        f'Additional distance-modulus uncertainty ASSUMED: {extra_distance_sigma:.3f} mag, added in quadrature to sigma_mu_pec_mag',
        f'Model-age validity ASSUMED: {model_age_min:g} to {model_age_max:g} rest-frame days',
        'Input spectra are observed-frame wavelength and observed calibrated f_lambda.',
        'Milky Way and host extinction are temporarily assumed zero.',
        'Models, likelihood API, masks/weights, flux units, and redshift treatment must be confirmed with RIDDLER implementation.',
        'These are readiness checks, not proof of model validity or a completed RIDDLER config.',
    ]
    (out / 'input_preparation_summary.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    print('\n'.join(summary[:6]))
    print('\nPRIOR STATUS')
    print(sn['prior_status'].fillna('missing').value_counts().to_string())
    print('\nNON-CANDIDATES')
    non = sn.loc[~sn.candidate_for_riddler, ['sn_name', 'prior_status', 'review_reason']]
    print(non.to_string(index=False) if not non.empty else 'None')
    print(f'\nSaved to: {out}')
    return sn, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    parser.add_argument('--sn', help='Inspect only one accepted SN')
    parser.add_argument('--distance-extra-mag', type=float,
                        default=EXTRA_DISTANCE_SIGMA_MAG,
                        help='Additional INDEPENDENT distance-modulus sigma (provisional)')
    parser.add_argument('--peculiar-velocity-kms', type=float, default=PECULIAR_VELOCITY_SIGMA_KMS,
                        help='Assumed 1-sigma line-of-sight peculiar velocity if distance sigma unavailable')
    parser.add_argument('--model-age-min', type=float, default=MODEL_AGE_MIN)
    parser.add_argument('--model-age-max', type=float, default=MODEL_AGE_MAX)
    args = parser.parse_args()
    build(args.project.resolve(), args.sn, args.distance_extra_mag,
          args.model_age_min, args.model_age_max, args.peculiar_velocity_kms)


if __name__ == '__main__':
    main()
