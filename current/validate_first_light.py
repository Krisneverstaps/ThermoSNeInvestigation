"""Reproducible checks of the SALT2/Miller first-light estimates and RIDDLER priors.

Run from C:\\ThermoSNeInvestigation:
    python current/estimate_first_light.py
    python current/validate_first_light.py

Requires numpy, pandas; astroquery only on the first run to fetch Miller tables.
Published Miller et al. (2020) Tables 3 and 5 are cached locally after retrieval.
Use --refresh-miller to fetch again or --offline to use cached tables only.

Outputs: results/riddler/first_light/first_light_validation.csv
         results/riddler/first_light/first_light_review_cases.csv
         results/riddler/first_light/miller2020_crossmatch.csv (if available)
         results/riddler/first_light/first_light_validation_summary.txt

"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
MILLER_CATALOGUE = "J/ApJ/902/47"
MILLER_SERVER = "vizier.cfa.harvard.edu"


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def numbers(frame, *columns):
    for col in columns:
        if col not in frame:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")


def ztf_year(series):
    return pd.to_numeric(series.astype(str).str.extract(r"^ZTF(\d{2})")[0], errors="coerce") + 2000


def mjd_year(series):
    return pd.to_datetime(pd.to_numeric(series, errors="coerce"),
                          origin="1858-11-17", unit="D", errors="coerce").dt.year


def flag_checks(estimates, priors, nightly):
    """Cross-check estimated first light with photometry, SALT2, and age bounds."""
    if estimates["sn_name"].duplicated().any() or priors["sn_name"].duplicated().any():
        raise ValueError("Duplicate SN names in first-light estimates or explosion priors")
    if not set(priors["sn_name"]).issubset(set(estimates["sn_name"])):
        raise ValueError("Explosion priors contain SN names not in the GP first-light sample")

    # The estimates file already retains the relevant SALT2 fit flags/fitprob.
    table = estimates.copy()
    numbers(table, "x1", "x1_err", "t0", "t0_err", "fitprob", "z",
            "first_light_mjd", "first_light_uncertainty_obs_d",
            "first_gr_detection_mjd")

    # Work with the exact accepted-SN prior output, not all GP SNe.
    prior_columns = ["sn_name", "prior_status", "prior_review_note",
                     "model_age_compatible", "model_prior_truncated",
                     "n_accepted_spectra", "explosion_mjd_min", "explosion_mjd_max"]
    overlap_columns = [c for c in prior_columns if c in priors and c not in table]
    table = table.merge(priors[["sn_name"] + overlap_columns], how="left",
                        on="sn_name", validate="one_to_one")
    if "n_accepted_spectra" not in table:
        table["n_accepted_spectra"] = table["sn_name"].isin(priors["sn_name"]).astype(int)
    else:
        table["n_accepted_spectra"] = pd.to_numeric(
            table["n_accepted_spectra"], errors="coerce").fillna(0).astype(int)

    table["ztf_identifier_year"] = ztf_year(table["sn_name"])
    table["salt2_maximum_year"] = mjd_year(table["t0"])
    table["years_after_identifier"] = table["salt2_maximum_year"] - table["ztf_identifier_year"]
    table["unusual_year_flag"] = table["years_after_identifier"].abs() > 1
    table["extreme_x1_flag"] = table["x1"].abs() >= 3
    table["x1_boundary_flag"] = np.isclose(table["x1"].abs(), 5, atol=1e-6)
    table["uncertain_x1_flag"] = table["x1_err"] >= 1
    table["low_fitprob_flag"] = table["fitprob"] < 0.01
    # Do not interpret DR3 fitquality_flag/lccoverage_flag without definitions.

    required = {"sn_name", "mjd", "phase", "band", "is_detection"}
    if missing := required - set(nightly):
        raise ValueError(f"Nightly GP table missing columns: {sorted(missing)}")
    phot = nightly.copy()
    numbers(phot, "mjd", "phase", "snr", "flux", "flux_err")
    phot["band"] = phot["band"].astype(str).str.strip().str.lower()
    detected = phot["is_detection"].astype(str).str.lower().eq("true")
    phot = phot.loc[detected & phot["band"].isin(["g", "r"]) &
                    phot["phase"].between(-40, 0, inclusive="left")].copy()
    phot = phot.merge(table[["sn_name", "first_light_mjd", "t0"]], on="sn_name",
                      how="inner", validate="many_to_one")
    phot["days_before_first_light"] = phot["first_light_mjd"] - phot["mjd"]
    before = phot.loc[phot["days_before_first_light"] > 0].copy()
    before_counts = before.groupby("sn_name").size().rename("n_pre_first_light_detections")
    before_snr = before.groupby("sn_name")["snr"].max().rename("max_pre_first_light_snr")
    first = phot.groupby("sn_name")["mjd"].min().rename("first_checked_gr_detection_mjd")
    near = phot.loc[(phot["mjd"] - phot["t0"]).abs() <= 30]
    near_counts = near.groupby("sn_name").size().rename("n_gr_detections_within_30d_of_max")
    phot["obs_year"] = mjd_year(phot["mjd"])
    years = phot.merge(table[["sn_name", "ztf_identifier_year"]], on="sn_name",
                       how="left", validate="many_to_one")
    id_year_counts = (years.loc[years["obs_year"] == years["ztf_identifier_year"]]
                      .groupby("sn_name").size().rename("n_gr_detections_in_id_year"))
    for series in (before_counts, before_snr, first, near_counts, id_year_counts):
        table[series.name] = table["sn_name"].map(series)
    for col in ("n_pre_first_light_detections", "n_gr_detections_within_30d_of_max",
                "n_gr_detections_in_id_year"):
        table[col] = table[col].fillna(0).astype(int)
    table["early_detection_flag"] = table["n_pre_first_light_detections"] > 0
    table["days_first_detection_before_prior"] = (
        table["first_light_mjd"] - table["first_checked_gr_detection_mjd"]
    ).clip(lower=0)
    # This ratio is a diagnostic only: formal SALT2 uncertainties can be
    # misleading for peculiar SNe, and early detections may be unrelated.
    table["first_detection_offset_sigma"] = (
        table["days_first_detection_before_prior"] /
        table["first_light_uncertainty_obs_d"].replace(0, np.nan)
    )

    flags = ["early_detection_flag", "unusual_year_flag", "extreme_x1_flag",
             "uncertain_x1_flag", "x1_boundary_flag", "low_fitprob_flag"]
    table["any_science_review_flag"] = table[flags].any(axis=1)
    return table, flags


def text_names(series):
    return series.map(lambda x: x.decode("utf-8") if isinstance(x, bytes)
                      else str(x)).str.strip()


def load_miller(folder, offline=False, refresh=False):
    """Use local caches when present; fetch from Harvard mirror otherwise."""
    cache3 = folder / "miller2020_table3_cache.csv"
    cache5 = folder / "miller2020_table5_cache.csv"
    if cache3.exists() and cache5.exists() and not refresh:
        return read_csv(cache3), read_csv(cache5), "local cache"
    if offline:
        return None, None, "offline (no cached tables)"
    try:
        from astroquery.vizier import Vizier
        vizier = Vizier(columns=["**"], row_limit=-1,
                        vizier_server=MILLER_SERVER)
        def get(name):
            tables = vizier.get_catalogs(f"{MILLER_CATALOGUE}/{name}")
            if not tables:
                raise RuntimeError(f"Miller {name}: VizieR returned no table")
            return tables[0].to_pandas()
        table3, table5 = get("table3"), get("table5")
        # Cache only if both fetches succeeded.
        table3.to_csv(cache3, index=False)
        table5.to_csv(cache5, index=False)
        return table3, table5, f"VizieR Harvard mirror ({MILLER_SERVER})"
    except Exception as exc:
        return None, None, f"Miller fetch failed ({type(exc).__name__}: {exc})"


def miller_comparison(table, priors, folder, *, offline=False, refresh=False):
    table3, table5, source = load_miller(folder, offline, refresh)
    if table3 is None:
        return None, source
    needed3 = {"ZTF", "Rel", "Norm"}
    needed5 = {"ZTF", "trise5", "trise50", "trise95"}
    if needed3 - set(table3) or needed5 - set(table5):
        raise ValueError("Miller catalogue column names differ from expected "
                         f"(Table 3: {list(table3)}; Table 5: {list(table5)})")
    tab3 = table3.copy()
    tab5 = table5.copy()
    tab3["sn_name"] = text_names(tab3["ZTF"])
    tab5["sn_name"] = text_names(tab5["ZTF"])
    tab3 = tab3[["sn_name", "Rel", "Norm"]].rename(columns={
        "Rel": "miller_reliable", "Norm": "miller_normal_flag"})
    tab5 = tab5[["sn_name", "trise5", "trise50", "trise95"]].rename(columns={
        "trise5": "miller_rise_5_d", "trise50": "miller_rise_50_d",
        "trise95": "miller_rise_95_d"})
    for c in ("miller_reliable", "miller_normal_flag"):
        tab3[c] = text_names(tab3[c]).str.lower()
    numbers(tab5, "miller_rise_5_d", "miller_rise_50_d", "miller_rise_95_d")
    published = tab3.merge(tab5, on="sn_name", validate="one_to_one")
    overlap = table.merge(published, on="sn_name", how="inner", validate="one_to_one")
    overlap["delta_rise_d"] = overlap["rise_time_rest_d"] - overlap["miller_rise_50_d"]
    overlap["absolute_delta_rise_d"] = overlap["delta_rise_d"].abs()
    overlap["has_accepted_spectra"] = overlap["sn_name"].isin(priors["sn_name"])
    # Miller sample is an early-ZTF 2018 cohort. A matching name alone does
    # not ensure a DR3 SALT2 fit is for that same observing episode.
    overlap["2018_epoch_match"] = overlap["salt2_maximum_year"].eq(2018)
    overlap["reliable_normal_comparison"] = (
        overlap["2018_epoch_match"] & overlap["miller_reliable"].eq("y") &
        overlap["miller_normal_flag"].eq("y")
    )
    overlap.to_csv(folder / "miller2020_crossmatch.csv", index=False)
    return overlap, source


def run(project, *, offline=False, refresh=False):
    folder = project / "results/riddler/first_light"
    estimates = read_csv(folder / "sn_first_light_estimates.csv")
    priors = read_csv(folder / "riddler_explosion_priors.csv")
    nightly = read_csv(project / "results/riddler/gp_photometry/gp_nightly_photometry.csv")
    table, flag_cols = flag_checks(estimates, priors, nightly)
    flagged = table.loc[table["any_science_review_flag"]].copy()
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "first_light_validation.csv", index=False)
    flagged.to_csv(folder / "first_light_review_cases.csv", index=False)
    overlap, source = miller_comparison(table, priors, folder, offline=offline,
                                        refresh=refresh)

    n_extreme_or_uncertain = int((table["extreme_x1_flag"] |
                                  table["uncertain_x1_flag"]).sum())
    model_status = priors["prior_status"].value_counts(dropna=False).to_dict()
    clipped = priors.get("model_prior_truncated", pd.Series(False, index=priors.index))
    clipped = clipped.astype(str).str.lower().eq("true")
    clipping_text = "observational prior clipped by model-age domain"
    notes = priors.get("prior_review_note", pd.Series("", index=priors.index)).fillna("")
    clipping_only = notes.eq(clipping_text)

    lines = [
        "FIRST-LIGHT AND RIDDLER-PRIOR VALIDATION (diagnostic only)",
        f"GP supernovae: {len(table)}",
        f"SNe with accepted SNooPy spectra: {len(priors)}",
        f"SNe with valid provisional RIDDLER age-compatible priors: "
        f"{int(priors['prior_status'].astype(str).str.startswith('valid_provisional').sum())}",
        f"SNe with no compatible explosion prior: {model_status.get('no_model_compatible_prior', 0)}",
        f"Priors clipped by emulator age range: {int(clipped.sum())}",
        f"Of clipped priors, clipping-only review notes: {int(clipping_only.sum())}",
        "",
        "SALT2 AND EARLY-PHOTOMETRY DIAGNOSTICS",
        f"SNe with >=1 significant pre-first-light detection: {int(table['early_detection_flag'].sum())}",
        f"SNe with SALT2 t0 year >1 year from ZTF identifier year: {int(table['unusual_year_flag'].sum())}",
        f"SNe with |x1| >= 3 (review threshold): {int(table['extreme_x1_flag'].sum())}",
        f"SNe with x1_err >= 1 (review threshold): {int(table['uncertain_x1_flag'].sum())}",
        f"SNe meeting either criterion: {n_extreme_or_uncertain}",
        f"SNe with fitprob < 0.01: {int(table['low_fitprob_flag'].sum())}",
        f"SNe with any scientific diagnostic flag: {len(flagged)}",
        "These are not exclusion cuts. Peculiar SNe can have unusual SALT2 parameters.",
        "",
        "MILLER ET AL. (2020) CROSS-MATCH",
        f"Catalogue source: {source}",
    ]
    if overlap is None:
        lines += ["Comparison unavailable; retry when online, or provide cached tables."]
    else:
        matched_epoch = overlap["2018_epoch_match"]
        reliable = overlap["reliable_normal_comparison"]
        lines += [
            f"All identifier matches: {len(overlap)}",
            f"2018-epoch comparison matches: {int(matched_epoch.sum())}",
            f"Matches with accepted spectra: {int(overlap['has_accepted_spectra'].sum())}",
            f"2018-epoch reliable normal matches: {int(reliable.sum())}",
            f"Median |predicted - Miller median| (2018-epoch matches): "
            f"{overlap.loc[matched_epoch, 'absolute_delta_rise_d'].median():.4f} rest-frame d",
            "Rel = y: Miller reliably fitted parameters; Rel = n: unreliable.",
            "Norm = y: classified normal Type Ia in Miller's catalogue.",
            "This is an in-sample comparison, NOT independent external validation:",
            "the published x1 relation was derived using the Miller cohort.",
            "Only a few objects overlap; do not apply this sample's scatter to peculiar SNe.",
        ]
    lines += ["", "MODEL ASSUMPTIONS", "The prior is a provisional uniform interval, not a confidence interval.",
              "The Miller estimate is for first optical light, not physical explosion.",
              "The emulator age-domain and dark-phase allowance require model/supervisor review.",
              "Review flags do not remove any SNe or modify explosion-prior inputs."]
    (folder / "first_light_validation_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    focus = table.loc[table["early_detection_flag"] | table["unusual_year_flag"]]
    if not focus.empty:
        print("\nEARLY-DETECTION OR UNUSUAL-YEAR CASES")
        display = ["sn_name", "x1", "fitprob", "n_pre_first_light_detections",
                   "days_first_detection_before_prior", "ztf_identifier_year",
                   "salt2_maximum_year", "n_gr_detections_within_30d_of_max",
                   "n_accepted_spectra"]
        print(focus[[c for c in display if c in focus]].to_string(index=False))
    if overlap is not None and not overlap.empty:
        print("\nPUBLISHED RISE-TIME COMPARISON")
        print(overlap[["sn_name", "rise_time_rest_d", "miller_rise_5_d",
                       "miller_rise_50_d", "miller_rise_95_d", "delta_rise_d",
                       "miller_reliable", "miller_normal_flag", "has_accepted_spectra",
                       "2018_epoch_match"]].to_string(index=False))
    print(f"\nSaved validation outputs to: {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--offline", action="store_true", help="Use cached Miller tables only")
    parser.add_argument("--refresh-miller", action="store_true", help="Fetch Miller tables again")
    args = parser.parse_args()
    if args.offline and args.refresh_miller:
        parser.error("--offline and --refresh-miller cannot be combined")
    run(args.project, offline=args.offline, refresh=args.refresh_miller)


if __name__ == "__main__":
    main()

