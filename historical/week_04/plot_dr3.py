
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Settings
# --------------------------------------------------

project = Path(__file__).resolve().parents[2]

# Supernovae to investigate
sn_names = [
    "ZTF18aagrtxs",
]

# Spectrum selection: "highest_snr" or "nearest_maximum"
spectrum_mode = "highest_snr"

# Specify an exact filename to override the automatic choice
chosen_spectra = {
    # "ZTF18aagrtxs": "paste_spectrum_filename_here",
}

# Light-curve settings
phase_limits = (-25, 100)
snr_threshold = 5

# Keep only flag = 0 measurements if required
# Still need to check what the DR3 flags mean
good_flags_only = False

# Spectral wavelength settings
# "observed" divides wavelengths by (1 + z)
# "rest" keeps wavelengths unchanged
input_wavelength_frame = "observed"

# Optional wavelength range in the plotted frame
wavelength_limits = None

# Show ZTF filter transmission curves on the spectrum
show_filter_responses = True

filter_files = {
    "g": project / "filter_responses" / "ZTF_g.dat",
    "r": project / "filter_responses" / "ZTF_r.dat",
    "i": project / "filter_responses" / "ZTF_i.dat"
}

# --------------------------------------------------
# Load catalogues
# --------------------------------------------------

results = Path(__file__).resolve().parent / "results"
figures = Path(__file__).resolve().parent / "figures"
figures.mkdir(exist_ok=True)

sn_catalogue = pd.read_csv(
    results / "sn_catalogue.csv"
).set_index("sn_name")

spec_catalogue = pd.read_csv(
    results / "spectrum_catalogue.csv"
)

bands = {
    "ztfg": ("g", "#009E73", "o"),
    "ztfr": ("r", "#D55E00", "s"),
    "ztfi": ("i", "#0072B2", "D")
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

if input_wavelength_frame not in ["observed", "rest"]:
    raise ValueError("Unknown input_wavelength_frame")

# --------------------------------------------------
# Investigate each supernova
# --------------------------------------------------

for name in sn_names:

    if name not in sn_catalogue.index:
        print(f"{name} not found in the catalogue.")
        continue

    sn = sn_catalogue.loc[name]
    z = sn["z"]
    t0 = sn["t0"]

    if pd.isna(z) or pd.isna(t0) or z <= -1:
        print(f"{name}: redshift or SALT2 maximum unavailable.")
        continue

    print(f"\n{name}")
    print(f"Redshift: {z:.5f}")
    print(f"SALT2 maximum: MJD {t0:.3f}")

    # --------------------------------------------------
    # Select a spectrum
    # --------------------------------------------------

    spectra = spec_catalogue[
        spec_catalogue["sn_name"] == name
    ].copy()

    print(f"\nAvailable spectra: {len(spectra)}")

    if not spectra.empty:
        print(
            spectra[
                ["spec_name", "phase", "instrument", "sys_snr"]
            ]
            .sort_values("phase")
            .round(2)
            .to_string(index=False)
        )

    selected = None

    if not spectra.empty:

        if name in chosen_spectra:
            match = spectra[
                spectra["spec_name"] == chosen_spectra[name]
            ]

            if match.empty:
                raise ValueError(
                    f"Spectrum not found: {chosen_spectra[name]}"
                )

            selected = match.iloc[0]

        elif spectrum_mode == "highest_snr":
            selected = spectra.sort_values(
                "sys_snr", ascending=False
            ).iloc[0]

        elif spectrum_mode == "nearest_maximum":
            available = spectra.dropna(subset=["phase"])

            if not available.empty:
                selected = available.loc[
                    available["phase"].abs().idxmin()
                ]

        else:
            raise ValueError("Unknown spectrum_mode")

    # --------------------------------------------------
    # Load and bin the light curve
    # --------------------------------------------------

    lc = pd.read_csv(
        sn["lc_file"],
        sep=r"\s+",
        comment="#"
    )

    for column in ["mjd", "flux", "flux_err", "ZP"]:
        lc[column] = pd.to_numeric(
            lc[column], errors="coerce"
        )

    lc["filter"] = lc["filter"].str.strip().str.lower()

    # Keep usable photometric measurements
    good = (
        lc["filter"].isin(bands)
        & np.isfinite(lc["mjd"])
        & np.isfinite(lc["flux"])
        & np.isfinite(lc["flux_err"])
        & (lc["flux_err"] > 0)
        & np.isfinite(lc["ZP"])
    )

    lc = lc[good].copy()

    # Optional photometric quality selection
    if good_flags_only:
        flags = pd.to_numeric(
            lc["flag"], errors="coerce"
        )
        lc = lc[flags == 0].copy()

    if lc.empty:
        print("No usable light-curve measurements.")
        continue

    # Compare calculated magnitudes with the released values
    if "mag" in lc.columns:
        reported = pd.to_numeric(
            lc["mag"], errors="coerce"
        )

        check = reported.between(10, 30) & (lc["flux"] > 0)

        if check.any():
            calculated = (
                lc.loc[check, "ZP"]
                - 2.5 * np.log10(lc.loc[check, "flux"])
            )

            difference = np.median(
                np.abs(reported[check] - calculated)
            )

            print(
                f"Median magnitude difference: "
                f"{difference:.3f} mag"
            )

    # Convert fluxes to a common zero point
    zp = 30.0
    scale = 10 ** (0.4 * (zp - lc["ZP"]))

    lc["flux"] *= scale
    lc["flux_err"] *= scale

    # Group measurements by filter and UTC day
    lc["night"] = np.floor(lc["mjd"]).astype(int)

    # Inverse-variance weighted fluxes
    lc["weight"] = 1 / lc["flux_err"] ** 2
    lc["weighted_flux"] = lc["weight"] * lc["flux"]
    lc["weighted_mjd"] = lc["weight"] * lc["mjd"]

    nightly = (
        lc.groupby(["filter", "night"], as_index=False)
        .agg(
            weight=("weight", "sum"),
            weighted_flux=("weighted_flux", "sum"),
            weighted_mjd=("weighted_mjd", "sum"),
            n_observations=("mjd", "size")
        )
    )

    nightly["flux"] = nightly["weighted_flux"] / nightly["weight"]
    nightly["flux_err"] = 1 / np.sqrt(nightly["weight"])
    nightly["mjd"] = nightly["weighted_mjd"] / nightly["weight"]

    # Rest-frame phase relative to SALT2 maximum
    nightly["phase"] = (
        nightly["mjd"] - t0
    ) / (1 + z)

    # Photometric signal-to-noise ratio
    nightly["snr"] = (
        nightly["flux"] / nightly["flux_err"]
    )

    # Magnitudes and errors for significant detections
    detected = nightly["snr"] >= snr_threshold

    nightly["mag"] = np.nan
    nightly["mag_err"] = np.nan

    nightly.loc[detected, "mag"] = (
        zp - 2.5 * np.log10(
            nightly.loc[detected, "flux"]
        )
    )

    nightly.loc[detected, "mag_err"] = (
        2.5 / np.log(10)
        * nightly.loc[detected, "flux_err"]
        / nightly.loc[detected, "flux"]
    )

    # Calculate the 5-sigma limit for every nightly measurement
    nightly["mag_limit"] = (
        zp - 2.5 * np.log10(
            snr_threshold * nightly["flux_err"]
        )
    )

    # Save all nightly measurements
    nightly.to_csv(
        results / f"{name}_nightly.csv",
        index=False
    )

    # Restrict the displayed phase range
    view = nightly[
        nightly["phase"].between(*phase_limits)
    ]

    print(f"\nNightly bins: {len(nightly)}")
    print(
        f"Detections in plotted range: "
        f"{(view['snr'] >= snr_threshold).sum()}"
    )
    print(
        f"Non-detections in plotted range: "
        f"{(view['snr'] < snr_threshold).sum()}"
    )

    # --------------------------------------------------
    # Plot the light curve
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8.5, 5),
        layout="constrained"
    )

    n_limits_plotted = 0

    for band, (label, colour, marker) in bands.items():

        data = view[view["filter"] == band]

        # Plot the significant detections
        detections = data[
            data["snr"] >= snr_threshold
        ]

        if not detections.empty:
            ax.errorbar(
                detections["phase"],
                detections["mag"],
                yerr=detections["mag_err"],
                fmt=marker,
                ms=4,
                color=colour,
                linestyle="none",
                label=f"ZTF {label}"
            )

        # Find all the non-detections in this filter
        limits = data[
            data["snr"] < snr_threshold
        ]

        # Only show the deepest real 5-sigma limit
        if not limits.empty:

            index = limits["mag_limit"].idxmax()
            limit = limits.loc[index]

            ax.scatter(
                limit["phase"],
                limit["mag_limit"],
                marker="v",
                s=42,
                facecolors="none",
                edgecolors=colour,
                linewidths=1.2
            )

            n_limits_plotted += 1

            print(
                f"ZTF {label}: {len(detections)} detections, "
                f"{len(limits)} non-detections. "
                f"Showing 5-sigma limit at "
                f"{limit['phase']:+.1f} days, "
                f"mag {limit['mag_limit']:.2f}"
            )

        else:
            print(
                f"ZTF {label}: {len(detections)} detections, "
                "no non-detections"
            )

    # SALT2 maximum and the selected spectrum
    ax.axvline(
        0,
        color="0.5",
        ls="--",
        label="SALT2 maximum"
    )

    if selected is not None and pd.notna(selected["phase"]):
        ax.axvline(
            selected["phase"],
            color="#70439A",
            ls=":",
            label=f"Spectrum ({selected['phase']:+.1f} d)"
        )

    # Only add the limit to the legend if one was plotted
    if n_limits_plotted > 0:
        ax.scatter(
            [], [],
            marker="v",
            s=40,
            facecolors="none",
            edgecolors="0.4",
            label=f"{snr_threshold:g}σ upper limit"
        )

    ax.set_xlim(phase_limits)
    ax.set_xlabel("Rest-frame phase (days)")
    ax.set_ylabel("Apparent magnitude (mag)")
    ax.set_title(name)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=9)

    fig.savefig(figures / f"{name}_lightcurve.pdf")
    fig.savefig(
        figures / f"{name}_lightcurve.png",
        dpi=300
    )

    # --------------------------------------------------
    # Plot the spectrum
    # --------------------------------------------------

    if selected is not None:

        spectrum = pd.read_csv(
            selected["spec_file"],
            sep=r"\s+",
            comment="#",
            header=None,
            usecols=[0, 1],
            names=["wave", "flux"]
        )

        spectrum = spectrum.apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        spectrum = spectrum.sort_values("wave")

        wave = spectrum["wave"].to_numpy()
        flux = spectrum["flux"].to_numpy()

        # Convert observed wavelength to rest-frame wavelength
        if input_wavelength_frame == "observed":
            wave = wave / (1 + z)

        # Keep the original released spectral flux values
        fig, ax = plt.subplots(
            figsize=(8.5, 4.8),
            layout="constrained"
        )

        ax.plot(
            wave,
            flux,
            color="#354A63",
            lw=1
        )

        # Plot the ZTF filter transmission curves
        if show_filter_responses:

            filter_ax = ax.twinx()

            for band, (label, colour, marker) in bands.items():

                filter_file = filter_files[label]

                if not filter_file.exists():
                    raise FileNotFoundError(
                        f"Filter response not found: {filter_file}"
                    )

                response = pd.read_csv(
                    filter_file,
                    sep=r"[\s,]+",
                    engine="python",
                    comment="#",
                    header=None,
                    usecols=[0, 1],
                    names=["wavelength", "transmission"]
                )

                response = response.apply(
                    pd.to_numeric, errors="coerce"
                ).dropna()

                response = response.sort_values("wavelength")

                # Filter wavelengths are observed-frame wavelengths
                filter_wave = (
                    response["wavelength"].to_numpy() / (1 + z)
                )

                transmission = (
                    response["transmission"].to_numpy()
                )

                filter_ax.plot(
                    filter_wave,
                    transmission,
                    color=colour,
                    lw=1.5,
                    alpha=0.85,
                    label=f"ZTF {label}"
                )

            filter_ax.set_ylim(0, 1.05)
            filter_ax.set_ylabel("Transmission")

            filter_ax.legend(
                frameon=False,
                fontsize=9,
                loc="upper right"
            )

        if wavelength_limits is not None:
            ax.set_xlim(wavelength_limits)
        else:
            ax.set_xlim(wave.min(), wave.max())

        ax.set_xlabel("Rest-frame wavelength (Å)")
        ax.set_ylabel("Flux")

        ax.set_title(
            f"{name} — {selected['instrument']}, "
            f"{selected['phase']:+.1f} d"
        )

        fig.savefig(
            figures / f"{name}_spectrum.pdf"
        )
        fig.savefig(
            figures / f"{name}_spectrum.png",
            dpi=300
        )

        print(f"\nSelected spectrum: {selected['spec_name']}")
        print(f"Instrument: {selected['instrument']}")
        print(f"Rest-frame phase: {selected['phase']:+.2f} d")
        print(f"Systematic SNR: {selected['sys_snr']:.2f}")
        print(
            f"Plotted wavelength range: "
            f"{wave.min():.0f}–{wave.max():.0f} Å"
        )

plt.show()
