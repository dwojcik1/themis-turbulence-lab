# THEMIS Turbulence Lab

Load field and plasma data from NASA's THEMIS mission and its two ARTEMIS probes in lunar orbit, and study an interval in the browser: plasma parameters, power and wavelet spectra with spectral ranges classified by plasma scale, PDFs, turbulence intensity, structure functions, scale-dependent kurtosis, phase coherence, the energy cascade rate and PVI.

A light companion to the [MMS Turbulence Lab](https://mms-turbulence-lab.streamlit.app): the same analysis methods, with THEMIS data read through [PySPEDAS](https://github.com/spedas/pyspedas).

## What it does

**Data**

- Level 2 data of any of the five probes (THEMIS A–E), several at once, downloaded by PySPEDAS from the THEMIS data server at UC Berkeley and kept in a local file cache.
- **Instruments:** FGM (spin fit, 4 Hz, 128 Hz burst), SCM (8 Hz, 128 Hz, 8192 Hz), EFI (spin fit, 8 Hz, 128 Hz, 8192 Hz), ESA ion and electron moments and energy spectra (reduced, full, burst) and STATE positions, in GSE, GSM or DSL.
- **Load list:** every product has its own probe, coordinates, dates and times, so one request can mix them freely; step all of them to the window just before or after from the sidebar.
- **Data availability:** for the chosen day, when each data rate has data, with every fast-survey and burst stretch listed; picking one fills in the time range and data rate.
- **Plot orbits** of any of the five probes from the STATE positions, and **upload a CDF file** of your own to analyze its time series.
- **Mission Info** on THEMIS and ARTEMIS in the sidebar.
- Two example events that fill in the probe and the time range: the 26 February 2008 substorm onset on THEMIS D (Angelopoulos et al. 2008) and solar wind upstream of the Moon on ARTEMIS P2.
- **Shareable links:** the address holds every product with its probe, coordinates and interval, and the page, so a copied link or a reload reopens the same data.

**Figures**

- **Several plots in one figure:** "Add Plot to This Figure" on the analysis pages adds a plot with its own dataset, variable and settings under the others, on one time axis, on time since the start of each interval, or on separate axes. A bar at the top of the window moves between them.
- **Color palettes:** 16 palettes for spectrograms and lines, four of them for protanopia, deuteranopia, tritanopia and achromatopsia.
- **Axis limits and plot settings** under every figure: limits, linear or log axes, color range, marks at chosen times or values, and the look for a paper: one or two journal columns (89 or 183 mm) with the size of text and lines on paper, PNG or JPEG at 600 dpi, SVG or PDF with embedded fonts, six fonts, panel letters, ticks inside or outside, a dash pattern for every line.

**Pages**

| Group | Page | What it does |
| --- | --- | --- |
| Data | Load Data | Load THEMIS data, plot orbits or upload a CDF file |
| Interval | Event Overview | Field, density, velocities, temperature and ion and electron spectrograms of any probe, survey or fast survey |
| | Time Series | All datasets stacked on one time axis (min/max envelope so spikes survive), ESA energy spectrograms |
| | Data Quality and Statistics | Coverage and gaps, mean field, fluctuation amplitude, variance ratios, correlation time, stationarity, statistics of every variable |
| Plasma Environment | Location and Solar Wind | Orbits against the Shue et al. (1998) magnetopause and Fairfield (1971) bow shock driven by 1-min OMNI, the upstream solar wind, and the measured field against IGRF + T96 |
| | Plasma Parameters | β, Alfvén speed and Mach number, characteristic frequencies, inertial lengths and gyroradii and their Taylor-shifted frequencies, from FGM and ESA; click any of them to plot it against time |
| Spectra | PSD | Welch spectrum of a variable or of the trace, split into power-law ranges (automatic by BIC, typed, or the widest part with a given slope) and named against the plasma scales, without the spin tone and the instrument noise; anisotropy, compressibility and θ_BV |
| | Wavelet Spectrogram | Morlet wavelet power in PSD units with the cone of influence and f_ci, f_LH, f_ce |
| Intermittency and Cascade | PDF and Moments | Histograms and kernel density estimates of values or increments, moments with uncertainties, turbulence intensity (Fuchs et al. 2022) |
| | Structure Functions | S_p(τ) up to order 6, scale-dependent kurtosis, scaling exponents ζ_p with extended self-similarity, K41 and She–Lévêque |
| | Partial Variance of Increments (PVI) | Normalized vector increments against time, with the strongest events listed |
| | Phase Coherence | Phase coherence index against scale (Hada et al. 2003; Koga et al. 2007) from random-phase and equal-phase copies of the signal, with the 95 % range of random phases, next to the increment kurtosis |
| | Energy Cascade Rate | Politano–Pouquet third-order law from ESA ion moments and FGM, with a check of its assumptions |

Data export to CSV, text, CDF (ISTP) or netCDF is in the sidebar.

## Run locally

Prerequisite: [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run streamlit_app.py
```

The first load of a session imports PySPEDAS (about 10 s); the first load of a day downloads its CDF files (a few MB to tens of MB for survey products; wave burst files are much larger). Files are cached in `.cache/spedas`; set `SPEDAS_DATA_DIR` to use another folder.

## Notes on the data

- Fast survey and burst products (FGM 128 Hz, SCM, EFI 8 Hz and above, ESA burst) cover only parts of each orbit; the app reports when an interval has none.
- A request is limited to 24 products, 31 days and about 8 million samples per product and 16 million together, so 8192 Hz wave burst data load in windows of at most about 15 minutes.
- ESA moments are ground moments that assume protons; ion velocity is blanked where the instrument flags it, which is common in the cold solar wind beam.
- EFI uses the dot0 product, which fills the spin-axis component from E·B = 0.
- Taylor-shifted frequencies assume the flow is much faster than the Alfvén speed; the app warns when V/V_A < 2. In the near-Earth plasma sheet this often fails.
- ESA moments come every spin (3 s; 4 s on ARTEMIS), so the cascade rate reaches down to lags of a few spins only.

## Files

| File | Purpose |
| --- | --- |
| `streamlit_app.py` | Streamlit app: data form, sidebar, analysis pages, shareable links |
| `themis_data.py` | Instrument catalogue and PySPEDAS loader (notplot mode, so sessions do not share tplot variables), data availability, OMNI, CDF upload |
| `physics.py` | PSD, spectral ranges, wavelets, statistics, structure functions, phase coherence, cascade rate, anisotropy, PVI, plasma parameters, boundary models and T96 (from the MMS Turbulence Lab) |
| `mission_svg.py` | Diagrams for the mission dialog |
| `static/pdf/` | Saves figures as PDF in the browser: script, jsPDF, svg2pdf.js and fonts (`LICENSES.txt`) |
| `plots.py` | Plotly figures (from the MMS Turbulence Lab) |
| `figure_settings.py` | Axis limits and settings under every figure |
| `palettes.py` | Color palettes of the spectrograms and lines |
| `export.py` | Files for download: CSV, text, CDF, netCDF, tables |
| `styles.py` | Theme |

## How to cite

Wójcik, D. A. (2026). THEMIS Turbulence Lab [Computer software]. https://themis-turbulence-lab.streamlit.app

`CITATION.cff` holds the same for GitHub and reference managers.

## Author

Dariusz A. Wójcik, https://dwojcik1.github.io

## Acknowledgements

I thank Dr. David G. Sibeck and Dr. John C. Dorelli for sponsoring my research at NASA Goddard Space Flight Center (GSFC). This work was supported by the THEMIS mission under WBS 960804.01.01.01.

We acknowledge NASA contract NAS5-02099 and V. Angelopoulos for use of data from the THEMIS mission. Specifically: C. W. Carlson and J. P. McFadden for use of ESA data; K. H. Glassmeier, U. Auster and W. Baumjohann for the use of FGM data provided under the lead of the Technical University of Braunschweig and with financial support through the German Ministry for Economy and Technology and the German Center for Aviation and Space (DLR) under contract 50 OC 0302; J. W. Bonnell and F. S. Mozer for use of EFI data; A. Roux and O. Le Contel for use of SCM data. Mission overview: Angelopoulos (2008), Space Sci. Rev. 141, 5, doi:10.1007/s11214-008-9336-1.
