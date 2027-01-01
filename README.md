# THEMIS Turbulence Lab

A web app for studying plasma turbulence with data of NASA's THEMIS mission and its two ARTEMIS probes in lunar orbit. You choose probes, an instrument and an interval; the app downloads the data and computes spectra, increment statistics, the energy cascade rate and the plasma parameters of the interval. There is nothing to install.

Open it at https://themis-turbulence-lab.streamlit.app. The [MMS Turbulence Lab](https://mms-turbulence-lab.streamlit.app) does the same for MMS, with the same analysis methods.

## Data

The app reads level 2 data of FGM, SCM, EFI and ESA and the STATE positions, for any of the five probes. [PySPEDAS](https://github.com/spedas/pyspedas) downloads them from the THEMIS data server at UC Berkeley. The solar wind comes from 1-min OMNI. One request can combine several products, each with its own probe, coordinates and time range. You can also plot the orbits or upload a CDF file of your own.

Fast survey and burst data cover only parts of each orbit. The form shows when each data rate has data on the chosen day, and picking a stretch fills in the time range. Two example events are ready to load: the substorm onset of 26 February 2008 on THEMIS D (Angelopoulos et al. 2008) and solar wind upstream of the Moon on ARTEMIS P2.

## Analysis

The event overview, the time series and a page on data quality show what the interval looks like. The plasma parameters come from FGM and ESA. Another page places the probes against the magnetopause of Shue et al. (1998) and the bow shock of Fairfield (1971), and compares the measured field with IGRF plus the Tsyganenko T96 model.

Power spectra use the Welch method. Their power-law ranges are found automatically, set by hand or searched by slope, and are named from where they sit against the ion and electron scales. There is also a Morlet wavelet spectrogram, and the variance anisotropy and compressibility of the magnetic field.

For intermittency and the cascade there are PDFs with moments and their uncertainties, structure functions up to order 6 with scale-dependent kurtosis and extended self-similarity, the partial variance of increments (PVI), the phase coherence index (Hada et al. 2003; Koga et al. 2007) and the energy cascade rate from the Politano–Pouquet third-order law.

Figures can be sized for a journal column and saved as PNG or JPEG at 600 dpi, or as SVG or PDF. Data can be exported as CSV, text, CDF or netCDF. The address of a page holds the products, the intervals and the page, so a copied link reopens the same data.

## Good to know before you use the results

- Taylor-shifted frequencies assume a flow much faster than the Alfvén speed. The app warns when V/V_A is below 2, which is common in the near-Earth plasma sheet.
- ESA moments are computed on the ground and assume protons. The ion velocity is left out where the instrument flags it, which happens often in the cold solar wind beam.
- ESA moments come once per spin (3 s, or 4 s on ARTEMIS), so the cascade rate reaches down to lags of a few spins only.
- The spin-axis component of the electric field is filled in from E·B = 0 (the dot0 product of EFI).
- A request can hold 24 products and 31 days, with about 8 million samples per product and 16 million together. Wave burst data at 8192 Hz therefore load in windows of at most about 15 minutes.

## Run it on your computer

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run streamlit_app.py
```

The first load of a session takes about 10 s longer, because PySPEDAS has to start. Downloaded files are kept in `.cache/spedas`; set `SPEDAS_DATA_DIR` to use another folder.

The app starts in `streamlit_app.py`. `views/` has one file per page, `ui/` the controls and forms the pages share, and `session/` the loaded data and the plasma parameters. The analysis is in `physics.py`, the figures in `plots.py` and `figure_settings.py`, and the data access, with the list of instruments, in `themis_data.py`.

## Citation

If you use the app in your work, please cite it as given in `CITATION.cff` or under "How to Cite This App" on its first page. Please also cite PySPEDAS and the instrument papers of the data you use.

## Author and license

Dariusz A. Wójcik, https://dwojcik1.github.io

The code is open source under the [Apache License 2.0](LICENSE). The files of other projects in `static/pdf/` keep their own licenses.

## Acknowledgements

I thank Dr. David G. Sibeck and Dr. John C. Dorelli for sponsoring my research at NASA Goddard Space Flight Center (GSFC). This work was supported by the THEMIS mission under WBS 960804.01.01.01.

We acknowledge NASA contract NAS5-02099 and V. Angelopoulos for use of data from the THEMIS mission. Specifically: C. W. Carlson and J. P. McFadden for use of ESA data; K. H. Glassmeier, U. Auster and W. Baumjohann for the use of FGM data provided under the lead of the Technical University of Braunschweig and with financial support through the German Ministry for Economy and Technology and the German Center for Aviation and Space (DLR) under contract 50 OC 0302; J. W. Bonnell and F. S. Mozer for use of EFI data; A. Roux and O. Le Contel for use of SCM data. Mission overview: Angelopoulos (2008), Space Sci. Rev. 141, 5, doi:10.1007/s11214-008-9336-1.
