"""
THEMIS Turbulence Lab

Turbulence diagnostics for THEMIS and ARTEMIS data in the browser. Data are loaded with PySPEDAS. This file starts the
app and lists its pages: views/ has one file per page, ui/ what the pages share on screen, session/ the loaded data.
"""

import streamlit as st

import figure_settings
from session.loading import open_link, sync_link
from session.request import go_to
from styles import apply_custom_css
from ui.messages import guarded
from ui.plot_pages import PAGE_TITLES, analysis_page
from ui.sidebar import render_sidebar
from views.cascade import render_cascade_analysis
from views.load_data import render_data_loader
from views.location import render_context_page
from views.overview import render_overview
from views.pdf import render_pdf_analysis
from views.phase_coherence import render_phase_analysis
from views.plasma import render_plasma_page
from views.psd import render_psd_analysis
from views.pvi import render_pvi_analysis
from views.statistics import render_summary_analysis
from views.structure_functions import render_sf_analysis
from views.time_series import render_time_series_analysis
from views.wavelet import render_wavelet_analysis

SIDEBAR_TITLES = {'render_pvi_analysis': "Partial Var of Increments (PVI)"}       # shorter than on the page


# Form choices to keep while another page is shown (Streamlit drops the state of undrawn widgets)
_FORM_KEYS = {"probes", "coord", "inst_key", "esa_species", "start_date", "end_date", "start_time", "end_time",
              "start_mode", "perf_telemetry", "orb_plane", "orb_coord", "orb_probes", "orb_start_date",
              "orb_start_time", "orb_end_date", "orb_end_time", "include_current", "palette"}


def main():
    st.set_page_config(page_title="THEMIS Turbulence Lab", page_icon="assets/favicon.png", layout="wide",
                       initial_sidebar_state="auto")        # open on a desktop, closed on a phone
    apply_custom_css()
    for k, v in (('data', None), ('data_loaded', False), ('download_info', {})):
        st.session_state.setdefault(k, v)
    keep = _FORM_KEYS | st.session_state.get('_page_keys', set())
    for k in list(st.session_state.keys()):
        if k in keep or k.startswith(("rate_", figure_settings.PREFIX, figure_settings.TIME_PREFIX,
                                  figure_settings.OPEN_PREFIX)):
            st.session_state[k] = st.session_state[k]

    pages = st.session_state['pages'] = {}      # by key, so that any page can switch to another: see go_to

    def page(key, fn, path):
        pages[key] = st.Page(analysis_page(fn), title=SIDEBAR_TITLES.get(fn.__name__, PAGE_TITLES[fn.__name__]),
                             url_path=path)
        return pages[key]
    pages['load'] = st.Page(render_data_loader, title="Load Data", url_path="load", default=True)
    nav = st.navigation({
        "Data": [pages['load']],
        "Interval": [page('overview', render_overview, 'overview'),
                     page('ts', render_time_series_analysis, 'time-series'),
                     page('summary', render_summary_analysis, 'summary')],
        "Plasma Environment": [page('context', render_context_page, 'solar-wind'),
                               page('plasma', render_plasma_page, 'plasma')],
        "Spectra": [page('psd', render_psd_analysis, 'psd'), page('wavelet', render_wavelet_analysis, 'wavelet')],
        "Intermittency and Cascade": [
            page('pdf', render_pdf_analysis, 'pdf'), page('sf', render_sf_analysis, 'structure-functions'),
            page('pvi', render_pvi_analysis, 'pvi'), page('phase', render_phase_analysis, 'phase-coherence'),
            page('cascade', render_cascade_analysis, 'cascade-rate')],
    }, position="sidebar", expanded=True)
    open_link()
    sync_link()
    # Logo for the top-left corner while the sidebar is collapsed (hidden otherwise, see styles.py)
    if st.button("THEMIS Turbulence Laboratory, home", key="main_logo"):
        go_to('load')
    if err := st.session_state.pop('link_error', None):
        st.error(err)
    with guarded("The sidebar"):
        render_sidebar()
    with guarded("This page"):
        nav.run()


if __name__ == "__main__":
    main()
