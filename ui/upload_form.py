"""
Upload of a CDF file on the Load Data page.
"""

import streamlit as st

from errors import LOAD_ERRORS, explained
from session.loading import forget_page_settings
from session.request import go_to
from ui.form_parts import step_heading
from ui.messages import show_problem


@st.cache_data(show_spinner=False, max_entries=4)
def _read_upload(raw: bytes) -> dict:
    from themis_data import read_cdf
    return read_cdf(raw)


def render_upload_form():
    """Upload a CDF file: its scalar and vector variables become datasets."""
    step_heading(1, "Upload a CDF File")
    up = st.file_uploader("CDF File", type=['cdf'], label_visibility="collapsed",
                          help="A CDF file from THEMIS or another space physics mission, up to 200 MB.")
    if up is None:
        st.caption("Variables with one value or a 3- or 4-component vector per time are read, each on its own time "
                   "axis. Plasma parameters, the cascade rate and the solar wind need data loaded from the server.")
        return
    try:
        with st.spinner("Reading the file"):
            found = _read_upload(up.getvalue())
    except LOAD_ERRORS as e:
        show_problem("The file was not opened", explained(e))
        return
    step_heading(2, "Variables")
    names = list(found)
    picked = st.multiselect("Variables", names, key=f"up_vars_{up.file_id}", placeholder="Choose the variables to open",
                            format_func=lambda n: f"{n}  ({'vector' if found[n].attrs.get('kind') == 'vector' else 'scalar'}"
                                                  f", {len(found[n]):,} samples)")
    st.caption(f"{len(names)} time series in {up.name}")
    if st.button("Open in the Lab", type="primary", width="stretch", disabled=not picked):
        st.session_state.data = {n: found[n] for n in picked}
        st.session_state.data_loaded = True
        st.session_state.subsample_cache = {}
        st.session_state.load_warnings = []
        st.session_state.loaded_items = []
        st.session_state.download_info = {'contexts': [], 'file': up.name}
        st.session_state.request = {'file': up.name, 'items': []}
        forget_page_settings()
        go_to('ts')
