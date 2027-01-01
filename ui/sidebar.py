"""
The sidebar: the loaded request, neighboring intervals, links, export and colors.
"""

import streamlit as st

from palettes import DEFAULT_PALETTE, PALETTE_HELP, PALETTE_NAMES, swatch_html
from session.loading import shift_request
from session.positions import region_label
from session.request import common_value, go_to, interval_text, item_label, request_summary, share_link, share_params
from ui.messages import show_problem
from ui.mission_info import view_mission_modal
from ui.text import duration_text


def _sb_label(text: str, first: bool = False):
    st.markdown(f"<div class='sb-label{' first' if first else ''}'>{text}</div>", unsafe_allow_html=True)


def _render_export(data: dict):
    from export import FORMATS, WHOLE, to_bytes
    keys = [k for k, v in data.items() if hasattr(v, 'to_csv')]
    fmt = st.selectbox("Format", list(FORMATS), key="export_format",
                       help="CDF is the format of the space physics archives, read by PySPEDAS, SPEDAS and Autoplot. netCDF "
                            "is common in models and in Python, MATLAB and IDL.")
    ext, mime = FORMATS[fmt]
    names = keys + (["All Loaded Data"] if ext in WHOLE and len(keys) > 1 else [])
    if st.session_state.get("export_dataset") not in names:
        st.session_state.pop("export_dataset", None)
    name = names[0] if len(names) == 1 else st.selectbox("Dataset", names, key="export_dataset")
    chosen = {k: data[k] for k in keys} if name == "All Loaded Data" else {name: data[name]}
    stem = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
    probe = common_value([dict(probe=v.attrs.get('probe', '')) for v in chosen.values()], 'probe')
    st.download_button(f"Download {ext.upper()}", data=lambda: to_bytes(chosen, ext),
                       file_name=f"{'th' + probe if probe else 'themis'}_{stem}.{ext}", mime=mime, width="stretch",
                       on_click="ignore")


def _render_color_choice():
    """One palette for the spectrograms and lines of every figure."""
    if st.session_state.get("palette") not in PALETTE_NAMES:
        st.session_state["palette"] = DEFAULT_PALETTE
    name = st.selectbox("Color Palette", PALETTE_NAMES, key="palette", help=PALETTE_HELP)
    st.markdown(swatch_html(name), unsafe_allow_html=True)


def render_sidebar():
    import pandas as pd
    with st.sidebar:
        # Logo at the top of the sidebar (placed by CSS in the header row); opens the home page
        if st.button("THEMIS Turbulence Laboratory, home", key="sb_logo"):
            go_to('load')
        data = st.session_state.get('data') or {}
        loaded = st.session_state.get('data_loaded', False) and data
        req = st.session_state.get('request')
        if loaded and req:
            _sb_label("Loaded Data", first=True)
            if req.get('file'):
                st.markdown(f"<div class='sb-card'><b>{req['file']}</b><br>{len(data)} variable"
                            f"{'s' if len(data) != 1 else ''}</div>", unsafe_allow_html=True)
            else:
                products, sc, when = request_summary(req)
                contexts = st.session_state.get('download_info', {}).get('contexts') or []
                if len(contexts) == 1:
                    probe, trange = contexts[0]
                    reg = region_label({'probe': probe, 'trange': trange})
                    body = (f"<b>{products}</b><br>{sc}, {duration_text(*[pd.Timestamp(t) for t in trange])}"
                            f"<br><span class='mono'>{when}</span>" + (f"<br>{reg}" if reg else ""))
                else:
                    items = st.session_state.get('loaded_items') or []
                    rows = "".join(f"<div class='sb-item'>{item_label(it, when=False)}<br><span class='mono'>"
                                   f"{interval_text(it['trange'])}</span></div>" for it in items[:8])
                    more = f"<div class='sb-item'>and {len(items) - 8} more</div>" if len(items) > 8 else ""
                    body = f"<b>{products}</b>{rows}{more}"
                st.markdown(f"<div class='sb-card'>{body}</div>", unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                if c1.button("← Earlier", width="stretch", help="Same products, each for the window just before its own"):
                    with st.spinner("Loading"):
                        shift_request(-1)
                    st.rerun()
                if c2.button("Later →", width="stretch", help="Same products, each for the window just after its own"):
                    with st.spinner("Loading"):
                        shift_request(+1)
                    st.rerun()
            if missing := st.session_state.get('load_warnings'):
                st.caption("Not loaded: " + "; ".join(map(str, missing)))
            if err := st.session_state.pop('sidebar_error', None):
                show_problem("That window was not loaded", err, st.warning)
            if st.button("New Request", width="stretch", help="Back to the data form, filled in with this request"):
                go_to('load')

            _render_color_choice()

        _sb_label("Tools", first=not (loaded and req))
        c1, c2 = st.columns(2)
        if loaded:
            with c1.popover("Export", width="stretch"):
                _render_export(data)
            if share_params():
                with c2.popover("Share Link", width="stretch"):
                    st.caption("This link reopens the same probe, products, interval and page. "
                               "The address bar holds it too.")
                    st.code(share_link(), language=None, wrap_lines=True)
            c1, c2 = st.columns(2)
        if c1.button("Mission Info", width="stretch", help="About the THEMIS and ARTEMIS missions"):
            view_mission_modal()
        st.checkbox("Show Timing", key="perf_telemetry", help="Show how long downloads and computations take")
        st.markdown("<div class='sidebar-author'>Built by "
                    "<a href='https://dwojcik1.github.io' target='_blank'>Dariusz A. Wójcik</a></div>",
                    unsafe_allow_html=True)
