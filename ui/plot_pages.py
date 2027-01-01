"""
The frame of an analysis page, with one plot or several plots one under another.
"""

import streamlit as st

from session.request import go_to
from ui.controls import page_head
from ui.drawing import DRAWN_POINTS
from ui.plot_state import current, Stage


def beside_figure(width: int, name: str) -> tuple:
    """A place for a figure of a fixed width, and the rest of the line for its table."""
    row = st.container(horizontal=True, gap="medium")
    return row.container(width=width), row.container(width="stretch", key=f"beside_{name}")


PAGE_TITLES = {
    'render_overview': "Event Overview",
    'render_time_series_analysis': "Time Series",
    'render_summary_analysis': "Data Quality and Statistics",
    'render_plasma_page': "Plasma Parameters",
    'render_context_page': "Location and Solar Wind",
    'render_psd_analysis': "Power Spectral Density (PSD)",
    'render_wavelet_analysis': "Wavelet Spectrogram",
    'render_pdf_analysis': "PDF and Moments",
    'render_sf_analysis': "Structure Functions",
    'render_phase_analysis': "Phase Coherence",
    'render_cascade_analysis': "Energy Cascade Rate",
    'render_pvi_analysis': "Partial Variance of Increments (PVI)",
}


# Pages that can show several plots one under another. True: the page works on a probe and interval, so a
# second plot needs a second probe or interval
_REPEATABLE = {'render_overview': False, 'render_plasma_page': True,
               'render_psd_analysis': False, 'render_wavelet_analysis': False, 'render_pdf_analysis': False,
               'render_sf_analysis': False, 'render_phase_analysis': False, 'render_cascade_analysis': True,
               'render_pvi_analysis': False}
MAX_PLOTS = 8


def _setting_names(page: str) -> list:
    """Widgets of a page that hold settings, not the choice of what is plotted."""
    return [n for n in st.session_state.get('_names_of', {}).get(page, ())
            if not n.endswith(('_dataset', '_context', '_col')) and not n.startswith(('axis_', 'ov_probe'))]


def _copy_settings(page: str, source: int, targets: list):
    S = st.session_state
    key = lambda name, number: f"{name}~{number}" if number else name
    for name in _setting_names(page):
        if key(name, source) in S:
            for t in targets:
                S[key(name, t)] = S[key(name, source)]
                S['_page_keys'].add(key(name, t))


def _add_plot(page: str):
    """A new plot at the end, with the settings of the last one."""
    S = st.session_state
    plots = S[f"plots_{page}"]
    S['plot_count'] = S.get('plot_count', 0) + 1       # numbers are never used twice, on any page
    _copy_settings(page, plots[-1], [S['plot_count']])
    plots.append(S['plot_count'])
    S[f"sel_{page}"] = S['plot_count']


def _remove_plot(page: str, number: int):
    """Remove a plot and forget its choices. The plot before it is shown next."""
    S = st.session_state
    plots = S[f"plots_{page}"]
    place = plots.index(number)
    S[f"plots_{page}"] = plots = [n for n in plots if n != number] or [0]
    for k in [k for k in S.get('_page_keys', set()) if k.endswith(f"~{number}")]:
        S['_page_keys'].discard(k)
        S.pop(k, None)
    S[f"sel_{page}"] = plots[max(0, place - 1)]


def _jump(page: str):
    """The user chose a plot: the page moves to it once it is drawn."""
    st.session_state['_jump'] = st.session_state.get(f"sel_{page}")


# Pages with the tables beside the figure: widths of the two columns
_BESIDE = {'render_pdf_analysis': [2, 1]}


def _render_repeated(fn, data, info, points):
    """A page with one plot, or several one under another.

    A bar at the top, which stays in view, chooses a plot. The controls of that plot follow, then the plots
    of the page as a single figure, then the tables and notes of the chosen plot."""
    page, S = fn.__name__, st.session_state
    plots = S.setdefault(f"plots_{page}", [0])
    if _REPEATABLE[page] and len(plots) > 1 and len(info.get('contexts') or []) < 2:
        plots[:] = plots[:1]         # the other probes or intervals are no longer loaded
    n, sel = len(plots), f"sel_{page}"
    if S.get(sel) not in plots:
        S[sel] = plots[0]
    chosen = S[sel]
    top = st.container(key="plot_bar", gap=None)          # stays in view when there are several plots
    with top:
        adder = page_head(PAGE_TITLES[page])
    if n > 1:
        bar = top.container(horizontal=True, gap="small", vertical_alignment="center", key="plot_tabs")
        bar.segmented_control("Plot", plots, key=sel, required=True, label_visibility="collapsed", on_change=_jump,
                              args=(page,), format_func=lambda m: f"Plot {plots.index(m) + 1}")
        bar.button("Remove This Plot", key=f"rm_{page}", on_click=_remove_plot, args=(page, chosen),
                   icon=":material/close:", type="tertiary")
        bar.button("Copy Settings to All Plots", key=f"same_{page}", on_click=_copy_settings,
                   icon=":material/content_copy:", type="tertiary",
                   args=(page, chosen, [m for m in plots if m != chosen]),
                   help="Everything except the dataset and variable")
        st.html("<style>" + ",".join(f'[data-testid="stLayoutWrapper"]:has(> .st-key-{part}_{m})' for part in ("pc", "pd", "pu")
                                        for m in plots if m != chosen)
                + "{display:none}</style>")
    # Every plot runs on every pass, so that its settings are kept; only those of the chosen one are visible
    controls = {m: st.container(key=f"pc_{m}") for m in plots}
    if page == 'render_psd_analysis':
        from plots import PSD_WIDTH
        middle, side = beside_figure(PSD_WIDTH, "psd")
    elif page in _BESIDE:
        middle, side = st.columns(_BESIDE[page], gap="medium")
    else:
        middle, side = st.container(), st.container()
    body = middle.container()
    details = {m: side.container(key=f"pd_{m}") for m in plots}
    under = {m: st.container(key=f"pu_{m}") for m in plots}
    current.stage = Stage(page, body, details, under)
    try:
        for position, plot in enumerate(plots):
            current.position, current.plot = position, plot
            if n > 1:
                details[plot].caption(f"Plot {position + 1}")
            with controls[plot]:
                fn(data, info, points)
        current.plot = current.position = 0
        jump = S.pop('_jump', None)
        current.stage.draw(plots.index(jump) if jump in plots else None)
        drawn = bool(current.stage.figures)
    finally:
        current.plot, current.position, current.stage = 0, 0, None
    if not drawn and n == 1 and not (_REPEATABLE[page] and info.get('contexts')):
        return                      # nothing to compare with
    alone = _REPEATABLE[page] and len(info.get('contexts') or []) < 2
    adder.button("Add Plot to This Figure", key=f"add_{page}", on_click=_add_plot, args=(page,), icon=":material/add:",
                 disabled=n >= MAX_PLOTS or alone,
                 help="Load a second probe or interval to compare it here" if alone else
                 f"At most {MAX_PLOTS} plots" if n >= MAX_PLOTS else
                 "One more plot in the same figure, under the others, with its own dataset, variable and settings")


def analysis_page(fn):
    def run():
        data = st.session_state.get('data') or {}
        if not st.session_state.get('data_loaded') or not data:
            page_head(PAGE_TITLES[fn.__name__])
            st.info("No data loaded yet. Choose a probe, instruments and an interval first.")
            if st.button("Go to Load Data", type="primary"):
                go_to('load')
            return
        info, points = st.session_state.get('download_info', {}), DRAWN_POINTS
        if fn.__name__ in _REPEATABLE:
            _render_repeated(fn, data, info, points)
        else:
            fn(data, info, points)
    run.__name__ = f"page_{fn.__name__}"
    return run
