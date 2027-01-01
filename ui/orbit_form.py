"""
The orbit preview on the Load Data page.
"""

import numpy as np
import streamlit as st

from errors import LOAD_ERRORS, DataError, explained
from session.products import load_product
from session.request import TIME_FORMAT
from themis_data import PROBES, craft, probe_choice
from ui.drawing import earth_image
from ui.form_parts import step_heading, time_range_inputs
from ui.messages import show_problem
from ui.plot_state import show_figure

PROBE_COLORS = {'a': '#d62728', 'b': '#e6a100', 'c': '#2ca02c', 'd': '#1f77b4', 'e': '#9467bd'}


def _orbit_tracks(probes: tuple, trange: tuple, coord: str) -> dict:
    """{probe: positions, or the reason they are missing}. Only load_product caches, so a
    failed download is tried again."""
    out = {}
    for p in probes:
        try:
            out[p] = load_product('state', 'pos', p, trange, coord)['Position']
        except LOAD_ERRORS as e:
            out[p] = explained(e, craft(p))
    return out


def render_orbit_form():
    """Orbit projections of the probes from the STATE position."""
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend
    from physics import shue_magnetopause, fairfield_bow_shock
    from datetime import date, time as dtime
    step_heading(1, "Projection")
    c1, c2 = st.columns(2)
    plane = c1.selectbox("Projection Plane", ['XY', 'XZ', 'YZ'], key="orb_plane")
    coord = c2.selectbox("Coordinates", ['GSE', 'GSM'], key="orb_coord")
    probes = st.multiselect("Probes", list(PROBES), key="orb_probes",
                            format_func=probe_choice(st.session_state.get("orb_start_date", '2008')))
    step_heading(2, "Time Range")
    for k, v in (("orb_start_date", date(2008, 2, 24)), ("orb_start_time", dtime(0, 0)),
                 ("orb_end_date", date(2008, 2, 28)), ("orb_end_time", dtime(0, 0))):
        st.session_state.setdefault(k, v)
    start, end = time_range_inputs("orb_")
    days = (end - start).total_seconds() / 86400
    st.caption("In the tail seasons of 2008 and 2009 the probes had orbits of 1, 2 and 4 days; the ARTEMIS probes "
               "take about a month to circle the Earth with the Moon. Up to 31 days.")
    if days <= 0:
        st.error("The end must be after the start. Change one of the two.")
    elif days > 31:
        st.warning(f"The interval is {days:.0f} days long. Choose at most 31 days.")
    if not probes:
        st.caption("Pick at least one probe")
    go_ = st.button("Plot Orbits", type="primary", width="stretch", disabled=not (0 < days <= 31) or not probes)
    if go_:
        st.session_state["orb_request"] = (tuple(probes), (start.strftime(TIME_FORMAT), end.strftime(TIME_FORMAT)), coord.lower())
    req = st.session_state.get("orb_request")
    if not req:
        return
    probes_, trange, crd = req
    with st.spinner("Loading STATE positions"):
        tracks = _orbit_tracks(probes_, trange, crd)
    ax = {'X': 0, 'Y': 1, 'Z': 2}
    h, v = ax[plane[0]], ax[plane[1]]
    fig = go.Figure()
    if plane in ('XY', 'XZ'):       # nominal boundaries, P_dyn 2 nPa and B_z 0
        th = np.linspace(-np.radians(150), np.radians(150), 400)
        r_mp = shue_magnetopause(np.abs(th), 2.0, 0.0)
        fig.add_trace(go.Scatter(x=r_mp * np.cos(th), y=r_mp * np.sin(th), mode='lines', name='Magnetopause, nominal',
                                 line=dict(color='#8a8a8a', width=1.2, dash='dash'), hoverinfo='skip'))
        r_bs = fairfield_bow_shock(th)
        fig.add_trace(go.Scatter(x=r_bs * np.cos(th), y=r_bs * np.sin(th), mode='lines', name='Bow shock, nominal',
                                 line=dict(color='#b0b0b0', width=1.2, dash='dot'), hoverinfo='skip'))
    errors = []
    span = 15.0
    for p, df in tracks.items():
        if isinstance(df, DataError):
            errors.append(df)
            continue
        xyz = df[['X', 'Y', 'Z']].to_numpy()
        span = max(span, float(np.nanmax(np.abs(xyz[:, [h, v]]))) + 3)
        fig.add_trace(go.Scatter(x=xyz[:, h], y=xyz[:, v], mode='lines', name=craft(p),
                                 line=dict(color=PROBE_COLORS[p], width=1.8),
                                 customdata=df.index.strftime('%Y-%m-%d %H:%M'),
                                 hovertemplate="%{customdata}<br>%{x:.1f}, %{y:.1f} R<sub>E</sub><extra>" + craft(p)
                                               + "</extra>"))
        fig.add_trace(go.Scatter(x=[xyz[-1, h]], y=[xyz[-1, v]], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=PROBE_COLORS[p], size=8)))
    earth = earth_image()
    if earth:
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2, xanchor='center',
                             yanchor='middle', sizing='stretch', layer='above')
    t0, t1 = trange
    lab_style(fig, height=640, xtitle=f"{plane[0]} {crd.upper()} [R<sub>E</sub>]",
              ytitle=f"{plane[1]} {crd.upper()} [R<sub>E</sub>]", title=f"THEMIS orbits | {t0[:16]} – {t1[:16]}")
    xr = [span, -span] if h == 0 else [-span, span]
    fig.update_xaxes(range=xr, scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-span, span], constrain='domain')
    show_figure(auto_legend(fig, width=900), "orbits", scope=f"{plane}/{crd}")
    if errors:
        show_problem("Not every orbit was loaded", errors, st.warning)
    st.caption("STATE positions, 1 min. Dots mark the end of each track. X points to the Sun, which is on the left "
               "in the XY and XZ planes. Boundaries: Shue et al. (1998) magnetopause and Fairfield (1971) bow shock "
               "for average solar wind (P_dyn 2 nPa, B_z 0).")
