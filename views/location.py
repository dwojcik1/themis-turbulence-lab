"""
Location and Solar Wind: region, upstream conditions and the T96 model field.
"""

import numpy as np
import streamlit as st

from errors import LOAD_ERRORS, explained
from session.positions import ORBIT_PAD_H, most_common, region_result
from session.request import interval_text
from themis_data import craft
from ui.controls import control_row, page_head, server_only
from ui.datasets import interval_title
from ui.drawing import earth_image
from ui.messages import show_problem
from ui.orbit_form import PROBE_COLORS
from ui.plot_pages import PAGE_TITLES
from ui.plot_state import show_figure, show_notes, widget_key

_REGION_COLORS = {'Solar wind': '#e6a100', 'Magnetosheath': '#2e8b57', 'Magnetosphere': '#3566d6',
                  'Unknown': '#888888'}


def _omni_rows(up):
    """Medians of the upstream solar wind: [(name, value, unit)]."""
    med = up.median(numeric_only=True)

    def f(key, fmt):
        v = med.get(key, np.nan)
        return format(v, fmt).replace('-', '−') if np.isfinite(v) else "–"
    cone = np.degrees(np.arccos(np.clip(abs(med.get('Bx', np.nan)) / med.get('B', np.nan), 0, 1)))
    return [("Field |B|", f('B', '.1f'), "nT"), ("B<sub>y</sub> GSM", f('By_GSM', '.1f'), "nT"),
            ("B<sub>z</sub> GSM", f('Bz_GSM', '.1f'), "nT"),
            ("Cone angle", f"{cone:.0f}" if np.isfinite(cone) else "–", "°"), ("Speed", f('V', '.0f'), "km/s"),
            ("Density", f('n', '.1f'), "cm⁻³"), ("Dynamic pressure", f('Pdyn', '.2f'), "nPa"),
            ("Proton β", f('beta', '.2g'), ""), ("Alfvén Mach number", f('M_A', '.1f'), ""),
            ("Magnetosonic Mach number", f('M_ms', '.1f'), ""), ("SYM-H", f('SYM_H', '.0f'), "nT")]


_PLACE_VIEWS = ["Location", "Upstream Solar Wind", "Model Magnetic Field"]


def render_context_page(datasets: dict, info: dict, subsample_pts: int):
    """Where the probes were, the solar wind upstream of the Earth, and the measured field against a model.
    One view at a time; all probes loaded for the interval are shown together."""
    page_head(PAGE_TITLES['render_context_page'])
    if server_only(info):
        return
    S = st.session_state
    contexts = info['contexts']
    spans = list(dict.fromkeys(tuple(t) for _, t in contexts))
    bar = control_row()
    view = bar.segmented_control("View", _PLACE_VIEWS, default=_PLACE_VIEWS[0], key=widget_key("ctx_view"), required=True,
                                 label_visibility="collapsed")
    trange = spans[0]
    if len(spans) > 1:
        if S.get(widget_key("ctx_span")) not in spans:
            S.pop(widget_key("ctx_span"), None)
        trange = bar.selectbox("Interval", spans, key=widget_key("ctx_span"), format_func=interval_text, width=330,
                               label_visibility="collapsed")
    probes = [p for p, t in contexts if tuple(t) == trange]
    cache, fresh, results = S.setdefault('region_cache', {}), False, {}
    for p in probes:
        if (p, trange) not in cache:
            try:
                with st.spinner(f"Loading OMNI solar wind and the position of {craft(p)}"):
                    cache[(p, trange)] = region_result(p, trange)
                fresh = True
            except LOAD_ERRORS as e:
                show_problem(f"The location of {craft(p)} is not available", explained(e), st.warning)
                continue
        results[p] = cache[(p, trange)]
    if not results:
        return
    if fresh:
        st.rerun()  # the sidebar was drawn before this page: redraw it with the region
    if next(iter(results.values())).get('nominal'):
        st.warning("OMNI has no solar wind data for this interval yet (it is published one to two months behind). "
                   "The region uses average conditions, P_dyn 2 nPa and B_z 0, so treat it as a rough guide; the "
                   "model field is not computed.")
        if view != "Location":
            return
    if view == "Location":
        _render_location(results, trange)
    elif view == "Upstream Solar Wind":
        _render_omni(next(iter(results.values())), trange)
    else:
        probe = next(iter(results))
        if len(results) > 1:
            probe = bar.segmented_control("Probe", list(results), default=probe, key=widget_key(f"ctx_probe_{''.join(results)}"),
                                          format_func=craft, required=True, label_visibility="collapsed")
        _render_t96({k: df for k, df in datasets.items() if df.attrs.get('probe') == probe
                     and tuple(df.attrs.get('trange') or ()) == trange}, results[probe], probe, trange)


def _location_table(results: dict) -> str:
    """One column per probe."""
    columns = {}
    for p, res in results.items():
        pos = res['gse'].reindex(res['times']).to_numpy()
        g = res['gsm'].reindex(res['times'])
        mlt = (12 + np.degrees(np.arctan2(np.nanmedian(g['Y']), np.nanmedian(g['X']))) / 15) % 24
        names, counts = np.unique(res['region'].astype(str), return_counts=True)
        region = names[np.argmax(counts)]
        if len(names) > 1:
            region += f"<br><small>{100 * counts.max() / counts.sum():.0f} % of the time</small>"
        if near := most_common(res['near']):
            region += f"<br><small>near the {near}</small>"
        d_mp, d_bs = float(np.nanmedian(res['d_mp'])), float(np.nanmedian(res['d_bs']))
        num = lambda v: f"{v:.1f}".replace('-', '−') if np.isfinite(v) else "–"
        columns[p] = [region] + [num(np.nanmedian(pos[:, i])) for i in range(3)] + [
            num(float(np.nanmedian(res['r']))), num(mlt), num(d_mp), num(d_bs)]
    r_e = "<small>R<sub>E</sub></small>"
    rows = ["Region", f"X GSE {r_e}", f"Y GSE {r_e}", f"Z GSE {r_e}", f"Distance to Earth {r_e}",
            "Local time <small>h MLT</small>", f"To the magnetopause {r_e}", f"To the bow shock {r_e}"]
    head = "".join(f"<th>{craft(p)}</th>" for p in columns)
    body = "".join(f"<tr><td>{name}</td>" + "".join(f"<td{' class=word' if i == 0 else ''}>{c[i]}</td>" for c in columns.values())
                   + "</tr>" for i, name in enumerate(rows))
    return f"<table class='lab-place'><tr><th></th>{head}</tr>{body}</table>"


def _render_location(results: dict, trange: tuple):
    """Orbits against the model boundaries, square, with the positions beside them."""
    import pandas as pd
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend
    from physics import shue_magnetopause, fairfield_bow_shock
    first = next(iter(results.values()))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    pdyn, bz = (float(np.nanmedian(first['up'][c])) for c in ('Pdyn', 'Bz_GSM'))
    nose = float(np.nanmedian(first['nose']))
    left, right = st.columns([5, 4], gap="large")
    with left:
        plane = st.segmented_control("Plane", ["X–Y", "X–Z"], default="X–Y", key=widget_key("ctx_plane"), required=True,
                                     label_visibility="collapsed")
    c = plane[-1]
    phi = np.linspace(-np.radians(150), np.radians(150), 600)
    fig = go.Figure()
    for r, name, color in ((shue_magnetopause(np.abs(phi), pdyn, bz), "Magnetopause", 'Magnetosphere'),
                           (fairfield_bow_shock(phi, nose), "Bow shock", 'Solar wind')):
        fig.add_trace(go.Scatter(x=r * np.cos(phi), y=r * np.sin(phi), mode='lines', name=name,
                                 line=dict(color=_REGION_COLORS[color], width=1.8)))
    many = len(results) > 1
    far = []
    for p, res in results.items():
        track = res['gse']
        color = PROBE_COLORS[p] if many else '#d62728'
        now = track[(track.index >= t0) & (track.index <= t1)]
        now = now if len(now) else track.reindex(res['times'])
        fig.add_trace(go.Scatter(x=track['X'], y=track[c], mode='lines', name=f"{craft(p)}, ±{ORBIT_PAD_H} h",
                                 line=dict(color=color, width=1), opacity=0.7, showlegend=False))
        fig.add_trace(go.Scatter(x=now['X'], y=now[c], mode='lines', name=craft(p), line=dict(color=color, width=4)))
        mid = now.iloc[[len(now) // 2]]
        fig.add_trace(go.Scatter(x=mid['X'], y=mid[c], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(size=9, color=color, line=dict(color='white', width=1.5))))
        far.append(track[['X', c]].agg(['min', 'max']))
    if earth := earth_image():
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2, xanchor='center',
                             yanchor='middle', sizing='stretch', layer='above')
    x_hi = max([nose + 4] + [float(b.loc['max', 'X']) + 3 for b in far])
    x_lo = min([-20.0] + [float(b.loc['min', 'X']) - 3 for b in far])
    y_max = max([20.0] + [float(b[c].abs().max()) + 3 for b in far])
    side = max(x_hi - x_lo, 2 * y_max)               # a square with equal scales on both axes
    lab_style(fig, height=580, xtitle="X GSE [R<sub>E</sub>]", ytitle=f"{c} GSE [R<sub>E</sub>]",
              title=interval_title('' if many else next(iter(results)), '', '', [t0, t1]))
    fig.update_xaxes(range=[x_hi, x_hi - side], scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-side / 2, side / 2], constrain='domain')
    fig.update_layout(width=570, margin=dict(l=70, r=20, t=50, b=56), title_font_size=16)
    with left:
        show_figure(auto_legend(fig, width=570), "orbit", scope=f"{trange[0]}/{plane}")
    with right:
        st.markdown(_location_table(results), unsafe_allow_html=True)
        st.caption("Medians over the interval. Distances to the boundaries are the shortest ones; positive is outside "
                   "the magnetopause and upstream of the bow shock.")
        if len(first['times']) > 2:
            figd = go.Figure()
            for p, res in results.items():
                for col, name, color, dash in (('d_mp', "To the magnetopause", 'Magnetosphere', 'solid'),
                                               ('d_bs', "To the bow shock", 'Solar wind', 'dash' if many else 'solid')):
                    if np.isfinite(res[col]).any():
                        figd.add_trace(go.Scatter(
                            x=res['times'], y=res[col], mode='lines', name=name, showlegend=not many,
                            line=dict(color=PROBE_COLORS[p] if many else _REGION_COLORS[color], dash=dash, width=1.8),
                            hovertemplate=f"{craft(p)}: %{{y:.1f}} R<sub>E</sub><extra></extra>"))
            if many:            # the colors are those of the orbits; the legend tells the two boundaries apart
                for name, dash in (("To the magnetopause", 'solid'), ("To the bow shock", 'dash')):
                    figd.add_trace(go.Scatter(x=first['times'][:1], y=[None], mode='lines', name=name,
                                              line=dict(color='black', dash=dash, width=1.8)))
            figd.add_hline(y=0, line=dict(color='black', width=1))
            lab_style(figd, height=290, xtitle="Epoch [UTC]", ytitle="Distance [R<sub>E</sub>]")
            figd.update_layout(margin=dict(t=36), legend=dict(orientation='h', x=1, y=1.01, xanchor='right', yanchor='bottom',
                                                              font=dict(size=12)))
            show_figure(figd, "boundary_distance", scope=trange[0])
    show_notes(f"The region follows from the model boundaries for the upstream solar wind, P_dyn {pdyn:.2f} nPa and B_z "
               f"{bz:.1f} nT (GSM): the Shue et al. (1998) magnetopause, and the Fairfield (1971) average bow shock scaled so "
               "that its nose matches the OMNI bow shock nose (Farris and Russell 1994 standoff distance). Both are "
               "rotationally symmetric about the X axis and drawn in the plane through the Earth, so a probe far from that "
               "plane can look closer to a boundary than it is; the distances are computed in three dimensions. Near means "
               "within the scatter of the model, about 1 R_E for the magnetopause and 1.5 R_E for the bow shock. In the distant "
               "tail, as ARTEMIS sees it, the models are extrapolated: check the region in the data. The thick part of an "
               f"orbit is the loaded interval, the thin line {ORBIT_PAD_H} h before and after it.")


def _render_omni(res, trange):
    """The solar wind around the interval, with its medians beside it."""
    import pandas as pd
    from plots import plot_stack
    o = res['omni']
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    panels = [("B [nT]", [('B', '|B|', 'black'), ('By_GSM', 'B<sub>y</sub> GSM', '#2ca02c'),
                          ('Bz_GSM', 'B<sub>z</sub> GSM', '#d62728')]),
              ("V [km/s]", [('V', 'V', 'black')]),
              ("n [cm⁻³]", [('n', 'n', 'black')]),
              ("P<sub>dyn</sub> [nPa]", [('Pdyn', 'P<sub>dyn</sub>', 'black')]),
              ("Mach", [('M_A', 'M<sub>A</sub>', 'black'), ('M_ms', 'M<sub>ms</sub>', '#d62728')]),
              ("SYM-H [nT]", [('SYM_H', 'SYM-H', 'black')])]
    fig = plot_stack([dict(kind='lines', ytitle=ytitle, traces=[(name, o.index, o[col].to_numpy(), color)
                                                                for col, name, color in series if col in o])
                      for ytitle, series in panels], title=f"Upstream solar wind, {t0:%d %B %Y}", panel_height=98)
    for i in range(len(panels)):
        fig.add_vrect(x0=t0, x1=t1, fillcolor='#3566d6', opacity=0.18, line_width=0, row=i + 1, col=1)
        fig.update_yaxes(nticks=4, row=i + 1, col=1)
    left, right = st.columns([5, 2], gap="large")
    with left:
        show_figure(fig, "solar_wind_omni", scope=trange[0])
    with right:
        rows = "".join(f"<tr><td>{a}</td><td>{b} <span>{u}</span></td></tr>" for a, b, u in _omni_rows(res['up']))
        st.markdown(f"<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Medians over the interval</td></tr>"
                    f"{rows}</table>", unsafe_allow_html=True)
    show_notes("1-min OMNI data, time-shifted to the bow shock nose (King and Papitashvili 2005). The shaded band is the "
               "loaded interval. The cone angle is between the IMF and the Sun-Earth line; below about 45° the subsolar "
               "shock is quasi-parallel and a foreshock forms upstream of it.")


def _component(field, i: int):
    """Column i of a field (n, 3), or its magnitude for i = 3."""
    return field[:, i] if i < 3 else np.linalg.norm(field, axis=1)


def _render_t96(datasets, res, probe, trange):
    """The measured field against IGRF and Tsyganenko T96 at the position of the probe."""
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plots import lab_style
    from physics import T96_VALID
    times = res['times']
    if len(times) > 400:
        times = times[np.linspace(0, len(times) - 1, 400).astype(int)]
    gsm = res['gsm'].reindex(times, method='nearest', tolerance=pd.Timedelta(seconds=40)).to_numpy()
    upt = res['up'].reindex(times)
    try:
        model = _t96_cached(times.values, gsm, upt['Pdyn'].to_numpy(), upt['SYM_H'].to_numpy(),
                            upt['By_GSM'].to_numpy(), upt['Bz_GSM'].to_numpy())
    except ImportError:
        st.info("The geopack package is not installed, so the model field is not available.")
        return
    reg = most_common(res['region'])
    if reg != 'Magnetosphere':
        st.info(f"{craft(probe)} is in the {reg.lower()}. T96 describes the field inside the magnetopause only, so "
                "this comparison is not meaningful here.")
    elif float(np.nanmedian(res['r'])) > 40:
        st.info("T96 is fitted to data inside about 40 R_E; at lunar distance it is an extrapolation.")
    med = upt.median(numeric_only=True)
    labels = {'Pdyn': 'P_dyn', 'SYM_H': 'SYM-H', 'By_GSM': 'B_y', 'Bz_GSM': 'B_z'}
    out = [f"{labels[k]} {med[k]:.3g} (fitted {lo:g} to {hi:g})" for k, (lo, hi) in T96_VALID.items()
           if np.isfinite(med.get(k, np.nan)) and not (lo <= med[k] <= hi)]
    if out:
        st.warning("Upstream conditions outside the T96 fitting range: " + "; ".join(out) + ".")
    fgm = next((df for df in datasets.values() if df.attrs.get('instrument') == 'FGM'
                and {'Bx', 'By', 'Bz'} <= set(df.columns)), None)
    coord = (fgm.attrs.get('coord') or '').lower() if fgm is not None else 'gsm'
    if coord not in ('gse', 'gsm'):
        st.info(f"FGM is loaded in {coord.upper()}; load it in GSE or GSM to compare with the model.")
        coord, fgm = 'gsm', None
    b_mod = model[coord]
    obs = None
    if fgm is not None:
        o = fgm[['Bx', 'By', 'Bz']].resample('30s').mean()
        obs = o.reindex(o.index.union(times)).interpolate(method='time', limit_area='inside').reindex(times).to_numpy()
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.015)
    for i, name in enumerate(('B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|')):
        if obs is not None:
            fig.add_trace(go.Scatter(x=times, y=_component(obs, i), mode='lines', name='FGM, 30 s means', showlegend=i == 0,
                                     line=dict(color='black', width=1.5), legendgroup='obs'), row=i + 1, col=1)
        fig.add_trace(go.Scatter(x=times, y=_component(b_mod, i), mode='lines', name='IGRF + T96', showlegend=i == 0,
                                 line=dict(color='#d62728', width=1.5, dash='dash'), legendgroup='mod'), row=i + 1, col=1)
        fig.update_yaxes(title_text=f"{name} [nT]", row=i + 1, col=1)
    lab_style(fig, height=600, title=interval_title(probe, '', coord.upper(), [pd.Timestamp(t) for t in trange]))
    for i, name in enumerate(('B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|')):
        fig.update_yaxes(title_text=f"{name} [nT]", title_font=dict(size=13), tickfont_size=11, nticks=5, row=i + 1, col=1)
    fig.update_layout(legend=dict(orientation='h', y=1.005, x=1, xanchor='right', yanchor='bottom'), margin=dict(t=56),
                      title_font_size=16)
    fig.update_xaxes(title_text="Epoch [UTC]", row=4, col=1)
    left, right = st.columns([5, 2], gap="large")
    with left:
        show_figure(fig, "field_model_t96", scope=f"{probe}/{trange[0]}")
    with right:
        if obs is not None:
            d = obs - b_mod
            num = lambda v: f"{np.nanmedian(v):.1f}".replace('-', '−')
            rows = [(f"ΔB<sub>{c}</sub>", num(d[:, i]), "nT") for i, c in enumerate('xyz')]
            rows += [("|ΔB|", num(np.linalg.norm(d, axis=1)), "nT"), ("Dipole tilt", num(model['tilt']), "°")]
            st.markdown("<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Median, measured minus model</td>"
                        "</tr>" + "".join(f"<tr><td>{a}</td><td>{b} <span>{u}</span></td></tr>" for a, b, u in rows)
                        + "</table>", unsafe_allow_html=True)
        else:
            st.caption(f"Load FGM of {craft(probe)} to compare the model with the measured field.")
    show_notes("IGRF internal field plus the T96 external field (Tsyganenko 1995; Tsyganenko and Stern 1996), driven "
               "by the OMNI dynamic pressure, B_y and B_z (GSM) and SYM-H in place of Dst, computed with the geopack "
               "package at the STATE positions (1 min).")


@st.cache_data(show_spinner="Computing the T96 model field", ttl=3600, max_entries=8)
def _t96_cached(times, gsm, pdyn, symh, by, bz):
    from physics import tsyganenko_t96
    return tsyganenko_t96(times, gsm, pdyn, symh, by, bz)
