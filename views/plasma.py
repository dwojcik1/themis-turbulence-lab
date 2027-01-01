"""
Plasma Parameters.
"""

import numpy as np
import streamlit as st

from errors import LOAD_ERRORS, combined, explained, NoData
from session.plasma import known_plasma, mean_over
from session.products import load_product
from themis_data import craft, rate_label
from ui.controls import compute_plasma_button, pick_context, server_only
from ui.datasets import interval_title, title_span
from ui.drawing import html_symbol, subsample
from ui.messages import show_problem
from ui.plot_state import details_area, plot_suffix, show_figure, show_notes, widget_key


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _plasma_series(probe: str, trange: tuple):
    """Every plasma parameter against time, at the times of the ESA ion moments, from FGM averaged over
    each ESA sample. Returns (frame, units, source); VAx, VAy, VAz are the Alfvén velocity in GSE."""
    import pandas as pd
    from physics import plasma_parameters, alfven_units
    errors, m = [], None
    for rate in ('r', 'f'):
        try:
            m = load_product('esa', rate, probe, trange, 'gse', 'ie')
        except LOAD_ERRORS as e:
            errors.append(explained(e, f"ESA {rate_label('esa', rate)}"))
            continue
        if np.isfinite(m['Ion density']['N']).sum() > 1:
            break
        errors.append(NoData(f"ESA {rate_label('esa', rate)}: no valid ion density"))
        m = None
    if m is None:
        raise combined(errors, "no usable ESA moments for this interval")
    n_i = m['Ion density']['N']
    index = n_i.index
    gap = 1.5 * pd.Series(index).diff().median()
    at = lambda x: x[~x.index.duplicated()].reindex(index, method='nearest', tolerance=gap)
    b, fgm_rate = None, ''
    for fgm_rate in ('fgl', 'fgs'):
        try:
            fgm = load_product('fgm', fgm_rate, probe, trange, 'gse')['FGM']
        except LOAD_ERRORS as e:
            errors.append(explained(e, f"FGM {fgm_rate}"))
            continue
        b = mean_over(index, fgm[['Bx', 'By', 'Bz', 'Bt']])
        if np.isfinite(b[:, 3]).mean() > 0.9:
            break
    if b is None:
        raise combined(errors, "no FGM data for this interval")
    pos = lambda x: np.where(np.asarray(x, dtype=float) > 0, np.asarray(x, dtype=float), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        params = plasma_parameters(pos(b[:, 3]), pos(n_i), pos(at(m['Electron density']['N'])),
                                   pos(at(m['Ion temperature']['T'])), pos(at(m['Electron temperature']['T'])),
                                   pos(at(m['Ion velocity']['Vt'])))
        va = np.column_stack([alfven_units(b[:, j], 1.0) / np.sqrt(pos(n_i)) for j in range(3)])
    frame = pd.DataFrame({k: v for k, (v, _) in params.items()}, index=index)
    frame[['VAx', 'VAy', 'VAz']] = va
    source = (f"ESA {rate_label('esa', rate).split(',')[0].lower()} moments and FGM "
              f"{rate_label('fgm', fgm_rate).split(',')[0].lower()}, the field averaged over each ESA sample")
    return frame, {k: u for k, (_, u) in params.items()}, source


_V_A = 'Alfvén speed V_A'


def _plasma_panel(frame, unit: str, name: str, median: float = None, points: int = 20_000) -> dict:
    """Panel of one plasma parameter against time, with the interval median dashed. The Alfvén speed comes
    with the components of the Alfvén velocity."""
    import textwrap
    from plots import COMPONENT_COLORS
    cols = [name] + (['VAx', 'VAy', 'VAz'] if name == _V_A else [])
    sub = subsample(frame[cols], points)
    label = "|V<sub>A</sub>|" if len(cols) > 1 else html_symbol(name)
    traces = [(label, sub.index, sub[name].to_numpy(), '#000000')]
    traces += [(f"V<sub>A{c[-1]}</sub>", sub.index, sub[c].to_numpy(), COMPONENT_COLORS[i])
               for i, c in enumerate(cols[1:])]
    title = "Alfvén velocity V_A GSE" if len(cols) > 1 else name
    return {'kind': 'lines', 'traces': traces, 'start': frame.index[0].to_datetime64(),
            'median': float(median) if median is not None and np.isfinite(median) else None,
            'duration': (frame.index[-1] - frame.index[0]).total_seconds(),
            'ytitle': html_symbol("<br>".join(textwrap.wrap(title, 18))) + (f"<br>[{unit}]" if unit else "")}


def _toggle_parameter(key: str, name: str):
    chosen = st.session_state.setdefault(key, [])
    if name in chosen:
        chosen.remove(name)
    else:
        chosen.append(name)
        st.toast(f"{name} is plotted below, in the order of the tables", icon=":material/arrow_downward:")


def _render_plasma_series(info, params: dict, chosen: list, medians: bool):
    """The parameters clicked in the tables against time."""
    from plots import plot_stack
    probe, trange = info['probe'], tuple(info['trange'])
    try:
        with st.spinner("Computing the parameters at every ESA sample"):
            frame, units, source = _plasma_series(probe, trange)
    except LOAD_ERRORS as e:
        show_problem("The parameters were not computed against time", explained(e))
        return
    empty = [n for n in chosen if not np.isfinite(frame[n]).any()]
    for n in empty:
        st.warning(f"{n} is not plotted: the data it needs have no valid values in this interval. Try another interval"
                   ".")
    shown = [n for n in chosen if n not in empty]
    if not shown:
        return
    panels = [_plasma_panel(frame, units[n], n, params[n][0] if medians else None) for n in shown]
    axis = frame.iloc[:, :0]
    axis.attrs.update(probe=probe, trange=trange)
    show_figure(plot_stack(panels, title=interval_title(probe.upper(), "Plasma Parameters", '', title_span(frame, trange)),
                           panel_height=280 if len(shown) == 1 else 170), "plasma_parameters",
                scope=f"{probe}/{trange[0]}/{'/'.join(shown)}", frame=axis)
    with details_area():
        cols = shown + (['VAx', 'VAy', 'VAz'] if _V_A in shown else [])
        table = frame[cols].rename(columns={n: f"{n} [{units[n]}]" if units.get(n) else n for n in shown}
                                   | {f"VA{c}": f"VA{c} GSE [km/s]" for c in 'xyz'})
        st.download_button("Download These Parameters (CSV)", table.to_csv(index_label='time'),
                           f"th{probe}_plasma_parameters.csv", "text/csv", on_click="ignore", key=f"pp_csv{plot_suffix()}")
        st.caption(f"{craft(probe)}, {source}, {len(frame):,} times. Dashed: the median from the table.")


def render_plasma_page(datasets: dict, info: dict, subsample_pts: int):
    if server_only(info):
        return
    info = pick_context(st, info, "pp_context")
    probe = info['probe'].upper()
    res = known_plasma(info)
    if res is None:
        st.caption(f"Uses |B| from FGM and ion and electron moments from ESA on {craft(probe)}, as medians over the "
                   "loaded interval. ESA reduced moments are used, full-distribution moments when reduced ones are "
                   "missing. They are downloaded if not loaded already. Once computed, every parameter can also be "
                   "plotted against time.")
        compute_plasma_button(info, "pp_compute")
        return
    inp, params = res
    names = list(params)
    groups = [("Plasma", names[:10]), ("Frequencies", names[10:15]), ("Lengths", names[15:19]),
              ("Taylor-Shifted Frequencies", names[19:])]
    pick_key = f"pp_chosen{plot_suffix()}"
    chosen = st.session_state.setdefault(pick_key, [])
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.caption("Click a parameter to plot it against time.")
    medians = c2.checkbox("Show Medians", value=True, key=widget_key("pp_medians"), help="Dashed line at the value of the table")

    def _table(title, chunk, slot):
        st.markdown(f"**{title}**")
        with st.container(key=f"pp_rows_{slot}{plot_suffix()}"):
            for n in chunk:
                c_name, c_value = st.columns([5, 2], vertical_alignment="center", gap="small")
                on = n in chosen
                c_name.button(n, key=f"pp_btn_{n}{plot_suffix()}", type="primary" if on else "tertiary",
                              icon=":material/check:" if on else ":material/show_chart:", on_click=_toggle_parameter,
                              args=(pick_key, n), help=f"{'Remove' if on else 'Show'} the plot of {n} against time")
                c_value.markdown(f"<div class='pp-value'>{params[n][0]:.4g} <span>{params[n][1]}</span></div>",
                                 unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        _table(*groups[0], 0)
        _table(*groups[2], 2)
    with c2:
        _table(*groups[1], 1)
        _table(*groups[3], 3)
    if chosen:         # in the order of the tables, whatever the order of the clicks
        _render_plasma_series(info, params, [n for n in names if n in chosen], medians)
    mach = params['Alfvén Mach number V/V_A'][0]
    if mach < 2:
        st.warning(f"The flow is slow compared with the Alfvén speed (V/V_A = {mach:.2g}). Taylor's hypothesis is "
                   "unreliable here: read the Taylor-shifted frequencies as rough guides only.")
    with details_area():
        show_notes(f"{craft(probe)}, {inp['source']}, medians over the interval. Proton-electron plasma; ESA moments "
                   "assume protons. T is the ESA average temperature, v_th = √(2kT/m), ρ = v_th/Ω_c, d = c/ω_p. The "
                   "Taylor-shifted frequency f = |V_i| / 2πL puts a length L on the spacecraft-frame frequency axis; it "
                   "holds when |V_i| ≫ V_A and fails in slow flows. Mark these frequencies on the PSD and wavelet pages. "
                   "In the plots each value comes from the density, temperature, flow speed and field at that time, so the "
                   "value of the table, computed from the medians of the interval, can differ slightly from the median of "
                   "the curve. The Alfvén velocity V_A = B/√(μ₀ρ) is a vector along the magnetic field.")
