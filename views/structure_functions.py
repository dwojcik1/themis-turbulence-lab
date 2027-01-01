"""
Structure Functions and the scale-dependent kurtosis.
"""

import numpy as np
import streamlit as st

from ui.controls import control_row, lag_range, number_box, pick_dataset, pick_variable
from ui.datasets import cadence_of, column_symbol, is_position, line_datasets, variable_order, vector_components
from ui.drawing import on_uniform_grid
from ui.plot_state import details_area, show_figure, show_notes, widget_key


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _sf(values: np.ndarray, max_lag: int, n_lags: int):
    from physics import structure_functions, log_lags
    lags = log_lags(len(values), max_lag, n_lags)
    return lags, structure_functions(values, lags)


def render_sf_analysis(datasets: dict, info: dict, subsample_pts: int):
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend, gaussian_line, RANGE_COLORS, COMPONENT_COLORS
    lines = {k: v for k, v in line_datasets(datasets).items() if not is_position(v)}
    if not lines:
        st.info("Structure functions need a time series, such as B, E, V, density or temperature. Load one on the Load Data page.")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    bar = control_row()
    key = pick_dataset(bar, keys, "sf_dataset")
    df = lines[key]
    comps = vector_components(df)
    col = pick_variable(bar, df, "sf_col", (["Vector"] if len(comps) >= 2 else []) + variable_order(df), len(keys))
    dt = cadence_of(df)
    n = len(df)
    if n < 50:
        st.error(f"Only {n} samples: structure functions need at least 50. Load a longer interval or a higher data "
                 "rate.")
        return
    max_s = number_box(bar, "Largest Lag", widget_key(f"sf_max_{key}"), 10 * dt, n * dt / 2, n * dt / 5, "s", 140)
    cols = comps if col == "Vector" else [col]
    values = np.ascontiguousarray(on_uniform_grid(df, cols)[1])
    with st.spinner("Computing increments at every lag"):
        lags, sf = _sf(values, max(2, int(max_s / dt)), 40)
    tau = lags * dt
    unit = df.attrs.get('unit', '')
    orders = [1, 2, 3, 4, 5, 6]
    p_max = max(1, int(np.floor(np.log10(n))) - 1)
    fig = go.Figure()
    for i, p in enumerate(orders):
        fig.add_trace(go.Scatter(x=tau, y=sf[f'S{p}'], mode='lines+markers', name=f"S<sub>{p}</sub>",
                                 line=dict(color=RANGE_COLORS[i % 5] if p != 6 else '#000', width=1.6),
                                 marker=dict(size=4), opacity=1 if p <= p_max else 0.45))
    unit_p = (unit if unit.isalpha() else f"({unit})") + "<sup>p</sup>"
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle=f"S<sub>p</sub>(τ) [{unit_p}]" if unit else "S<sub>p</sub>(τ)",
              logx=True, logy=True, title="Structure functions")
    label = f"{key}, {'all components' if col == 'Vector' else column_symbol(df, col)}"
    show_figure(auto_legend(fig, width=370), "sf", scope=f"{key}/{col}", column=(0, 2), label=label)
    fig = go.Figure()
    if col == "Vector" and sf['K_comp'].shape[1] > 1:
        for j, c in enumerate(cols):
            fig.add_trace(go.Scatter(x=tau, y=sf['K_comp'][:, j], mode='lines', name=column_symbol(df, c),
                                     line=dict(color=COMPONENT_COLORS[j % 3], width=1), opacity=0.7))
    fig.add_trace(go.Scatter(x=tau, y=sf['K'], mode='lines+markers', name='K (mean)' if col == "Vector" else 'K',
                             line=dict(color='black', width=2.2), marker=dict(size=5)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Kurtosis K(τ)", logx=True, logy=True,
              title="Scale-dependent kurtosis")
    gaussian_line(fig)
    show_figure(auto_legend(fig, width=370), "kurtosis", scope=f"{key}/{col}", column=(1, 2), label=label)

    with details_area():
        _render_exponents(key, col, tau, sf, orders, p_max, dt, n)


def _render_exponents(key, col, tau, sf, orders, p_max, dt, n):
    """Scaling exponents fitted over a range of lags."""
    import pandas as pd
    import plotly.graph_objects as go
    from physics import scaling_exponents
    from plots import lab_style, auto_legend
    st.markdown("## Scaling Exponents ζ<sub>p</sub>", unsafe_allow_html=True)
    whole = tau[-1] / tau[0]
    bar = control_row("exponents")
    rng = lag_range(bar, "Fit", f"sf_fit_{key}_{col}", tau, (tau[0] * whole ** 0.2, tau[0] * whole ** 0.7),
                    help="Lags used for ζ_p. Set them to the inertial range of your interval; the first values are only "
                         "the middle of the plotted lags.")
    ess = bar.checkbox("Extended Self-Similarity", key=widget_key("sf_ess"),
                       help="Fit S_p against S_3 instead of τ (Benzi et al. 1993); widens the usable range")
    zeta = scaling_exponents(tau, sf, orders, rng, ess=ess)
    pz = np.array(orders, dtype=float)
    zs = np.array([zeta[p][0] for p in orders])
    es = np.array([zeta[p][1] for p in orders])
    if not ess and np.isfinite(zeta[3][0]) and zeta[3][0] != 0:
        zs_n, es_n = zs / zeta[3][0], es / abs(zeta[3][0])
    else:
        zs_n, es_n = zs, es
    g1, g2 = st.columns([3, 2])
    with g1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pz, y=zs_n, mode='markers+lines', name='Measured',
                                 error_y=dict(type='data', array=es_n, visible=True),
                                 line=dict(color='#d62728', width=2), marker=dict(size=8)))
        pp = np.linspace(0, 6.5, 50)
        fig.add_trace(go.Scatter(x=pp, y=pp / 3, mode='lines', name='K41: p/3', line=dict(color='#888', dash='dash')))
        fig.add_trace(go.Scatter(x=pp, y=pp / 9 + 2 * (1 - (2 / 3) ** (pp / 3)), mode='lines', name='She–Lévêque',
                                 line=dict(color='#1f77b4', dash='dot')))
        lab_style(fig, height=380, xtitle="Order p", ytitle="ζ<sub>p</sub> / ζ<sub>3</sub>")
        fig.update_xaxes(range=[0, 6.5])
        show_figure(auto_legend(fig, width=700), "zeta", scope=f"{key}/{col}", alone=True)
    with g2:
        st.dataframe(pd.DataFrame({'p': orders, 'ζ_p (fit)': [f"{z:.3f} ± {e:.3f}" for z, e in zip(zs, es)],
                                   'ζ_p / ζ_3': [f"{z:.3f}" for z in zs_n], 'K41 p/3': [f"{p / 3:.3f}" for p in orders]}),
                     hide_index=True, width="stretch", height=35 * 7 + 3)
    show_notes(f"S_p(τ) = ⟨|δx(τ)|^p⟩ with δx the {'vector increment magnitude' if col == 'Vector' else 'increment'}, "
                   f"on a uniform {dt:.3g} s grid that skips data gaps. K(τ) = ⟨δx_i⁴⟩/⟨δx_i²⟩², per component"
                   f"{' and averaged' if col == 'Vector' else ''}; Gaussian 3, growth towards small τ is the signature "
                   "of intermittency. ζ_p are normalized by ζ_3 to compare with K41 (p/3) and She and Lévêque (1994). "
                   f"With {n:,} samples, orders above about p = {p_max} are not converged (Dudok de Wit 2004) and "
                   "drawn faded.")
