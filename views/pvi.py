"""
Partial Variance of Increments (PVI).
"""

import numpy as np
import streamlit as st

import figure_settings
from ui.controls import clamp_state, control_row, number_box, pick_dataset
from ui.datasets import (cadence_of, dataset_line, interval_title, is_position, line_datasets, probe_name,
                         title_span, vector_components)
from ui.drawing import on_uniform_grid, subsample
from ui.plot_state import details_area, plot_suffix, show_figure, widget_key
from ui.text import table_html


def render_pvi_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import pvi_series, pvi_events, structure_functions
    from plots import lab_style
    vec = {k: v for k, v in line_datasets(datasets).items() if len(vector_components(v)) == 3 and not is_position(v)}
    if not vec:
        st.info("PVI needs a vector with three components, such as B, E or V. Load one on the Load Data page.")
        return
    keys = sorted(vec, key=lambda k: (vec[k].attrs.get('label') != 'B', k))
    bar = control_row()
    key = pick_dataset(bar, keys, "pvi_dataset")
    df = vec[key]
    dt = cadence_of(df)
    comps = vector_components(df)
    max_lag = max(2, min(len(df) // 10, int(round(10.0 / dt)) if dt > 0 else 100))
    clamp_state(widget_key("pvi_lag"), 1, max_lag)
    lag = figure_settings.with_limits(bar, f"1 to {max_lag} samples of {dt:.3g} s", widget_key("pvi_lag"), 150).number_input(
        "Lag τ [samples]", 1, max_lag, 1, key=widget_key("pvi_lag"))
    threshold = figure_settings.with_limits(bar, "0.5 to 20", widget_key("pvi_theta"), 140).number_input(
        "Threshold θ", 0.5, 20.0, 3.0, 0.5, key=widget_key("pvi_theta"))
    avg = bar.segmented_control("Average Over", ["Whole Interval", "Moving Window"], default="Whole Interval",
                                key=widget_key("pvi_avg"), required=True)
    window = None
    if avg == "Moving Window":
        win_s = number_box(bar, "Window", widget_key("pvi_win"), 50 * dt, max(50 * dt, len(df) * dt),
                           max(50 * dt, len(df) * dt / 10), "s", 130, help="Should span many correlation times (Greco et al. 2018)")
        window = int(win_s / dt)
    grid_t, vals, dt = on_uniform_grid(df, comps)
    pvi, rms = pvi_series(vals, int(lag), window)
    if not len(pvi):
        st.error("The data are shorter than this lag. Choose a smaller lag or load a longer interval.")
        return
    t_mid = grid_t[:-lag] + pd.Timedelta(seconds=lag * dt / 2)
    events, n_events = pvi_events(pvi, t_mid.values, threshold, dt)
    unit = df.attrs.get('unit', '')
    label = df.attrs.get('label', 'B')
    plot = subsample(pd.DataFrame({'pvi': pvi}, index=t_mid), subsample_pts)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=plot.index, y=plot['pvi'].to_numpy(), mode='lines', name='PVI',
                               line=dict(color='black', width=1.1), hovertemplate='PVI %{y:.2f}<extra></extra>'))
    for th, c in ((threshold, '#d62728'),) + (((6.0, '#ff7f0e'),) if threshold < 6 else ()):
        fig.add_hline(y=th, line=dict(color=c, dash='dash', width=1.2), annotation_text=f"{th:g}",
                      annotation_position="top left", annotation_font=dict(color=c))
    lab_style(fig, height=430, xtitle="Epoch [UTC]", ytitle=f"PVI ({label}, τ = {lag * dt:.3g} s)",
              title=interval_title(probe_name(df, info), f"PVI of {df.attrs.get('instrument', key)}", df.attrs.get('coord', ''), title_span(df)))
    fig.update_layout(showlegend=False, hovermode='x')
    show_figure(fig, "pvi", scope=key, frame=df)
    with details_area():
        flat = structure_functions(vals, np.array([int(lag)]), orders=(2,))['K'][0]
        c1, c2 = st.columns(2, gap="large")
        c1.markdown(table_html([
            ("Maximum PVI", f"{np.nanmax(pvi):.2f}"), (f"Events above θ = {threshold:g}", f"{n_events:,}"),
            (f"Time above θ = {threshold:g}", f"{100 * np.mean(pvi[np.isfinite(pvi)] > threshold):.2f} %"),
            ("Increment flatness K(τ)", f"{flat:.2f}"), ("RMS increment", f"{rms:.3g} {unit}"),
            ("Lag τ", f"{lag} sample{'s' if lag != 1 else ''}, {lag * dt:.4g} s")]), unsafe_allow_html=True)
        c2.caption("An event is a run of consecutive samples above the threshold. For Gaussian vector increments PVI² "
                   "follows χ²₃/3, so PVI > 3 would occur in only about 0.0006 % of samples. K(τ) = ⟨ΔB_i⁴⟩/⟨ΔB_i²⟩², "
                   f"averaged over the components, is 3 for Gaussian increments. {dataset_line(key, df, info)}")
        if events:
            st.markdown("## Strongest Events")
            st.dataframe(pd.DataFrame({
                'Peak time (UTC)': pd.to_datetime([e['time'] for e in events]).strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3],
                'Peak PVI': [f"{e['peak']:.2f}" for e in events],
                'Duration above θ [s]': [f"{e['duration']:.3g}" for e in events]}),
                hide_index=True, width="stretch", height=min(36 * (len(events) + 1) + 4, 330))
        with st.expander("Definition", type="compact", key=f"quiet_pvi{plot_suffix()}"):
            st.markdown(r"""
For a vector field $\mathbf{B}$ sampled at times $t$, with lag $\tau$ (Greco et al. 2008, 2018):

$$\mathrm{PVI}(t,\tau) = \frac{|\Delta\mathbf{B}(t,\tau)|}{\sqrt{\langle|\Delta\mathbf{B}(t,\tau)|^2\rangle}}, \qquad \Delta\mathbf{B}(t,\tau) = \mathbf{B}(t+\tau) - \mathbf{B}(t)$$

The angle brackets average over the whole interval or over a moving window. PVI > 3 marks non-Gaussian structures,
PVI > 6 is typical of current sheets and reconnection sites (Servidio et al. 2011). Each value is placed at the
center of its increment.
""")
