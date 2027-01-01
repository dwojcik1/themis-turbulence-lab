"""
PDF and Moments.
"""

import numpy as np
import streamlit as st

from errors import DataError
from ui.controls import clamp_state, control_row, options_button, pick_dataset, pick_variable
from ui.datasets import (cadence_of, column_symbol, interval_statistics, interval_title, line_datasets, probe_name,
                         title_span, valid_datasets, variable_order, vector_components)
from ui.drawing import on_uniform_grid
from ui.messages import show_problem
from ui.plot_state import details_area, show_figure, show_notes, widget_key


def _turbulence_intensity(df, col, s: dict) -> list:
    """Ti = 100 σ/|⟨x⟩| (Fuchs et al. 2022) for the variable, and for the vector when there is one."""
    mean, std = s['mean'], s['std']
    rows = [(f"Turbulence intensity Ti of {column_symbol(df, col)}",
             f"{100 * std / abs(mean):.3g} %" if mean and abs(mean) > 0.2 * std else "undefined: mean close to zero")]
    comps = vector_components(df)
    if df.attrs.get('kind') == 'vector' and len(comps) >= 3:
        v = df[comps[:3]].to_numpy(dtype=np.float64)
        v = v[np.all(np.isfinite(v), axis=1)]
        if len(v) > 3:
            b0 = float(np.linalg.norm(v.mean(axis=0)))
            db = float(np.sqrt(np.sum(v.var(axis=0, ddof=1))))
            rows.append((f"Ti of the vector {df.attrs.get('label') or ''} (all components)",
                         f"{100 * db / b0:.3g} %" if b0 > 0.2 * db else "undefined: mean field close to zero"))
    return rows


def _stats_html(s: dict, unit: str, extra=None) -> str:
    u = f" {unit}" if unit else ""
    g = lambda v: f"{v:.4g}"
    groups = [("Location", [("Mean", g(s['mean']) + u), ("Median", g(s['median']) + u)]),
              ("Spread", [("Standard deviation σ", g(s['std']) + u), ("RMS", g(s['rms']) + u),
                          ("Interquartile range", g(s['iqr']) + u), ("Robust σ (1.4826 MAD)", g(s['mad']) + u)])]
    if extra:
        groups.append(("Turbulence intensity", extra))
    groups += [
        ("Shape", [("Skewness", f"{s['skewness']:.3f} ± {s['skew_err']:.2f}"),
                   ("Flatness (kurtosis)", f"{s['flatness']:.3f} ± {s['flat_err']:.2f}"),
                   ("Excess kurtosis", f"{s['flatness'] - 3:.3f}")]),
        ("Range", [("Minimum", g(s['min']) + u), ("1st / 99th percentile", f"{g(s['p1'])} / {g(s['p99'])}"),
                   ("5th / 95th percentile", f"{g(s['p5'])} / {g(s['p95'])}"), ("Maximum", g(s['max']) + u)]),
        ("Sampling", [("Samples", f"{s['n']:,}"), ("Missing (NaN)", f"{s['n_nan']:,}"),
                      ("Correlation time τ_c", f"{s['tau_c']:.3g} s" if np.isfinite(s['tau_c']) else "longer than the interval"),
                      ("Independent samples T/τ_c", f"{s['n_eff']:.0f}" if np.isfinite(s['n_eff']) else "< 1"),
                      ("Standard error of the mean", g(s['sem']) + u if np.isfinite(s['sem']) else "n/a")]),
    ]
    body = "".join(f"<tr class='grp'><td colspan='2'>{title}</td></tr>"
                   + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows) for title, rows in groups)
    return f"<table class='lab-stats'>{body}</table>"


def render_pdf_analysis(datasets: dict, info: dict, subsample_pts: int):
    import plotly.graph_objects as go
    from physics import KERNELS, histogram, kde_binned
    from plots import lab_style, auto_legend
    lines = line_datasets(datasets) or valid_datasets(datasets)
    keys = list(lines)
    bar = control_row()
    key = pick_dataset(bar, keys, "pdf_dataset")
    df = lines[key]
    col = pick_variable(bar, df, "pdf_col", variable_order(df), len(keys))
    quantity = bar.segmented_control("Quantity", ["Values", "Increments"], default="Values", key=widget_key("pdf_quantity"),
                                     required=True, help="Increments δx(τ) = x(t + τ) − x(t); their PDFs grow heavy "
                                                         "tails at small τ in intermittent turbulence.")
    dt = cadence_of(df)
    unit = df.attrs.get('unit', '')
    name = column_symbol(df, col)
    if quantity == "Increments":
        raw = on_uniform_grid(df, [col])[1][:, 0]
        max_lag = max(2, min(len(raw) // 10, 5000))
        clamp_state(widget_key("pdf_lag"), 1, max_lag)
        lag = bar.slider("Lag τ [samples]", 1, max_lag, 1, key=widget_key("pdf_lag"), width=220)
        x = raw[lag:] - raw[:-lag]
        name = f"δ{name}(τ = {lag * dt:.3g} s)"
    else:
        x = df[col].to_numpy(dtype=np.float64)
    finite = x[np.isfinite(x)]
    if len(finite) < 10:
        st.error(f"Too few valid samples ({len(finite)}): a PDF needs at least 10. Load a longer interval or a higher data rate.")
        return
    plot_type = bar.segmented_control("Estimate", ["Histogram", "Kernel", "Both"], default="Histogram",
                                      key=widget_key("pdf_type"), required=True)
    kernel, bw = 'gaussian', 1.0
    with options_button(bar):
        bins = st.slider("Bins", 20, 300, 80, key=widget_key("pdf_bins"))
        if plot_type != "Histogram":
            kernel = st.selectbox("Kernel", list(KERNELS), key=widget_key("pdf_kernel"), format_func=KERNELS.get,
                                  help="Shape of the small bump that stands for each sample. All kernels have the same "
                                       "width (standard deviation h), so the choice changes little.")
            bw = st.select_slider("Bandwidth ×", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], value=1.0, key=widget_key("pdf_bw"),
                                  help="Multiplies the bandwidth h of Silverman's rule of thumb. Larger is smoother.")
        logy = st.checkbox("Log Y", value=True, key=widget_key("pdf_logy"))
        gauss = st.checkbox("Gaussian", value=True, key=widget_key("pdf_gauss"), help="Gaussian with the same mean and σ")
        standard = st.checkbox("Standardize", key=widget_key("pdf_std"), help="Plot (x − mean)/σ, so shapes can be compared")
    mu, sd = float(np.mean(finite)), float(np.std(finite))
    xs = (finite - mu) / sd if standard and sd > 0 else finite
    fig = go.Figure()
    if plot_type in ("Histogram", "Both"):
        centers, density, width = histogram(xs, bins)
        fig.add_trace(go.Bar(x=centers, y=np.where(density > 0, density, np.nan), name='Histogram', width=width or None,
                             marker_color='#1f77b4', opacity=0.55 if plot_type == "Both" else 0.85))
    if plot_type != "Histogram":
        gx, gy, hw = kde_binned(xs, kernel, bw)
        fig.add_trace(go.Scatter(x=gx, y=np.where(gy > 0, gy, np.nan), mode='lines',
                                 name=f"{KERNELS[kernel]} kernel, h = {hw:.3g}", line=dict(color='#d62728', width=2.2)))
    if gauss:
        m0, s0 = (0.0, 1.0) if standard else (mu, sd)
        gx = np.linspace(xs.min(), xs.max(), 400)
        fig.add_trace(go.Scatter(x=gx, y=np.exp(-0.5 * ((gx - m0) / s0) ** 2) / (s0 * np.sqrt(2 * np.pi)),
                                 mode='lines', name='Gaussian', line=dict(color='black', width=1.5, dash='dash')))
    lab_style(fig, height=520, xtitle=f"({name} − mean) / σ" if standard else name + (f" [{unit}]" if unit else ""),
              ytitle="Probability density", logy=logy,
              title=interval_title(probe_name(df, info), df.attrs.get('instrument', key), df.attrs.get('coord', ''), title_span(df)))
    if logy:
        h_floor = 1.0 / (len(xs) * (np.ptp(xs) / bins or 1.0))
        top = max(np.nanmax(np.asarray(t.y, dtype=float)) for t in fig.data if t.y is not None)
        fig.update_yaxes(dtick=None, range=[np.log10(h_floor / 2), np.log10(top * 2)])
    fig.update_layout(bargap=0, hovermode='x unified')
    show_figure(auto_legend(fig, width=520), "pdf", scope=f"{key}/{col}/{quantity}{'/standardized' if standard else ''}",
                label=name)
    with details_area():
        try:
            s = interval_statistics(np.ascontiguousarray(x), dt)
            extra = _turbulence_intensity(df, col, s) if quantity == "Values" else None
            st.markdown(_stats_html(s, unit, extra), unsafe_allow_html=True)
            show_notes("Gaussian: skewness 0, flatness 3. Uncertainties of skewness and flatness are √(6/N) and "
                       "√(24/N) with N = T/τ_c, the number of independent samples. τ_c is where the "
                       "autocorrelation falls to 1/e."
                       + (" Turbulence intensity Ti = 100 σ/|⟨x⟩| (Fuchs et al. 2022, Phys. Fluids 34, 101801)."
                          if extra else ""))
        except DataError as e:
            show_problem("The statistics were not computed", e)
