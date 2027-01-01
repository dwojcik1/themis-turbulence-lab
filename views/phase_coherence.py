"""
Phase Coherence.
"""

import numpy as np
import streamlit as st

from session.timing import timed
from ui.controls import control_row, lag_range, number_box, options_button, pick_dataset
from ui.datasets import (button_name, col_name, column_symbol, dataset_line, is_magnitude, is_position,
                         line_datasets, variable_order, vector_components)
from ui.drawing import on_uniform_grid
from ui.plot_state import details_area, plot_suffix, show_figure, show_notes, widget_key

_TRENDS = {'Cubic': 3, 'Linear': 1, 'None': None}
PHASE_MAX_SAMPLES, PHASE_LAGS = 1 << 20, 30


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _phase_coherence(x: np.ndarray, max_lag: int, n_copies: int, order):
    """Index and increment kurtosis of one variable (cached, so adding a variable computes only that one)."""
    from physics import phase_coherence, close_series, structure_functions, log_lags
    lags = log_lags(len(x), max_lag, PHASE_LAGS)
    return lags, phase_coherence(x, lags, n_copies, order), structure_functions(close_series(x, order), lags, (1,))['K']


def render_phase_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import log_lags, longest_block
    from plots import lab_style, auto_legend, gaussian_line, COMPONENT_COLORS
    lines = {k: v for k, v in line_datasets(datasets).items() if not is_position(v)}
    if not lines:
        st.info("Phase coherence needs a time series, such as B, E, V, density or temperature. Load one on the Load Data page.")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    bar = control_row()
    key = pick_dataset(bar, keys, "phase_dataset")
    df = lines[key]
    order = variable_order(df)
    cols = bar.pills("Variables", order, selection_mode="multi", default=order, key=widget_key(f"phase_cols_{key}"),
                     format_func=lambda c: button_name(df, c))
    cols = [c for c in df.columns if c in cols]
    if not cols:
        st.caption("Pick at least one variable")
        return
    grid_t, grid, dt = on_uniform_grid(df, list(df.columns))
    grid = grid[:, [list(df.columns).index(c) for c in cols]]
    block, i0, i1 = longest_block(grid)
    if len(block) < 256:
        st.error(f"Only {len(block)} samples in a row without a gap: the phases need at least 256. Load a longer "
                 "interval or a higher data rate.")
        return
    if len(block) < 0.98 * len(grid):
        st.warning(f"Phases need data without gaps, so only the longest unbroken stretch is used: "
                   f"{grid_t[i0]:%Y-%m-%d %H:%M:%S} to {grid_t[i1 - 1]:%H:%M:%S}, "
                   f"{100 * len(block) / len(grid):.0f} % of the interval.")
    factor = int(np.ceil(len(block) / PHASE_MAX_SAMPLES))
    if factor > 1:
        block = block[:len(block) // factor * factor].reshape(-1, factor, block.shape[1]).mean(axis=1)
        dt *= factor
    n = len(block)

    max_s = number_box(bar, "Largest Lag", widget_key(f"phase_max_{key}"), 10 * dt, n * dt / 4, n * dt / 10, "s", 140)
    max_lag = max(2, int(max_s / dt))
    tau = log_lags(n, max_lag, PHASE_LAGS) * dt
    rng = lag_range(bar, "Average", f"phase_mean_{key}", tau, (tau[0], tau[-1]),
                    help="Lags averaged in the table, shaded in the plot. They start with every lag; set them to the "
                         "range you study.")
    with options_button(bar):
        trend = st.segmented_control("Remove Trend", list(_TRENDS), default="Cubic", key=widget_key("phase_trend"), required=True,
                                     help="Polynomial subtracted before the phases are computed. A slow change across "
                                          "the interval is itself a coherent structure and raises the index. Cubic as "
                                          "in Chian and Miranda (2009).")
        copies = st.number_input("Random-Phase Copies", 20, 500, 100, 10, key=widget_key("phase_copies"),
                                 help="Copies of the signal with the same spectrum and random phases. More copies give "
                                      "a smoother index and take longer.")
    results = {}
    with st.spinner("Computing the random-phase copies"), \
            timed("Phase coherence", st.session_state.get("perf_telemetry", False)):
        for j, c in enumerate(cols):
            if np.ptp(block[:, j]) > 0:
                results[c] = _phase_coherence(np.ascontiguousarray(block[:, j]), max_lag, int(copies), _TRENDS[trend])
    if not results:
        st.error("The chosen variables have the same value in every sample, so they have no phases to compare. Choose others.")
        return
    names, plain = {c: column_symbol(df, c) for c in results}, {c: col_name(c) for c in results}
    comps = vector_components(df)
    scalar_colors = ['#000000', '#d62728', '#1f77b4', '#2ca02c']
    colors = {c: '#000000' if is_magnitude(df, c) else COMPONENT_COLORS[comps.index(c) % 3] if c in comps
              else scalar_colors[i % 4] for i, c in enumerate(results)}

    sel = (tau >= rng[0] * 0.98) & (tau <= rng[1] * 1.02)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
    fig = go.Figure()
    fig.add_vrect(x0=rng[0], x1=rng[1], fillcolor="rgba(53,102,214,0.10)", line_width=0, layer='below')
    lo = np.min([r['lo'] for _, r, _ in results.values()], axis=0)
    hi = np.max([r['hi'] for _, r, _ in results.values()], axis=0)
    ok = np.isfinite(lo) & np.isfinite(hi)
    fig.add_trace(go.Scatter(x=np.r_[tau[ok], tau[ok][::-1]], y=np.r_[hi[ok], lo[ok][::-1]], fill='toself',
                             fillcolor='rgba(120,120,120,0.28)', line=dict(width=0), mode='lines',
                             name='Random', hoverinfo='skip'))
    for c, (_, r, _) in results.items():
        fig.add_trace(go.Scatter(x=tau, y=r['C'], mode='lines+markers', name=names[c],
                                 line=dict(color=colors[c], width=1.8), marker=dict(size=4)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Phase coherence index C<sub>φ</sub>", logx=True)
    shown = np.concatenate([r['C'] for _, r, _ in results.values()] + [lo, hi])
    shown = shown[np.isfinite(shown)]
    fig.update_yaxes(range=[min(-0.1, shown.min() - 0.05), max(1.05, shown.max() + 0.05)] if len(shown) else [-0.1, 1.05])
    show_figure(auto_legend(fig, width=370), "phase", scope=f"{key}/index", column=(0, 2), label=key)
    fig = go.Figure()
    for c, (_, _, k) in results.items():
        fig.add_trace(go.Scatter(x=tau, y=k, mode='lines+markers', name=names[c],
                                 line=dict(color=colors[c], width=1.8), marker=dict(size=4)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Increment kurtosis K(τ)", logx=True, logy=True)
    gaussian_line(fig)
    show_figure(auto_legend(fig, width=370), "phase_k", scope=f"{key}/kurtosis", column=(1, 2), label=key)

    with details_area():
        rows = []
        for c, (_, r, _) in results.items():
            good = sel & np.isfinite(r['C'])
            if not good.any():
                rows.append({'Variable': plain[c], 'Mean C': "not determined", 'Largest C': "–", 'At τ [s]': "–",
                             'Lags Above Random': "–"})
                continue
            best = np.nonzero(good)[0][int(np.argmax(r['C'][good]))]
            rows.append({'Variable': plain[c], 'Mean C': f"{r['C'][good].mean():.3f}",
                         'Largest C': f"{r['C'][best]:.3f} ± {r['err'][best]:.3f}", 'At τ [s]': f"{tau[best]:.3g}",
                         'Lags Above Random': f"{int(np.sum(r['C'][good] > r['hi'][good]))} of {int(good.sum())}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if any(np.isnan(r['C']).any() for _, r, _ in results.values()):
            st.caption("Lags where the index cannot be determined (its uncertainty is above 0.25) are left out: load a "
                       "longer interval to reach them.")
        show_notes(
            "C_φ(τ) = (S_PRS − S_ORG)/(S_PRS − S_PCS) with S(τ) = ⟨|x(t + τ) − x(t)|⟩ (Hada et al. 2003; Koga et al. 2007; "
            "Chian and Miranda 2009). ORG is the signal, PRS the mean of copies with the same power spectrum and random "
            "phases, PCS the copy with all phases equal. 0: random phases; 1: fully aligned phases, that is coherent "
            "structures. At the largest τ it can leave this range and says little. Gray: where 95 % of the random-phase copies fall; ± is their standard deviation. If the kurtosis "
            "and C_φ rise together towards small τ, the intermittency comes from coherent structures. Noise has random "
            "phases, so C_φ drops where the instrument noise takes over.")
        st.caption(f"{dataset_line(key, df, info)}{f', {coord}' if coord else ''}. {n:,} samples analyzed"
                   + (f", averaged in blocks of {factor} to {1 / dt:.4g} samples/s" if factor > 1 else "")
                   + ". Fourier phases assume a periodic signal, and a jump between its ends would count as a coherent "
                     "structure. Whatever trend is chosen, the ends are therefore trimmed by at most 2 % to a common level "
                     "and the line joining them is subtracted. The random phases start from a fixed seed, so a repeat gives the same result.")
        table = {'tau_s': tau}
        for c, (_, r, k) in results.items():
            table.update({f"C_{c}": r['C'], f"C_{c}_random_2.5%": r['lo'], f"C_{c}_random_97.5%": r['hi'], f"K_{c}": k})
        st.download_button("Download Phase Coherence (CSV)", pd.DataFrame(table).to_csv(index=False),
                           "themis_phase_coherence.csv", "text/csv", on_click="ignore", key=f"phase_csv{plot_suffix()}")
