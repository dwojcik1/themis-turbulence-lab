"""
Wavelet Spectrogram.
"""

import re

import numpy as np
import streamlit as st

from session.plasma import known_plasma, plasma_params
from ui.controls import compute_plasma_button, control_row, number_box, options_button, pick_dataset, pick_variable
from ui.datasets import (column_symbol, dataset_info, dataset_line, interval_title, is_magnitude, is_position,
                         line_datasets, probe_name, psd_unit, title_span, var_label, variable_order,
                         vector_components)
from ui.drawing import on_uniform_grid, subsampled
from ui.plot_state import details_area, show_figure, show_notes, widget_key


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _wavelet(values: np.ndarray, dt: float, f_lo: float, f_hi: float, n_freq: int):
    from physics import morlet_cwt_power, cone_of_influence
    freqs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_freq)
    return freqs, morlet_cwt_power(values, dt, freqs), cone_of_influence(len(values), dt)


def _wavelet_input(df, cols, max_samples: int = 1 << 16):
    """(times, values, dt, block) on a uniform grid, averaged in blocks so that at most max_samples remain."""
    import warnings
    import pandas as pd
    _, grid, dt = on_uniform_grid(df, cols)
    factor = int(np.ceil(len(grid) / max_samples))
    if factor > 1:
        n = len(grid) // factor * factor
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            values = np.nanmean(grid[:n].reshape(-1, factor, len(cols)), axis=1)
    else:
        values = grid
    t0 = df.index.values[0].astype('datetime64[ns]').astype('int64')
    times = pd.to_datetime(t0 + (np.arange(len(values)) * factor + (factor - 1) / 2) * dt * 1e9)
    return times, np.ascontiguousarray(values, dtype=np.float64), float(dt * factor), factor


def _in_long_gap(missing: np.ndarray, longest: int = 3) -> np.ndarray:
    """Samples in runs of more than longest missing ones. Shorter runs are interpolated, as where the data rate is
    lower for a part of the interval."""
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False].astype(np.int8)))
    out = np.zeros(len(missing), dtype=bool)
    for a, b in zip(edges[::2], edges[1::2]):
        out[a:b] = b - a > longest
    return out


def _wavelet_marks(info) -> list:
    """[(label, frequency)] of f_ci, f_LH, f_ce/2 and f_ce once the plasma parameters are known."""
    plasma = plasma_params(info)
    if not plasma:
        return []
    prm = plasma[1]
    f_ce = prm['Electron gyrofrequency f_ce'][0]
    return [('f<sub>ci</sub>', prm['Ion gyrofrequency f_ci'][0]),
            ('f<sub>LH</sub>', prm['Lower hybrid frequency f_LH'][0]), ('f<sub>ce</sub>/2', f_ce / 2),
            ('f<sub>ce</sub>', f_ce)]


def _marks_text(marks: list, f_lo: float, f_hi: float) -> str:
    """Values of the marked frequencies, and which of them lie outside the plot."""
    plain = lambda lbl: re.sub(r'<sub>(.*?)</sub>', r'_\1', lbl)
    inside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if f_lo <= f <= f_hi]
    outside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if not f_lo <= f <= f_hi]
    return " ".join(x for x in (f"Marked: {', '.join(inside)}." if inside else "",
                                f"Outside the frequency range shown: {', '.join(outside)}." if outside else "") if x)


def render_wavelet_analysis(datasets: dict, info: dict, subsample_pts: int):
    from plots import wavelet_figure, COMPONENT_COLORS
    lines = {k: v for k, v in line_datasets(datasets).items() if not is_position(v)}
    if not lines:
        st.info("The wavelet spectrogram needs a time series, such as B, E or V. Load one on the Load Data page.")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    bar = control_row()
    key = pick_dataset(bar, keys, "wav_dataset")
    df = lines[key]
    info = dataset_info(df, info)
    comps = vector_components(df)
    col = pick_variable(bar, df, "wav_col", variable_order(df, "Trace"), len(keys))
    cols = comps if col == "Trace" else [col]
    times, values, dt, factor = _wavelet_input(df, cols)
    duration = len(values) * dt
    f_nyq = 0.5 / dt
    if len(values) < 32:
        st.error(f"Only {len(values)} samples: the wavelet transform needs at least 32. Load a longer interval or a "
                 "higher data rate.")
        return
    f_lo = number_box(bar, "Lowest", widget_key(f"wav_flo_{key}"), 1 / duration, f_nyq, 4 / duration, "Hz", 130)
    f_hi = number_box(bar, "Highest", widget_key(f"wav_fhi_{key}"), 1 / duration, f_nyq, f_nyq * 0.8, "Hz", 130)
    with options_button(bar):
        with_series = st.checkbox("Time Series Above", value=True, key=widget_key("wav_series"))
        mark = st.checkbox("Mark $f_{ci}$, $f_{LH}$, $f_{ce}$", value=True, key=widget_key("wav_mark"))
        normalize = st.checkbox("Relative to Mean", key=widget_key("wav_norm"),
                                help="Divide each frequency by its time average, so short wave bursts stand out")
        n_freq = st.number_input("Number of Frequencies", 30, 160, 80, 10, key=widget_key("wav_nf"))
    if f_hi <= f_lo:
        st.error("The highest frequency must be above the lowest. Change Lowest or Highest.")
        return
    with st.spinner("Computing the wavelet transform"):
        freqs, power, coi = _wavelet(values, dt, float(f_lo), float(f_hi), int(n_freq))
    gap = _in_long_gap(~np.all(np.isfinite(values), axis=1))
    if gap.any():
        power = power.copy()
        power[:, gap] = np.nan
    if mark:
        known_plasma(info)
    marks = _wavelet_marks(info) if mark else []
    if mark and not marks and info['trange']:
        st.caption("Frequencies f_ci, f_LH and f_ce need the plasma parameters of this interval.")
        compute_plasma_button(info, "pp_compute_wav")
    plot_df = subsampled(key, df, min(subsample_pts, 20_000))
    series_cols = [c for c in df.columns if c in cols or is_magnitude(df, c)]
    series = [(column_symbol(df, c), plot_df[c],
               '#000000' if is_magnitude(df, c) else COMPONENT_COLORS[i % 3])
              for i, c in enumerate(series_cols)]
    probe = probe_name(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not is_magnitude(df, col) else ''
    fig = wavelet_figure(times, freqs, power, coi, series=series if with_series else None,
                         series_label=f"{df.attrs.get('label', key)} {coord}".strip(), unit=df.attrs.get('unit', ''),
                         psd_units=psd_unit(df.attrs.get('unit', '')), marks=marks, normalize=normalize,
                         title=interval_title(probe, f"{df.attrs.get('instrument', key)} {var_label(df, col)}",
                                              coord, title_span(df)))
    show_figure(fig, "wavelet", scope=f"{key}/{col}{'/relative' if normalize else ''}", frame=df)
    with details_area():
        st.caption(" ".join(x for x in (_marks_text(marks, float(f_lo), float(f_hi)) if marks else "",
                                        dataset_line(key, df, info)) if x))
        show_notes(f"Morlet wavelet (ω₀ = 6, Torrence and Compo 1998), {len(freqs)} log-spaced frequencies. Power is "
                   "scaled to a one-sided PSD (2Δt|W|²), comparable with the Welch spectrum. Pale area: cone of "
                   "influence; data gaps are left blank."
                   + (f" Data averaged in blocks of {factor} samples to {1 / dt:.4g} samples/s before the transform."
                      if factor > 1 else ""))
