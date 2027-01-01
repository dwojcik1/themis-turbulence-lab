"""
Power Spectral Density, with the spectral ranges and the anisotropy of B.
"""

from dataclasses import replace

import numpy as np
import streamlit as st

from errors import DataError
from physics import compute_psd_welch
from session.plasma import known_plasma
from session.timing import timed
from ui.controls import compute_plasma_button, control_row, number_box, options_button, pick_dataset, pick_variable
from ui.datasets import (dataset_info, dataset_line, interval_title, is_magnitude, is_position, probe_name, psd_unit,
                         title_span, valid_datasets, var_label, variable_order, vector_components)
from ui.messages import show_problem
from ui.plot_pages import beside_figure
from ui.plot_state import current, details_area, plot_suffix, show_figure, show_notes, widget_key
from ui.text import table_html


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def cached_psd(data, times):
    return compute_psd_welch(data, times)


_SCALE_MARKS = [('Ion gyrofrequency f_ci', 'f<sub>ci</sub>'), ('Taylor frequency of ρ_i', 'ρ<sub>i</sub>'),
                ('Taylor frequency of d_i', 'd<sub>i</sub>'), ('Lower hybrid frequency f_LH', 'f<sub>LH</sub>'),
                ('Taylor frequency of d_e', 'd<sub>e</sub>'), ('Taylor frequency of ρ_e', 'ρ<sub>e</sub>')]


def _psd_of(df, col):
    t = df.index.values.astype('datetime64[ns]')
    total = None
    for c in (vector_components(df) if col == "Trace" else [col]):
        r = cached_psd(df[c].values, t)
        total = r if total is None else replace(total, power=total.power + r.power)
    return total


_RANGE_RULES = (
    "Ranges are named from where they sit, not from their slope. Energy-containing scales lie below 1/2πτ_c (τ_c, the "
    "correlation time) and MHD scales between it and the ion break. In a flow faster than 2 V_A the break is "
    "expected at the Taylor-shifted frequency of the larger of ρ_i and d_i (Chen et al. 2014). In slower flows, as in "
    "the magnetotail, Taylor's hypothesis fails and the break is seen near the proton gyrofrequency f_ci (Kozak et "
    "al. 2018). Above it are the sub-ion scales (Alexandrova et al. 2009) and, beyond the Taylor-shifted ρ_e, "
    "the electron scales, which only burst data reach. A short range around the ion break is the ion transition "
    "(Sahraoui et al. 2010). The name MHD scales is used instead of inertial range because a −5/3 range is often "
    "missing in the magnetosheath (Huang et al. 2017; Rakhmanova et al. 2024).")


# Slopes to look for: name -> index
_SLOPES = {"−1, energy-containing": -1.0, "−3/2, Iroshnikov–Kraichnan": -1.5, "−5/3, Kolmogorov": -5 / 3,
           "−2, along the field": -2.0, "−7/3, kinetic Alfvén waves": -7 / 3,
           "−8/3, intermittent kinetic Alfvén waves": -8 / 3, "Other": None}


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def _clean_spectrum(f: np.ndarray, p: np.ndarray):
    from physics import without_lines
    return without_lines(f, p)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _corr_freq_cached(values: np.ndarray, dt: float):
    from physics import correlation_time
    tau = correlation_time(values, dt)
    return 1.0 / (2 * np.pi * tau) if np.isfinite(tau) and tau > 0 else None


def _corr_freq(df, col):
    x = df[vector_components(df) if col == "Trace" else [col]].to_numpy(dtype=np.float64)
    step = len(x) // 200_000 if len(x) > 400_000 else 1
    x = x[::step]
    dt = float(np.median(np.diff(df.index.values[::step]).astype('timedelta64[ns]').astype(np.int64))) / 1e9
    return _corr_freq_cached(x, dt) if dt > 0 else None


def _manual_ranges(place, f, p, lo: float, hi: float, name: str) -> list:
    """Ranges typed by the user: a column with two boxes for each. They start with the automatic ranges."""
    from physics import spectral_breaks
    limits = float(f[0]), float(f[-1])
    found = spectral_breaks(f, p, max_ranges=3, f_lo=lo, f_hi=hi)
    n = place.selectbox("Number of Ranges", [1, 2, 3, 4, 5], index=max(0, len(found) - 1), key=widget_key(f"psd_n_{name}"), width=160)
    start = spectral_breaks(f, p, max_ranges=int(n), min_slope_change=0.0, f_lo=lo, f_hi=hi)
    if len(start) != n:              # not that many ranges in this spectrum: equal parts
        edges = np.geomspace(lo, hi, n + 1)
        start = list(zip(edges[:-1], edges[1:]))
    row, out = control_row("ranges"), []
    for i, (a, b) in enumerate(start):
        column = row.container(width=170)
        a = number_box(column, f"Range {i + 1} from", widget_key(f"psd_{n}_{i}a_{name}"), *limits, a, "Hz", 170)
        b = number_box(column, f"Range {i + 1} to", widget_key(f"psd_{n}_{i}b_{name}"), *limits, b, "Hz", 170)
        if a < b:
            out.append((a, b))
        else:
            st.error(f"Range {i + 1}: the first frequency must be below the second. This range is left out until then.")
    return sorted(out)


def render_psd_analysis(datasets: dict, info: dict, subsample_pts: int):
    from physics import spectral_breaks, fit_range, fit_limits, noise_spectrum, name_range, find_target_alpha_range, \
        ion_break_frequency
    from plots import psd_ranges_plot
    valid = valid_datasets(datasets)
    keys = sorted(valid, key=lambda k: (valid[k].attrs.get('label') not in ('B', 'E'), is_position(valid[k])))
    bar = control_row()
    key = pick_dataset(bar, keys, "psd_dataset")
    df = valid[key]
    info = dataset_info(df, info)
    col = pick_variable(bar, df, "psd_col", variable_order(df, "Trace"), len(keys))
    try:
        with timed("PSD", st.session_state.get("perf_telemetry", False)):
            psd = _psd_of(df, col)
    except DataError as e:
        show_problem("There is no spectrum of this variable", e)
        return
    f, p = psd.frequencies, psd.power
    ok = (f > 0) & np.isfinite(p) & (p > 0)
    f, p = f[ok], p[ok]
    if len(f) < 10:
        st.error("Too few frequencies for a spectrum. Load a longer interval or a higher data rate.")
        return
    instrument = df.attrs.get('instrument', '')
    parts = len(vector_components(df)) if col == "Trace" else 1
    noise = noise_spectrum(instrument, f, parts)
    # Fits leave out interference lines such as the spin tone
    ff, pp = _clean_spectrum(f, p)
    lo0, hi0, why = fit_limits(ff, pp, psd.sampling_frequency / 2, noise_spectrum(instrument, ff, parts),
                               instrument == 'SCM')

    plasma = known_plasma(info)
    ion_f = electron_f = mach = None
    if plasma:
        val = lambda name: float(plasma[1][name][0])
        mach = val('Alfvén Mach number V/V_A')
        ion_f = ion_break_frequency(val('Ion gyrofrequency f_ci'), val('Taylor frequency of ρ_i'),
                                    val('Taylor frequency of d_i'), mach)[0]
        if mach >= 2:                  # Taylor's hypothesis holds
            electron_f = val('Taylor frequency of ρ_e')
            electron_f = electron_f if np.isfinite(electron_f) and electron_f > 0 else val('Taylor frequency of d_e')
    f_corr = _corr_freq(df, col)

    name = f"{key}_{col}"
    row = control_row("fit")
    mode = row.segmented_control("Spectral Ranges", ["Automatic", "Manual", "Find a Slope", "None"],
                                 default="Automatic", key=widget_key("psd_fit_mode"), required=True)
    ranges, target = [], None
    if mode == "Automatic":
        k = row.selectbox("Up to N Ranges", [1, 2, 3, 4, 5], index=2, key=widget_key("psd_nranges"), width=160,
                          help="The number that describes the spectrum best is chosen, up to N. Neighboring ranges "
                               "differ by at least 0.4 in slope.")
        lo = number_box(row, "Fit from", widget_key(f"psd_lo_{name}"), f[0], f[-1], lo0, "Hz", 120)
        hi = number_box(row, "Fit to", widget_key(f"psd_hi_{name}"), f[0], f[-1], hi0, "Hz", 120,
                        help=f"Starts at {why}. Above it the slope is not that of the plasma.")
        if lo < hi:
            ranges = spectral_breaks(ff, pp, max_ranges=int(k), f_lo=lo, f_hi=hi)
            if not ranges:
                st.error("The spectrum has too few points between these frequencies. Lower Fit from or raise Fit to.")
        else:
            st.error("No ranges are fitted: Fit from must be below Fit to. Change one of them.")
    elif mode == "Manual":
        ranges = _manual_ranges(row, ff, pp, lo0, hi0, name)
    elif mode == "Find a Slope":
        target = row.selectbox("Slope α", list(_SLOPES), index=2, key=widget_key("psd_slope"), width=270)
        alpha_t = _SLOPES[target]
        if alpha_t is None:
            alpha_t = row.number_input("α", -8.0, 2.0, -5 / 3, 0.1, format="%.2f", key=widget_key("psd_target_alpha"), width=120)
        within = row.number_input("Within ±", 0.05, 0.5, 0.1, 0.05, format="%.2f", key=widget_key("psd_target_tol"), width=120,
                                  help="Finds the widest part of the spectrum, at least 0.3 decades, whose fitted "
                                       "index is this close to α")
        inside = (ff >= lo0) & (ff <= hi0)
        try:
            a, b, _ = find_target_alpha_range(ff[inside], pp[inside], alpha_t, within)
            ranges = [(float(a), float(b))]
        except DataError as e:
            show_problem("This slope was not found", e, st.info)
    with options_button(row):
        mark = st.checkbox("Plasma Scales and Noise", value=True, key=widget_key("pp_mark"),
                           help="Frequencies of the plasma scales and the noise level of the instrument")
        refs = st.checkbox("Reference Slopes", key=widget_key("psd_refs"), help="−5/3 and −8/3 guide lines")

    fits = []
    for lo, hi in ranges:
        try:
            a, err, amp = fit_range(ff, pp, lo, hi)
        except DataError as e:
            show_problem(f"Not fitted: {lo:.3g} to {hi:.3g} Hz", e, st.warning)
            continue
        fits.append(dict(lo=lo, hi=hi, alpha=a, err=err, amp=amp))
    magnetic = df.attrs.get('unit') == 'nT'
    for i, fit in enumerate(fits):
        fit['name'] = f"Slope near {target.split(',')[0]}" if target and target != "Other" else "Fit" if target else \
            name_range(fit['lo'], fit['hi'], i, f_corr, ion_f if magnetic or mach else None, electron_f)

    scales = []
    if mark and plasma:
        known = ('Ion gyrofrequency f_ci', 'Lower hybrid frequency f_LH')
        scales = [(lbl, plasma[1][n_][0]) for n_, lbl in _SCALE_MARKS if mach >= 2 or n_ in known]
    if mark and f_corr and f_corr > f[0]:
        scales = [('1/2πτ<sub>c</sub>', f_corr)] + scales
    probe = probe_name(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not is_magnitude(df, col) else ''
    title = interval_title(probe, f"{instrument or key} {var_label(df, col)}", coord, title_span(df))
    show_figure(psd_ranges_plot(f, p, psd_unit(df.attrs.get('unit', '')), fits, scales=scales, title=title, show_refs=refs,
                                noise=noise if mark else None), "psd", scope=f"{key}/{col}",
                label=f"{key}, {var_label(df, col)}")
    with details_area():
        _psd_details(key, df, info, plasma, psd, fits, mode, mach, (float(f[0]), float(f[-1])), len(f) - len(ff))
    if df.attrs.get('label') == 'B' and len(vector_components(df)) == 3:
        with current.stage.under[current.plot]:
            box = st.expander("Anisotropy of B", key=widget_key("psd_aniso"), on_change="rerun")
            if box.open:
                with box:
                    _render_anisotropy(df, vector_components(df), plasma, scales, probe, df.attrs.get('coord', ''))


def _psd_details(key, df, info, plasma, psd, fits, mode, mach, limits, lines: int):
    """Fitted ranges and how the spectrum was made, beside the figure."""
    from physics import RANGE_TYPICAL
    from plots import RANGE_COLORS, _minus
    if fits:
        rows = ""
        for i, x in enumerate(fits):
            again = any(y['name'] == x['name'] for y in fits[:i])
            usual = RANGE_TYPICAL.get(x['name'], '') if df.attrs.get('unit') == 'nT' and not again else ''
            rows += (f"<tr><td><i style='background:{RANGE_COLORS[i % 5]}'></i>{x['name']}"
                     f"<small>{x['lo']:.3g} to {x['hi']:.3g} Hz, {np.log10(x['hi'] / x['lo']):.1f} decades"
                     + (f"<br>Usual: {usual}" if usual else "") + "</small></td>"
                     f"<td>{_minus(x['alpha'])} ± {x['err']:.2f}</td></tr>")
        st.markdown(f"<table class='lab-fits'><tr><th>Range</th><th>Slope α</th></tr>{rows}</table>",
                    unsafe_allow_html=True)
        breaks = [b['lo'] for a, b in zip(fits, fits[1:]) if b['lo'] <= a['hi'] * 1.02]
        if breaks:
            txt = ", ".join(f"{b:.3g} Hz" for b in breaks)
            if plasma:
                val = {n_: plasma[1][k_][0] for n_, k_ in (('f_ci', 'Ion gyrofrequency f_ci'),) + (
                    (('f(ρ_i)', 'Taylor frequency of ρ_i'), ('f(d_i)', 'Taylor frequency of d_i')) if mach >= 2 else ())}
                near = lambda b: min(val.items(), key=lambda kv: abs(np.log10(b / kv[1])))
                txt = ", ".join(f"{b:.3g} Hz = {b / near(b)[1]:.2g} {near(b)[0]}" for b in breaks)
            st.caption(f"Breaks: {txt}")
    if mode in ("Automatic", "Manual") and not plasma and info['trange']:
        st.caption("Without the plasma parameters of this interval the ranges are only numbered and the scales are "
                   "not marked. Computing them downloads the ESA moments.")
        compute_plasma_button(info, "pp_compute_psd")
    elif plasma and mach < 2:
        st.caption(f"Slow flow, V/V_A = {mach:.2g}: Taylor's hypothesis does not hold, so f_ci marks the ion scales "
                   "and lengths are not put on the frequency axis.")
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
    st.caption(f"{dataset_line(key, df, info)}{f', {coord}' if coord else ''}")
    show_notes(f"Welch (1967) method: Hann window, {psd.nperseg:,}-sample segments overlapping by half, "
               f"{psd.n_segments:,} averaged, sampling {psd.sampling_frequency:.4g} Hz, resolution "
               f"Δf = {psd.sampling_frequency / psd.nperseg:.3g} Hz, {limits[0]:.3g} to {limits[1]:.3g} Hz."
               + (" Ranges are fitted on the spectrum averaged in 20 log-spaced bins per decade, so every decade weighs the "
                  "same; ± is the standard error of the slope. Breaks sit where neighboring lines cross. Lines more than 6 "
                  f"times above their surroundings, such as the spin tone, are left out of the fit ({lines} "
                  f"point{'s' if lines != 1 else ''} here) but are drawn. The automatic fit ends at 0.75 of the Nyquist "
                  "frequency, or where the spectrum is within 3 times the instrument noise: 12 pT/√Hz for FGM (Auster et al. "
                  "2008), Roux et al. (2008) for SCM." if fits else "")
               + (" " + _RANGE_RULES if fits and mode in ("Automatic", "Manual") else ""))


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _anisotropy(values: np.ndarray):
    from physics import variance_anisotropy
    return variance_anisotropy(values)


def _render_anisotropy(df, comps, plasma, scales, probe, coord):
    import plotly.graph_objects as go
    from physics import angle_deg, field_aligned, log_bin_spectrum
    from plots import lab_style, auto_legend, PSD_WIDTH
    values = np.ascontiguousarray(df[comps].to_numpy(dtype=np.float64))
    a = _anisotropy(values)
    theta, note = None, ""
    if plasma and plasma[0].get('v_vec') is not None and np.all(np.isfinite(plasma[0]['v_vec'])):
        b_mean = a['e_par'] if coord == 'GSE' else plasma[0]['b_vec']
        theta = angle_deg(b_mean, plasma[0]['v_vec'])
        if theta >= 60:
            note = ("The flow is close to perpendicular to the field, so the spacecraft samples mostly k⊥: the "
                    "spectral index is that of the perpendicular spectrum, near −5/3 in the inertial range.")
        elif theta <= 30:
            note = ("The flow is close to parallel to the field, so the spacecraft samples mostly k∥, where critical "
                    "balance predicts a steeper spectrum near −2 (Horbury et al. 2008; Podesta 2009).")
        else:
            note = ("At intermediate θ_BV the spacecraft samples a mixture of k⊥ and k∥ (Horbury et al. 2008; "
                    "Chen et al. 2011).")
    rows = [("Variance anisotropy σ²<sub>⊥</sub>/σ²<sub>∥</sub>", f"{a['A']:.3g}"),
            ("Compressibility σ²(|B|)/Σσ²(B<sub>i</sub>)", f"{a['C']:.3g}"),
            ("δB/B₀", f"{a['dB_B0']:.3g}"), ("|⟨B⟩|", f"{a['B0']:.3g} nT"),
            ("θ<sub>BV</sub> (mean field to mean ion flow)", f"{theta:.0f}°" if theta is not None
             else "<span class='word'>needs the plasma parameters</span>")]
    left, right = beside_figure(PSD_WIDTH, f"aniso{plot_suffix()}")
    right.markdown(table_html(rows), unsafe_allow_html=True)
    right.caption("Fluctuations about the interval mean field ⟨B⟩. σ²⊥/σ²∥ is 2 for isotropic fluctuations and ≫ 2 "
               "for transverse, Alfvénic ones. The compressibility is near 0 for incompressible, Alfvénic "
               "fluctuations and rises with compressive content. " + note)
    e_par, e1, e2 = field_aligned(values)
    t = df.index.values.astype('datetime64[ns]')
    p_par = cached_psd(values @ e_par, t)
    p_perp = cached_psd(values @ e1, t).power + cached_psd(values @ e2, t).power
    f = p_par.frequencies
    ok = (f > 0) & (p_par.power > 0) & (p_perp > 0)
    lf, lpar = log_bin_spectrum(f[ok], p_par.power[ok])
    _, lperp = log_bin_spectrum(f[ok], p_perp[ok])
    fb = 10 ** lf
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fb, y=10 ** (lperp - lpar), mode='lines', name="P<sub>⊥</sub>/P<sub>∥</sub>",
                             line=dict(color='black', width=2)))
    fig.add_trace(go.Scatter(x=fb, y=10 ** lpar / (10 ** lpar + 10 ** lperp), mode='lines',
                             name="P<sub>∥</sub>/(P<sub>∥</sub> + P<sub>⊥</sub>)", line=dict(color='#d62728', width=1.6)))
    fig.add_hline(y=2, line=dict(color='#888', dash='dash', width=1))
    for lbl, fv in scales:
        if fb[0] <= fv <= fb[-1]:
            fig.add_vline(x=fv, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(fv), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=460, xtitle="Frequency [Hz]", ytitle="Ratio", logx=True, logy=True,
              title=interval_title(probe, "Anisotropy of B", coord, title_span(df)))
    fig.update_yaxes(dtick='D2')
    fig.update_layout(width=PSD_WIDTH, title_font_size=16)
    with left:
        show_figure(auto_legend(fig, width=PSD_WIDTH), "anisotropy", scope=f"{probe}/{coord}", alone=True)
    right.caption("P⊥/P∥ above 2: transverse fluctuations dominate at that frequency. One global mean field is used, "
               "so low frequencies mix in the rotation of the field itself.")
