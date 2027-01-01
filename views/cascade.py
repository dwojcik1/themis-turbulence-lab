"""
Energy Cascade Rate from the third-order law of Politano and Pouquet.
"""

import numpy as np
import streamlit as st

from errors import LOAD_ERRORS, TOO_SHORT, combined, explained, NoData
from session.plasma import mean_over
from session.products import load_product
from themis_data import craft, rate_label
from ui.controls import context_label, control_row, lag_range, number_box, pick_context, server_only
from ui.datasets import interval_title
from ui.drawing import on_uniform_grid
from ui.messages import show_problem
from ui.plot_state import details_area, plot_suffix, show_figure, show_notes, widget_key
from ui.text import period_text, table_html


@st.cache_data(show_spinner=False, ttl=3600)
def _cascade_inputs(probe: str, trange: tuple):
    """ESA ion moments with the FGM field averaged over each ESA sample (all GSE)."""
    errors = []
    for rate in ('r', 'f'):
        try:
            m = load_product('esa', rate, probe, trange, 'gse', 'i')
            v, n, t = m['Ion velocity'], m['Ion density'], m['Ion temperature']
        except LOAD_ERRORS as e:
            errors.append(explained(e, f"ESA {rate_label('esa', rate)}"))
            continue
        v = v[np.all(np.isfinite(v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float)), axis=1)]
        if len(v) < 50:
            errors.append(NoData(f"ESA {rate_label('esa', rate)}: only {len(v)} valid velocity samples, and the law needs at "
                                 "least 50", TOO_SHORT))
            continue
        tf = v.index.values.astype('datetime64[ns]').astype('int64')
        best = None
        for fg_rate in ('fgl', 'fgs'):
            try:
                fgm = load_product('fgm', fg_rate, probe, trange, 'gse')['FGM']
            except LOAD_ERRORS as e:
                errors.append(explained(e, f"FGM {fg_rate}"))
                continue
            b = mean_over(v.index, fgm[['Bx', 'By', 'Bz']])
            cover = float(np.mean(np.isfinite(b[:, 0])))
            if best is None or cover > best[1] + 0.05:
                best = (b, cover, fg_rate)
            if cover > 0.9:
                break
        if best is None or best[1] < 0.5:
            errors.append(NoData("FGM data are missing for most ESA samples"))
            continue
        dens = n['N'].reindex(v.index, method='nearest').to_numpy(dtype=float)
        return dict(t=tf, v=v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), b=best[0], n=dens,
                    t_i=float(np.nanmedian(t['T'])),
                    source=f"ESA {rate_label('esa', rate).split(',')[0].lower()} ion moments and FGM "
                           f"{rate_label('fgm', best[2]).split(',')[0].lower()}, field averaged over each ESA sample")
    raise combined(errors, "no usable ESA ion moments for this interval")


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _cascade(v: np.ndarray, b_a: np.ndarray, dt: float, max_lag: int):
    from physics import cascade_rate, log_lags
    lags = log_lags(len(v), max_lag, 30)
    return lags, cascade_rate(v, b_a, lags, dt)


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _sci(x: float, digits: int = 3) -> str:
    if not np.isfinite(x):
        return "–"
    if x == 0 or 1e-2 <= abs(x) < 10 ** digits:
        return f"{x:.{digits}g}".replace('-', '−')
    m, e = f"{x:.{digits - 1}e}".split('e')
    return f"{m} × 10{str(int(e)).translate(_SUP)}"


def render_cascade_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import alfven_units, correlation_time, angle_deg, _E, _MP
    from plots import lab_style, auto_legend
    if server_only(info):
        return
    bar = control_row()
    info = pick_context(bar, info, "cas_context")
    probe, trange = info['probe'], info['trange']
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('cascade_inputs', {})
    if key not in store:
        st.markdown("<p class='lede'>How fast does turbulence pass energy from large scales to small ones, where it heats "
                    "the plasma? The third-order law of Politano and Pouquet (1998) gives that rate ε from the ion velocity, "
                    f"the density and the magnetic field. This loads the ESA ion moments and FGM data of {craft(probe)}; "
                    "the moments come every spin (3 to 4 s), so the rate reaches down to lags of a few spins.</p>",
                    unsafe_allow_html=True)
        if st.button("Compute Cascade Rate", type="primary", key="cascade_go" + plot_suffix()):
            try:
                with st.spinner("Loading ESA ion moments and FGM"):
                    store[key] = _cascade_inputs(probe, tuple(trange))
                st.rerun()
            except LOAD_ERRORS as e:
                show_problem("The cascade rate was not computed", explained(e))
        return
    inp = store[key]
    df = pd.DataFrame(np.column_stack([inp['v'], inp['b'], inp['n']]), index=pd.to_datetime(inp['t']),
                      columns=['vx', 'vy', 'vz', 'bx', 'by', 'bz', 'n'])
    _, grid, dt = on_uniform_grid(df, list(df.columns))
    v, bnt, dens = grid[:, :3], grid[:, 3:6], grid[:, 6]
    n0 = float(np.nanmean(dens))
    b_a = alfven_units(bnt, n0)
    nsamp = int(np.isfinite(v[:, 0]).sum())
    dur = nsamp * dt
    max_s = number_box(bar, "Largest Lag", widget_key(f"cas_max_{key}"), 10 * dt, len(v) * dt / 2, len(v) * dt / 4, "s", 140)
    lags, res = _cascade(np.ascontiguousarray(v), np.ascontiguousarray(b_a), dt, max(2, int(max_s / dt)))
    tau = lags * dt
    speed = res['speed']
    # The mean vector is much smaller than the field itself where B turns, so the plasma scales use the median |B|
    b0, b_typical = float(np.linalg.norm(np.nanmean(bnt, axis=0))), float(np.nanmedian(np.linalg.norm(bnt, axis=1)))
    d_i = 227.7 / np.sqrt(n0)
    rho_i = np.sqrt(2 * inp['t_i'] * _E / _MP) / (_E * b_typical * 1e-9 / _MP) / 1e3
    tau_i = max(d_i, rho_i) / speed
    tau_c = correlation_time(bnt, dt)
    ok_rng = np.isfinite(tau_c) and tau_c > tau_i
    first = tuple(np.clip((tau_i, tau_c) if ok_rng else (0, 0), tau[0], tau[-1]))
    if first[1] < 1.3 * first[0]:         # no inertial range among these lags: their middle part
        first = tau[0] * (tau[-1] / tau[0]) ** 0.3, tau[0] * (tau[-1] / tau[0]) ** 0.7
    rng = lag_range(bar, "Average", f"cas_mean_{key}", tau, first,
                    help="Lags averaged for ε, shaded in the plot. They start with the inertial range, from the ion "
                         "scale to the correlation time.")
    sel = (tau >= rng[0] * 0.995) & (tau <= rng[1] * 1.005) & np.isfinite(res['eps'])

    fig = go.Figure()
    fig.add_vrect(x0=rng[0], x1=rng[1], fillcolor="rgba(53,102,214,0.10)", line_width=0, layer='below')
    for name, k, color, width in (("ε<sup>+</sup>", 'eps_p', '#d62728', 1.2), ("ε<sup>−</sup>", 'eps_m', '#1f77b4', 1.2),
                                  ("ε", 'eps', 'black', 2.0)):
        y = res[k]
        fig.add_trace(go.Scatter(x=tau, y=np.abs(y), mode='lines', name=name, line=dict(color=color, width=width),
                                 opacity=1 if k == 'eps' else 0.7))
        pos = y > 0
        fig.add_trace(go.Scatter(x=tau[pos], y=y[pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5),
                                 error_y=dict(type='data', array=res['err'][pos], visible=True, thickness=1, color='#999')
                                 if k == 'eps' else None))
        fig.add_trace(go.Scatter(x=tau[~pos], y=-y[~pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5, symbol='circle-open',
                                             line=dict(width=1.2))))
    for t_, lbl in ((tau_i, "ion scale"), (tau_c, "τ<sub>c</sub>")):
        if np.isfinite(t_) and tau[0] <= t_ <= tau[-1]:
            fig.add_vline(x=t_, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(t_), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="|ε| [J kg<sup>−1</sup> s<sup>−1</sup>]", logx=True,
              logy=True, title=interval_title(probe, "Energy Cascade Rate", '', [pd.Timestamp(t) for t in trange]))
    show_figure(auto_legend(fig, width=900), "cascade", scope=f"{probe}/{trange[0]}", label=context_label(key))
    with details_area():
        eps_sel = res['eps'][sel]
        # The lags of a range are not independent, so their mean is as uncertain as a single one
        error = float(np.nanmedian(res['err'][sel])) if len(eps_sel) else float('nan')
        rho = n0 * 1e6 * _MP
        left, right = st.columns(2, gap="large")
        with left:
            if len(eps_sel):
                m = float(np.mean(eps_sel))
                rows = [("ε, mean over the range", f"{_sci(m)} J kg⁻¹ s⁻¹"),
                        ("Its standard error", f"{_sci(error, 2)} J kg⁻¹ s⁻¹"),
                        ("ε⁺, ε⁻", f"{_sci(float(np.mean(res['eps_p'][sel])))}, {_sci(float(np.mean(res['eps_m'][sel])))} J kg⁻¹ s⁻¹"),
                        ("ρε", f"{_sci(m * rho)} W m⁻³"),
                        ("Lags with ε > 0", f"{float(np.mean(eps_sel > 0)) * 100:.0f} % of {int(sel.sum())}")]
            else:
                rows = [("ε", "no lags in the chosen range")]
            rows += [("Mean flow U", f"{speed:.0f} km/s"),
                     ("θ<sub>BV</sub>", f"{angle_deg(np.nanmean(bnt, axis=0), np.nanmean(v, axis=0)):.0f}°"),
                     ("n, |B₀|", f"{n0:.3g} cm⁻³, {b0:.3g} nT"),
                     ("Ion scale, τ<sub>c</sub>", f"{tau_i:.3g} s, {tau_c:.3g} s" if np.isfinite(tau_c) else f"{tau_i:.3g} s, –"),
                     ("Samples", f"{nsamp:,} at {dt:.3g} s")]
            st.markdown(table_html(rows), unsafe_allow_html=True)
        with right:
            _cascade_checks(eps_sel, error, dur / tau_c if np.isfinite(tau_c) else float('nan'),
                            speed / (21.8 * b_typical / np.sqrt(n0)), float(np.nanstd(dens) / n0))
        show_notes(
            f"{inp['source']}, {period_text(df)}. ε is the energy that each kilogram of plasma passes from large to small "
            "scales per second, and so an estimate of the heating rate of the turbulence. Elsasser fields z± = v ± b with "
            "b = B/√(μ₀ρ) at the mean density, Taylor's "
            "hypothesis along the mean flow U: ε± = 3⟨(δz∓·Û)|δz±|²⟩/(4Uτ), ε = (ε⁺ + ε⁻)/2 (Politano and Pouquet "
            "1998; Sorriso-Valvo et al. 2007). Filled markers: ε > 0, a direct cascade; open markers: ε < 0. The shaded "
            "band is the averaged range; by default it runs from the Taylor-shifted ion scale (larger of ρ_i and d_i, "
            "dotted line) to the correlation time of B. Error bars are standard errors that count one independent sample "
            "per lag length. The law assumes homogeneous, isotropic, incompressible "
            "turbulence. Hadid et al. (2018) found with Cluster and THEMIS that ρε is about 10⁻¹³ W m⁻³ in the "
            "magnetosheath, some two orders of magnitude or more above the fast solar wind (about 10⁻¹⁶), and "
            "that density fluctuations, which this law leaves out, raise the rate.")


def _cascade_checks(eps, error: float, n_corr: float, mach: float, compress: float):
    """Whether the interval meets the assumptions of the third-order law."""
    same = float(max(np.mean(eps > 0), np.mean(eps < 0))) if len(eps) else float('nan')
    clear = abs(float(np.mean(eps))) / error if len(eps) and error > 0 else float('nan')
    checks = [("Clear of zero, |ε| ≥ 2 standard errors", f"{clear:.2g}", clear >= 2),
              ("One sign over the range", f"{100 * same:.0f} % of the lags", same >= 0.9),
              ("Enough samples, T/τ<sub>c</sub> ≥ 10", f"{n_corr:.0f}", n_corr >= 10),
              ("Taylor's hypothesis, V/V<sub>A</sub> ≥ 2", f"{mach:.2g}", mach >= 2),
              ("Nearly incompressible, δn/n ≤ 0.2", f"{compress:.2g}", compress <= 0.2)]
    rows = "".join(f"<tr><td>{name}</td><td>{value}</td><td class='word {'yes' if ok else 'no'}'>{'Yes' if ok else 'No'}</td></tr>"
                   for name, value, ok in checks)
    st.markdown("<table class='lab-place lab-checks'><tr><th>Does the law apply here?</th><th>Value</th><th>Met</th></tr>"
                f"{rows}</table>", unsafe_allow_html=True)
    failed = sum(not ok for *_, ok in checks)
    st.caption("ε cannot be told from zero in this interval. Third-order moments converge slowly: a longer interval, or the "
               "mean over many intervals, is needed." if not clear >= 2 else
               "All conditions are met: ε can be compared with published rates." if not failed else
               "One condition is not met: treat ε as an order of magnitude." if failed == 1 else
               f"{failed} of {len(checks)} conditions are not met: do not use ε as a heating rate for this interval.")
