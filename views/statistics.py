"""
Data Quality and Statistics.
"""

import numpy as np
import streamlit as st

from session.request import request_summary
from ui.controls import page_head
from ui.datasets import cadence_of, is_magnitude, is_position, line_datasets, valid_datasets, vector_components
from ui.plot_pages import PAGE_TITLES
from ui.text import duration_text


def render_summary_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from scipy import stats as sst
    from physics import data_quality, correlation_time
    menu = page_head(PAGE_TITLES['render_summary_analysis'])
    tables = {}
    valid = valid_datasets(datasets)
    st.markdown("## Data Coverage")
    rows = []
    for k, df in valid.items():
        q = data_quality(df.index.values)
        nan = float(np.mean(~np.isfinite(df.to_numpy(dtype=np.float64)))) if df.size else 0.0
        rows.append({'Dataset': k, 'Samples': f"{len(df):,}",
                     'Cadence': f"{q['dt']:.4g} s" if q['dt'] >= 0.01 else f"{1 / q['dt']:.4g} /s",
                     'Duration': duration_text(df.index[0], df.index[-1]) or f"{q['duration']:.3g} s",
                     'Coverage': f"{100 * q['coverage']:.1f} %", 'Gaps': q['gaps'],
                     'Longest gap': f"{q.get('longest_gap', 0):.3g} s", 'Missing values': f"{100 * nan:.2f} %"})
    tables["Data Coverage"] = pd.DataFrame(rows)
    st.dataframe(tables["Data Coverage"], hide_index=True, width="stretch")
    st.caption("A gap is a step longer than 1.5 times the median cadence. Coverage is the fraction of the "
               "interval with data.")

    vectors = {k: df for k, df in line_datasets(valid).items() if len(vector_components(df)) == 3 and not is_position(df)}
    if vectors:
        st.markdown("## Fluctuations of Vector Fields")
        rows = []
        for k, df in vectors.items():
            v = df[vector_components(df)].to_numpy(dtype=np.float64)
            v = v[np.all(np.isfinite(v), axis=1)]
            if len(v) < 10:
                continue
            dt = cadence_of(df)
            mean = v.mean(axis=0)
            b0 = float(np.linalg.norm(mean))
            cov = np.cov(v.T)
            db = float(np.sqrt(np.trace(cov)))
            eig, vecs = np.linalg.eigh(cov)
            ang = float(np.degrees(np.arccos(min(1.0, abs(vecs[:, 0] @ mean) / (b0 or 1)))))
            tau_c = correlation_time(v, dt)
            half = len(v) // 2
            drift = float(np.linalg.norm(v[:half].mean(axis=0) - v[half:].mean(axis=0)) / db) if db else float('nan')
            unit = df.attrs.get('unit', '')
            rows.append({'Dataset': k, 'Mean |⟨x⟩|': f"{b0:.4g} {unit}", 'δ RMS': f"{db:.4g} {unit}",
                         'δ / |⟨x⟩|': f"{db / b0:.3g}" if b0 else "n/a",
                         'Variance ratios λ₁/λ₂, λ₂/λ₃': f"{eig[2] / eig[1]:.2g}, {eig[1] / eig[0]:.2g}",
                         'Min. variance vs mean': f"{ang:.0f}°",
                         'τ_c': f"{tau_c:.3g} s" if np.isfinite(tau_c) else "> interval",
                         'T / τ_c': f"{len(v) * dt / tau_c:.0f}" if np.isfinite(tau_c) else "< 1",
                         'Mean drift / δ': f"{drift:.2f}"})
        tables["Fluctuations of Vector Fields"] = pd.DataFrame(rows)
        st.dataframe(tables["Fluctuations of Vector Fields"], hide_index=True, width="stretch")
        st.caption("x is the vector of each dataset. δ RMS = √(trace of the covariance). Variance ratios come from the covariance eigenvalues "
                   "λ₁ ≥ λ₂ ≥ λ₃ (minimum variance analysis); the angle is between the minimum-variance direction "
                   "and the mean. τ_c: correlation time (autocorrelation 1/e). T/τ_c counts independent samples. "
                   "Mean drift / δ compares the means of the two halves; above about 0.5 the interval is not "
                   "stationary.")

    for k in [k for k in valid if is_position(valid[k])]:
        pos = valid[k].median()
        st.caption(f"Median {k.lower() if k == 'Position' else k}: X = {pos['X']:.1f}, Y = {pos['Y']:.1f}, Z = {pos['Z']:.1f} R_E "
                   f"({valid[k].attrs.get('coord', '')}), R = {pos['R']:.1f} R_E")

    st.markdown("## Variables")
    rows = []
    for k, df in line_datasets(valid).items():
        dt = cadence_of(df)
        for c in df.columns:
            x = df[c].to_numpy(dtype=np.float64)
            f = x[np.isfinite(x)]
            if len(f) < 4:
                continue
            rows.append({'Dataset': k, 'Variable': f"|{df.attrs.get('label', '')}|" if is_magnitude(df, c)
                         else str(c), 'Unit': df.attrs.get('unit', ''), 'Mean': f"{f.mean():.4g}", 'σ': f"{f.std(ddof=1):.4g}",
                         'Min': f"{f.min():.4g}", 'Max': f"{f.max():.4g}", 'Skewness': f"{sst.skew(f):.2f}",
                         'Flatness': f"{sst.kurtosis(f, fisher=False):.2f}",
                         'τ_c [s]': f"{tau:.3g}" if np.isfinite(tau := correlation_time(x, dt)) else "> interval"})
    if rows:
        tables["Variables"] = pd.DataFrame(rows)
        st.dataframe(tables["Variables"], hide_index=True, width="stretch")
    _download_tables(menu, tables)


def _download_tables(place, tables: dict):
    """One button with a list: each table as CSV, or all of them in one file with a section for each."""
    from export import tables_csv
    products, craft, when = request_summary(st.session_state.get('request') or {'file': ''})
    about = ", ".join(x for x in (products, craft, when) if x)
    with place.popover("Download", icon=":material/download:", key="summary_download"):
        with st.container(key="download_list", gap=None):
            for name, table in tables.items():
                st.download_button(name, table.to_csv(index=False), f"themis_{name.lower().replace(' ', '_')}.csv",
                                   "text/csv", on_click="ignore", width="stretch", type="tertiary", key=f"dl_{name}")
        st.download_button("All Tables Together", tables_csv(tables, about), "themis_interval_tables.csv", "text/csv",
                           on_click="ignore", width="stretch", key="dl_all")
