"""
Time Series.
"""

import streamlit as st

from themis_data import craft
from ui.controls import control_row, page_head
from ui.datasets import dataset_line, interval_title, probe_name, title_span, valid_datasets
from ui.drawing import panel_time, panel_title, spectrogram_panel, subsampled
from ui.messages import show_problem
from ui.plot_pages import PAGE_TITLES
from ui.plot_state import show_figure, show_notes, time_axis_choice, widget_key


def _stack_title(frames: list) -> str:
    """Probes and, when all panels show the same one, the interval."""
    probes = sorted({str(df.attrs.get('probe') or '').upper() for df in frames} - {''})
    tranges = {tuple(df.attrs.get('trange') or ()) for df in frames}
    who = craft(probes[0], True, frames[0].index[0]) if len(probes) == 1 else ", ".join(craft(p_) for p_ in probes)
    if len(tranges) > 1:
        return who
    return " | ".join(x for x in (who, interval_title('', '', '', title_span(max(frames, key=len)))) if x)


def _line_panel(key, df, subsample_pts):
    from plots import curves
    plot_df = subsampled(key, df, subsample_pts)
    traces = [(name, plot_df.index, plot_df[c].to_numpy(), color) for name, c, color in curves(df)]
    return {'kind': 'lines', 'traces': traces, **panel_time(df),
            'ytitle': panel_title(key, df.attrs.get('coord', ''), df.attrs.get('unit', '')),
            'log': key.split(' (')[0].endswith(('density', 'temperature'))}


def render_time_series_analysis(datasets: dict, info: dict, subsample_pts: int):
    from plots import curves, plot_time_series, plot_stack, plot_spectrogram
    page_head(PAGE_TITLES['render_time_series_analysis'])
    if missing := st.session_state.get('load_warnings'):
        show_problem("Not everything was loaded", missing, st.warning)
    valid = valid_datasets(datasets)
    layout = "One Figure"
    if len(valid) > 1:
        names = list(valid)
        S = st.session_state
        if widget_key("ts_panels") in S:         # forget datasets that are no longer loaded
            S[widget_key("ts_panels")] = [k for k in S[widget_key("ts_panels")] if k in names] or names
        bar = control_row()
        chosen = bar.multiselect("Panels", names, default=names, key=widget_key("ts_panels"),
                                 help="Drawn one under another in the order of this list. To move a panel to the end, "
                                      "remove it and choose it again.")
        if not chosen:
            st.caption("Choose at least one panel")
            return
        valid = {k: valid[k] for k in chosen}
        layout = bar.segmented_control("Layout", ["One Figure", "Separate"], default="One Figure",
                                       key=widget_key("ts_layout"), required=True)
    if len(valid) > 1 and layout == "One Figure":
        budget = max(2000, subsample_pts // max(1, len(valid)))
        panels = [(spectrogram_panel(k, df) if df.attrs.get('kind') == 'spectrogram'
                   else _line_panel(k, df, budget)) for k, df in valid.items()]
        axis = time_axis_choice(list(valid.values()), "ts_axis")
        fig = plot_stack(panels, title=_stack_title(list(valid.values())), time_axis=axis,
                         panel_height=300 if len(panels) == 1 else 170)
        show_figure(fig, "stack", scope='/'.join(valid))
        st.caption(("Each panel has its own time axis. " if axis == 'separate' else
                    "All panels share the time axis: zoom one and the others follow. ")
                   + "Click a legend item to show or hide it; double-click to reset.")
        show_notes("  \n".join(f"{k}: {dataset_line(k, df, info)}" for k, df in valid.items()), "About These Data")
        return
    for key, df in valid.items():
        probe = probe_name(df, info)
        if df.attrs.get('kind') == 'spectrogram':
            show_figure(plot_spectrogram(df, interval_title(probe, key, '', title_span(df))), f"spec_{key}")
            st.caption(f"{len(df):,} spectra × {df.shape[1]} energy channels, color is log₁₀ energy flux "
                       f"[{df.attrs.get('unit', '')}]. The PSD page treats each channel as a variable.")
            continue
        coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
        plot_df = subsampled(key, df, subsample_pts)
        ytitle = panel_title(key, coord, df.attrs.get('unit', ''))
        show_figure(plot_time_series(plot_df, curves(df), ytitle, interval_title(probe, key, coord, title_span(df))), f"ts_{key}")
        st.caption(f"{dataset_line(key, df, info)}{f', {coord}' if coord else ''}, {len(plot_df):,} points drawn")
