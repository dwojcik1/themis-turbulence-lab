"""
What data exist on a day, at every data rate.
"""

import streamlit as st

from errors import LOAD_ERRORS, explained
from session.products import coverage_of_day
from themis_data import INSTRUMENTS, craft, rate_label
from ui.messages import show_problem
from ui.text import duration_text


def _pick_burst_interval(table_key: str):
    """Table row picked: put that interval into the time range and switch to its data rate."""
    from datetime import timedelta
    sel = st.session_state.get(table_key)
    rows = sel.selection.rows if sel else []
    table = st.session_state.get("_burst_rows")
    if not rows or table is None:
        return
    t0, t1, rate = table[rows[0]]
    t0 = t0.to_pydatetime().replace(second=0, microsecond=0)
    t1 = t1.to_pydatetime()
    if t1.second or t1.microsecond:
        t1 = t1.replace(second=0, microsecond=0) + timedelta(minutes=1)
    st.session_state["start_date"], st.session_state["start_time"] = t0.date(), t0.time()
    st.session_state["end_date"], st.session_state["end_time"] = t1.date(), t1.time()
    st.session_state[f"rate_{st.session_state.get('inst_key')}"] = rate


_LANE_COLORS = {'burst': '#2ca02c', 'fast': '#1f77b4', 'survey': '#7f7f7f'}


def rate_kind(inst: str, rate: str) -> str:
    from themis_data import BURST_RATES
    if rate in BURST_RATES.get(inst, ()):
        return 'burst'
    return 'survey' if rate in ('fgs', 'efs', 'r') else 'fast'


def render_availability(start, end, probes: list, inst_key: str):
    """When each data rate of the instrument has data on the start date, read from that day's
    file, with every fast-survey and burst stretch listed so one can be picked."""
    from functools import partial
    import pandas as pd
    import plotly.graph_objects as go
    from plots import FONT, PLOTLY_CONFIG
    from themis_data import cached_days
    inst = INSTRUMENTS[inst_key]
    if inst_key == 'state':
        return
    day = start.strftime("%Y-%m-%d")
    day0 = pd.Timestamp(day)
    day1 = day0 + pd.Timedelta(days=1)
    with st.expander(f"{inst.short} Data Availability on {day}", expanded=True):
        probe = probes[0]
        if len(probes) > 1:
            probe = st.segmented_control("Probe", probes, default=probes[0], format_func=craft,
                                         key="avail_probe_" + "".join(probes)) or probes[0]
        _, n_cached = cached_days(inst_key, probe, day0, day0)
        want = st.session_state.setdefault("_coverage_wanted", set())
        if not n_cached and (inst_key, probe, day) not in want:
            st.caption(f"See when {craft(probe)} {inst.short} has data on {day}, at every data rate, and pick an "
                       f"interval from the list. This reads the day's {inst.short} file (10 to 60 MB), which the "
                       "load then reuses.")
            if st.button(f"Show Availability on {day}", key=f"cov_{inst_key}_{probe}_{day}"):
                want.add((inst_key, probe, day))
                st.rerun()
            return
        # A failed read is remembered for this session only, and only until the user tries again
        failed = st.session_state.setdefault("_coverage_failed", {})
        cov = None
        if (inst_key, probe, day) not in failed:
            with st.spinner(f"Reading the {inst.short} file of {day}"):
                try:
                    cov = coverage_of_day(inst_key, probe, day)
                except LOAD_ERRORS as e:
                    failed[(inst_key, probe, day)] = explained(e)
        if not cov:
            show_problem(f"The availability of {inst.short} is not known", failed[(inst_key, probe, day)], st.warning)
            if st.button("Try Again", key=f"cov_again_{inst_key}_{probe}_{day}"):
                failed.pop((inst_key, probe, day), None)
                st.rerun()
            return
        fig = go.Figure()
        lanes = []
        for r in inst.rates:
            if r not in cov:
                continue
            name = f"{inst.short} {rate_label(inst_key, r).split(',')[0].lower()}"
            lanes.append(name)
            rows = pd.DataFrame(cov[r], columns=['start', 'end'])
            s0, s1 = rows['start'].clip(lower=day0), rows['end'].clip(upper=day1)
            fig.add_trace(go.Bar(
                y=[name] * len(rows), x=(s1 - s0).dt.total_seconds().clip(lower=20) * 1000, base=s0,
                orientation='h', marker_color=_LANE_COLORS[rate_kind(inst_key, r)], showlegend=False, width=0.6,
                customdata=list(zip(rows['start'].dt.strftime('%H:%M:%S'), rows['end'].dt.strftime('%H:%M:%S'))),
                hovertemplate="%{customdata[0]} – %{customdata[1]}<extra>" + name + "</extra>"))
        fig.add_vrect(x0=start, x1=end, fillcolor='rgba(70,100,220,0.12)', line_width=0)
        fig.update_layout(
            height=60 + 34 * len(lanes), margin=dict(l=170, r=20, t=10, b=30), barmode='overlay',
            plot_bgcolor='white', paper_bgcolor='white', font=FONT,
            xaxis=dict(type='date', range=[day0, day1], showline=True, linecolor='black', mirror=True,
                       tickfont=dict(color='black'), showgrid=True, gridcolor='#E5E5E5'),
            yaxis=dict(categoryorder='array', categoryarray=lanes[::-1], showline=True, linecolor='black',
                       mirror=True, tickfont=dict(color='black')))
        st.plotly_chart(fig, width="stretch", config={**PLOTLY_CONFIG, 'displayModeBar': False})
        st.caption("Bars show when each data rate has data: gray survey, blue fast survey, green burst. "
                   "Shaded: the chosen window.")
        picks = [(a, b, r) for r in inst.rates if r in cov and rate_kind(inst_key, r) != 'survey'
                 for a, b in cov[r]]
        if not picks:
            st.caption("Only survey data on this day: any window within the gray bars has data.")
            return
        picks.sort(key=lambda x: (x[0], x[2]))
        table = pd.DataFrame({
            'Start': [a.strftime('%H:%M:%S') for a, _, _ in picks],
            'End': [b.strftime('%H:%M:%S') for _, b, _ in picks],
            'Length': [duration_text(a, b) or "under 1 s" for a, b, _ in picks],
            'Data Rate': [rate_label(inst_key, r) for _, _, r in picks],
        })
        st.session_state["_burst_rows"] = picks
        table_key = f"burst_table_{inst_key}_{probe}_{day}"
        st.dataframe(table, hide_index=True, width="stretch", key=table_key,
                     on_select=partial(_pick_burst_interval, table_key),
                     selection_mode="single-row", height=min(35 * (len(table) + 1) + 3, 320))
        st.caption("Pick a row to fill in that interval and its data rate")
