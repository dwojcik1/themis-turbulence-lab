"""
Parts shared by the forms on the Load Data page.
"""

import streamlit as st

from themis_data import MISSION_START


def _sync_end_date():
    """A window within one day moves with its start date. A longer one keeps the end date the
    user chose, unless that would fall before the start."""
    start, end = st.session_state["start_date"], st.session_state["end_date"]
    if end < start or end == st.session_state.get("_last_start_date"):
        st.session_state["end_date"] = start


def step_heading(number: int, title: str):
    st.markdown(f"<div class='form-step'><h2><span class='form-step-n'>{number}</span> {title}</h2></div>",
                unsafe_allow_html=True)


def time_range_inputs(prefix: str = ""):
    """Start/end date and time inputs; returns (start, end) datetimes."""
    from datetime import date, datetime
    today = date.today()
    t1, t2, t3, t4 = st.columns(4)
    t1.date_input("Start Date", key=f"{prefix}start_date", min_value=MISSION_START, max_value=today,
                  format="YYYY-MM-DD", on_change=_sync_end_date if not prefix else None)
    t2.time_input("Start Time (UTC)", key=f"{prefix}start_time", step=60)
    t3.date_input("End Date", key=f"{prefix}end_date", min_value=MISSION_START, max_value=today, format="YYYY-MM-DD")
    t4.time_input("End Time (UTC)", key=f"{prefix}end_time", step=60)
    if not prefix:
        st.session_state["_last_start_date"] = st.session_state["start_date"]
    return (datetime.combine(st.session_state[f"{prefix}start_date"], st.session_state[f"{prefix}start_time"]),
            datetime.combine(st.session_state[f"{prefix}end_date"], st.session_state[f"{prefix}end_time"]))
