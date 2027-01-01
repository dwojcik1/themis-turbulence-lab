"""
Products of one probe, cached for every user of this server.
"""

import streamlit as st

from errors import DataError
from themis_data import INSTRUMENTS, craft


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=48)
def load_product(inst: str, rate: str, probe: str, trange: tuple, coord: str, species: str = 'i') -> dict:
    """One product of one probe (cached for every session of this server)."""
    from themis_data import load
    return load(inst, rate, probe, trange, coord, species)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def coverage_of_day(inst: str, probe: str, day: str) -> dict:
    from themis_data import day_coverage
    cov = day_coverage(inst, probe, day)
    if not cov:      # raised, not returned, so that a failed download is not cached as "no data"
        raise DataError(f"No {INSTRUMENTS[inst].short} data found for {craft(probe)} on {day}, or the data "
                        "server did not answer")
    return cov


def days_of(trange) -> list:
    """Calendar days an interval touches."""
    import pandas as pd
    a, b = pd.Timestamp(trange[0]), pd.Timestamp(trange[1]) - pd.Timedelta(microseconds=1)
    return [f"{d:%Y-%m-%d}" for d in pd.date_range(a.normalize(), b, freq='D')]
