"""
What a loaded dataset is: its kind, components, units and names for titles, legends and buttons.
"""

import re

import numpy as np
import streamlit as st

from themis_data import INSTRUMENTS, craft, rate_label

_MAGNITUDES = ('bt', 'et', 'vt', 't')


def is_magnitude(df, col) -> bool:
    """The magnitude column of a vector (a scalar temperature is also called T)."""
    return df.attrs.get('kind') == 'vector' and str(col).lower() in _MAGNITUDES


def is_position(df) -> bool:
    return df.attrs.get('instrument') == 'STATE'


def dataset_info(df, info: dict) -> dict:
    """Probe and interval of one dataset (none for an uploaded file)."""
    return {'probe': df.attrs.get('probe', ''), 'trange': df.attrs.get('trange'), 'file': info.get('file')}


def probe_name(df, info) -> str:
    return str(getattr(df, 'attrs', {}).get('probe') or info.get('probe', '?')).upper()


def interval_title(probe, label, coord, index) -> str:
    a, b = index[0], index[-1]
    sc = craft(probe, True, a)
    if a.date() == b.date():
        parts = (sc, label, coord, a.strftime('%d %B %Y'), f"{a:%H:%M:%S} – {b:%H:%M:%S}")
    else:
        parts = (sc, label, coord, f"{a:%d %b %Y %H:%M} – {b:%d %b %Y %H:%M}")
    return " | ".join(p for p in parts if p)


def title_span(df, tr=None) -> list:
    """First and last time for a title: the requested interval where the data fill it to within 1 % or 10 s."""
    import pandas as pd
    a, b = df.index[0], df.index[-1]
    if tr := tr or df.attrs.get('trange'):
        a0, b0 = (pd.Timestamp(t) for t in tr)
        near = max(pd.Timedelta(seconds=10), (b0 - a0) / 100)
        a, b = a0 if abs(a - a0) <= near else a, b0 if abs(b - b0) <= near else b
    return [a, b]


def psd_unit(unit: str) -> str:
    if not unit:
        return "a.u."
    return f"{unit}²/Hz" if unit.isalpha() else f"({unit})²/Hz"


def cadence_of(df) -> float:
    return float(np.median(np.diff(df.index.values[:20_000]).astype('int64')) / 1e9) if len(df) > 1 else float('nan')


def dataset_line(key, df, info) -> str:
    probe = probe_name(df, info)
    instr = df.attrs.get('instrument', str(key).split()[0])
    rate = df.attrs.get('rate', '')
    inst_key = instr.lower()
    rate_txt = rate_label(inst_key, rate).split(',')[0].lower() if inst_key in INSTRUMENTS else rate
    dt = cadence_of(df)
    cadence = f"{1 / dt:.4g} samples/s" if dt and dt <= 1 else f"one sample every {dt:.3g} s"
    if df.attrs.get('tables', 1) > 1:
        cadence += (f", {df.attrs['tables']} energy tables in this interval, interpolated onto the most common one")
    if instr == 'CDF':
        return f"{key} from {info.get('file', 'the uploaded file')}, {cadence}, {len(df):,} samples"
    return f"{craft(probe)}, {instr} {rate_txt}, level {df.attrs.get('level', 'L2')}, {cadence}, {len(df):,} samples"


def valid_datasets(datasets: dict) -> dict:
    import pandas as pd
    return {k: v for k, v in datasets.items() if isinstance(v, pd.DataFrame) and not v.empty}


def line_datasets(datasets: dict) -> dict:
    return {k: v for k, v in valid_datasets(datasets).items() if v.attrs.get('kind') != 'spectrogram'}


def vector_components(df) -> list:
    return [c for c in df.columns if str(c).lower() not in ('bt', 'vt', 'et', 'r', 'n', 't_par', 't_perp', 't')
            and df.attrs.get('kind') == 'vector'][:3]


_MATH = {'bt': '|B|', 'et': '|E|', 'vt': '|V|'}


def col_name(col) -> str:
    return _MATH.get(str(col).lower(), str(col))


def column_symbol(df, col) -> str:
    """Name of a column in a legend, with real subscripts."""
    from plots import symbol
    return symbol(col, str(df.attrs.get('label') or ''), df.attrs.get('kind', 'scalar'))


def var_label(df, col) -> str:
    return f"trace of {df.attrs.get('label') or 'the vector'}" if col in ("Trace", "Vector") else column_symbol(df, col)


def button_name(df, col) -> str:
    """Name of a variable on a selector button, set as math: B<sub>x</sub> -> $B_{x}$."""
    if col == "Trace":
        return "Trace (sum of components)"
    if col == "Vector":
        return "Vector (all components)"
    name = column_symbol(df, col)
    if '<sub>' not in name:
        return f"${name}$" if name.startswith('|') else name.replace('_', '\\_')
    name = name.replace('∥', '\\parallel').replace('⊥', '\\perp')
    return "$" + re.sub(r'<sub>(.*?)</sub>', r'_{\1}', name) + "$"


def variable_order(df, extra: str = '') -> list:
    """Magnitude first, then the components, then the sum over the components."""
    cols = list(df.columns)
    first = [c for c in cols if is_magnitude(df, c)]
    return first + [c for c in cols if c not in first] + ([extra] if extra and len(vector_components(df)) >= 2 else [])


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def interval_statistics(values: np.ndarray, dt: float):
    from physics import extended_statistics
    return extended_statistics(values, dt)
