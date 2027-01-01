"""
Position of a probe: the region of space and the solar wind upstream.
"""

import numpy as np
import streamlit as st

from errors import DataError
from session.products import load_product

ORBIT_PAD_H = 16  # hours of orbit shown either side of the interval


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _context_inputs(probe: str, trange: tuple):
    """OMNI around the interval and STATE positions (GSE, GSM) of one probe, in R_E."""
    import pandas as pd
    from themis_data import load_omni
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    pad = max(pd.Timedelta(hours=2), t1 - t0)
    omni = load_omni(t0 - pad, t1 + pad)
    wide = (str(t0 - pd.Timedelta(hours=ORBIT_PAD_H)), str(t1 + pd.Timedelta(hours=ORBIT_PAD_H)))
    pos = {c: load_product('state', 'pos', probe, wide, c)['Position'][['X', 'Y', 'Z']] for c in ('gse', 'gsm')}
    return omni, pos['gse'], pos['gsm']


def _upstream_at(omni, index):
    """OMNI interpolated to the given times; short gaps (up to 10 min) are bridged."""
    if omni.empty:
        return omni.reindex(index)
    o = omni.interpolate(method='time', limit=10, limit_area='inside')
    return o.reindex(o.index.union(index)).interpolate(method='time', limit_area='inside').reindex(index)


def region_result(probe, trange):
    import pandas as pd
    from physics import classify_region, FAIRFIELD_BS_NOSE
    omni, gse, gsm = _context_inputs(probe, tuple(trange))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    sel = (gse.index >= t0 - pd.Timedelta(seconds=45)) & (gse.index <= t1 + pd.Timedelta(seconds=45))
    g, m = gse[sel], gsm.reindex(gse.index[sel], method='nearest', tolerance=pd.Timedelta(seconds=20))
    if g.empty:
        raise DataError("no STATE positions in this interval")
    up = _upstream_at(omni, g.index)
    nominal = bool(up[['Pdyn', 'Bz_GSM']].isna().all().any())
    if nominal:
        up['Pdyn'], up['Bz_GSM'], up['BSN_x'] = 2.0, 0.0, np.nan
    for c in ('Pdyn', 'Bz_GSM', 'BSN_x'):
        up[c] = up[c].fillna(up[c].median())
    nose = np.hypot(np.hypot(up['BSN_x'], up['BSN_y'].fillna(0)), up['BSN_z'].fillna(0)).to_numpy()
    if nominal or not np.isfinite(nose).any():
        nose = np.full(len(up), FAIRFIELD_BS_NOSE)
    res = classify_region(g.to_numpy(), m.to_numpy(), up['Pdyn'].to_numpy(), up['Bz_GSM'].to_numpy(), nose)
    return dict(omni=omni, gse=gse, gsm=gsm, times=g.index, up=up, nose=nose, nominal=nominal, **res)


def most_common(values) -> str:
    vals, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return str(vals[np.argmax(counts)]) if len(vals) else ''


def region_label(info) -> str:
    """Short region label of the loaded interval if computed already this session, else ''."""
    res = st.session_state.get('region_cache', {}).get((info.get('probe'), tuple(info.get('trange') or ())))
    if not res:
        return ''
    near = most_common(res['near'])
    return most_common(res['region']) + (f", near the {near}" if near else '')
