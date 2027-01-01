"""
Plasma parameters of the interval from FGM and ESA data, used by several pages.
"""

import numpy as np
import streamlit as st

from errors import LOAD_ERRORS, combined, explained, NoData
from session.products import days_of, load_product
from themis_data import rate_label


@st.cache_data(show_spinner=False, ttl=3600)
def _plasma_inputs(probe: str, trange: tuple):
    """Interval medians of |B| (FGM spin fit) and ESA ion and electron moments (reduced, else full)."""
    fgm = load_product('fgm', 'fgs', probe, trange, 'gse')['FGM']
    b = float(np.nanmedian(fgm['Bt']))
    errors = []
    for rate in ('r', 'f'):
        try:
            m = load_product('esa', rate, probe, trange, 'gse', 'ie')
            vi = m['Ion velocity']
            temp = {s: float(np.nanmedian(m[f'{s} temperature']['T'])) for s in ('Ion', 'Electron')}
            dens = {s: float(np.nanmedian(m[f'{s} density']['N'])) for s in ('Ion', 'Electron')}
            v = float(np.nanmedian(vi['Vt']))
            if not all(np.isfinite(list(temp.values()) + list(dens.values()) + [v])):
                raise NoData("moments are missing in this interval")
        except LOAD_ERRORS as e:
            errors.append(explained(e, f"ESA {rate_label('esa', rate)}"))
            continue
        return dict(b=b, n_i=dens['Ion'], n_e=dens['Electron'], t_i=temp['Ion'], t_e=temp['Electron'], v=v,
                    v_vec=np.nanmean(vi[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), axis=0),
                    b_vec=np.nanmean(fgm[['Bx', 'By', 'Bz']].to_numpy(dtype=float), axis=0),
                    source=f"FGM spin fit and ESA {rate_label('esa', rate).split(',')[0].lower()} moments")
    raise combined(errors, "no usable ESA moments for this interval")


def plasma_params(info, compute: bool = False):
    """Plasma parameters of the loaded interval if computed already (or compute=True), else None."""
    from physics import plasma_parameters
    probe, trange = info.get('probe'), info.get('trange')
    if not probe or not trange:
        return None
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('plasma_params', {})
    if key not in store and compute:
        store[key] = _plasma_inputs(probe, tuple(trange))
    if key not in store:
        return None
    inp = store[key]
    return inp, plasma_parameters(inp['b'], inp['n_i'], inp['n_e'], inp['t_i'], inp['t_e'], inp['v'])


def mean_over(index, df) -> np.ndarray:
    """Means of a faster series over the samples of a slower one (edges half-way between them, and not beyond half a
    cadence next to a gap)."""
    t = index.values.astype('datetime64[ns]').astype('int64')
    edges = np.concatenate([[t[0] - (t[1] - t[0]) / 2], (t[1:] + t[:-1]) / 2, [t[-1] + (t[-1] - t[-2]) / 2]])
    fast = df.index.values.astype('datetime64[ns]').astype('int64')
    slot = np.searchsorted(edges, fast) - 1
    v = df.to_numpy(dtype=float)
    ok = (slot >= 0) & (slot < len(t)) & np.all(np.isfinite(v), axis=1)
    ok &= np.abs(fast - t[np.clip(slot, 0, len(t) - 1)]) <= 0.75 * np.median(np.diff(t))
    count = np.bincount(slot[ok], minlength=len(t)).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.column_stack([np.bincount(slot[ok], weights=v[ok, j], minlength=len(t))
                                for j in range(v.shape[1])]) / count[:, None]


def known_plasma(info):
    """Plasma parameters of the interval, computed right away when their files are on this server already."""
    from themis_data import cached_days
    if (done := plasma_params(info)) or not info.get('probe') or not info.get('trange'):
        return done
    key = (info['probe'], tuple(info['trange']))
    failed = st.session_state.setdefault('plasma_failed', set())
    days = days_of(info['trange'])
    if key in failed or any(len(days) != cached_days(i, key[0], days[0], days[-1])[1] for i in ('esa', 'fgm')):
        return None
    try:
        with st.spinner("Computing the plasma parameters"):
            return plasma_params(info, compute=True)
    except LOAD_ERRORS:
        failed.add(key)
        return None
