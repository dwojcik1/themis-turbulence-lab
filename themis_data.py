"""
themis_data.py - THEMIS and ARTEMIS data through PySPEDAS

The products the pages use, and a loader that turns them into DataFrames on a UTC index. PySPEDAS downloads the
CDF files from themis.ssl.berkeley.edu into a local cache. It runs with notplot=True, so sessions do not see each
other's variables.
"""

import logging
import os
import pickle
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from errors import DamagedFile, DataError, NoData, Unreachable, explained

log = logging.getLogger(__name__)

# The cache folder must be set before PySPEDAS is imported (it reads the
# variable once, at import). PySPEDAS is imported lazily inside load().
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('SPEDAS_DATA_DIR', os.path.join(APP_DIR, '.cache', 'spedas'))

R_E_KM = 6371.2
MISSION_START = date(2007, 2, 18)
THEMIS_SERVER = "https://themis.ssl.berkeley.edu/data/themis/"

PROBES = {
    'a': 'THEMIS A (P5)',
    'b': 'THEMIS B (ARTEMIS P1)',
    'c': 'THEMIS C (ARTEMIS P2)',
    'd': 'THEMIS D (P3)',
    'e': 'THEMIS E (P4)',
}

SPECIES = {'i': 'Ions', 'e': 'Electrons'}
COORDS = {'gse': 'GSE', 'gsm': 'GSM', 'dsl': 'DSL (despun spacecraft)'}


@dataclass(frozen=True)
class Instrument:
    short: str
    name: str
    rates: dict                      # code -> label
    nominal_hz: dict                 # code -> nominal sample rate, for the size check
    coords: tuple = ('gse', 'gsm', 'dsl')
    species: bool = False
    note: str = ''
    extra: dict = field(default_factory=dict)


INSTRUMENTS = {
    'fgm': Instrument(
        'FGM', 'Fluxgate magnetometer',
        {'fgs': 'Spin fit, 3 to 4 s', 'fgl': 'Low rate, 4 Hz', 'fgh': 'High rate, 128 Hz (burst only)'},
        {'fgs': 1 / 3, 'fgl': 4, 'fgh': 128}),
    'scm': Instrument(
        'SCM', 'Search-coil magnetometer',
        {'scf': 'Fast survey, 8 Hz', 'scp': 'Particle burst, 128 Hz', 'scw': 'Wave burst, 8192 Hz'},
        {'scf': 8, 'scp': 128, 'scw': 8192},
        note='Calibrated waveforms in nT. Fast survey and burst data exist only in parts of each orbit.'),
    'efi': Instrument(
        'EFI', 'Electric field instrument',
        {'efs': 'Spin fit, 3 to 4 s', 'eff': 'Fast survey, 8 Hz', 'efp': 'Particle burst, 128 Hz',
         'efw': 'Wave burst, 8192 Hz'},
        {'efs': 1 / 3, 'eff': 8, 'efp': 128, 'efw': 8192},
        note='E with E·B = 0 used to fill the spin-axis component (the dot0 product).'),
    'esa': Instrument(
        'ESA', 'Electrostatic analyzer: moments and energy spectra',
        {'r': 'Reduced, 3 to 4 s', 'f': 'Full distribution', 'b': 'Burst, 3 to 4 s'},
        {'r': 1 / 3, 'f': 1 / 3, 'b': 1 / 3}, species=True,
        note='Ground-computed moments: density, velocity, temperature and the omnidirectional energy flux.'),
    'state': Instrument(
        'STATE', 'Spacecraft position', {'pos': '1 min'}, {'pos': 1 / 60}, coords=('gse', 'gsm')),
}


def craft(probe: str, full: bool = False, when=None) -> str:
    """'b' -> 'THEMIS B', in full 'THEMIS B (ARTEMIS P1)'. The ARTEMIS name starts in 2010, when the two probes
    left for the Moon; when is a time of the data."""
    probe = str(probe or '').lower()
    if probe not in PROBES:
        return ''
    artemis = full and 'ARTEMIS' in PROBES[probe] and (when is None or str(when) >= '2010')
    return PROBES[probe] if artemis else f"THEMIS {probe.upper()}"


def probe_choice(when):
    """Names for a list of probes, with their place in the mission: 'THEMIS B (P1)' before 2010."""
    return lambda p_: PROBES[p_] if str(when) >= '2010' else PROBES[p_].replace('ARTEMIS ', '')


def rate_label(inst: str, rate: str) -> str:
    return INSTRUMENTS[inst].rates.get(rate, rate)


def spec_label(spec: dict) -> str:
    """'FGM low rate, 4 Hz' or 'ESA reduced, ions' for a load-list entry."""
    inst = INSTRUMENTS[spec['inst']]
    parts = [f"{inst.short} {rate_label(spec['inst'], spec['rate']).split(',')[0].lower()}"]
    if inst.species:
        parts.append(" + ".join(SPECIES[s].lower() for s in spec.get('species') or 'i'))
    return ", ".join(parts)


def expected_samples(spec: dict, seconds: float) -> float:
    inst = INSTRUMENTS[spec['inst']]
    return seconds * inst.nominal_hz.get(spec['rate'], 1.0)


@contextmanager
def _reading(what: str, hint: str = ''):
    """Report a failure inside PySPEDAS or cdflib as a DataError, with the cause in the log. They have no error class
    of their own: a damaged file raises a KeyError, a UnicodeDecodeError, a zlib.error, ..."""
    try:
        yield
    except DataError:
        raise
    except Exception as e:
        log.exception("Cannot read %s", what)
        raise DamagedFile(f"{what} could not be read ({type(e).__name__})", hint) from e


# Conversion

def _epoch(x) -> np.ndarray:
    """Times from PySPEDAS (Unix seconds, or datetime64) as int64 nanoseconds."""
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.datetime64):
        return x.astype('datetime64[ns]').astype(np.int64)
    return np.round(x.astype(np.float64) * 1e9).astype(np.int64)


def _frame(entry: dict, columns, t0: pd.Timestamp, t1: pd.Timestamp) -> pd.DataFrame:
    """One PySPEDAS variable clipped to [t0, t1] as a DataFrame (duplicates dropped, sorted)."""
    t = _epoch(entry['x'])
    y = np.asarray(entry['y'], dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    keep = (t >= t0.value) & (t <= t1.value)
    y = y[keep]
    y[np.abs(y) > 1e30] = np.nan               # CDF fill values that were not converted
    df = pd.DataFrame(y, index=pd.to_datetime(t[keep]), columns=list(columns)[:y.shape[1]])
    df = df[~df.index.duplicated()].sort_index()
    df.index.name = 'time'
    return df


def _need(data: dict, name: str, what: str) -> dict:
    if name not in data:
        raise NoData(f"the files of this day hold no {what}")
    return data[name]


def _nonempty(df: pd.DataFrame, what: str) -> pd.DataFrame:
    if df.empty or not np.isfinite(df.to_numpy(dtype=np.float64)).any():
        raise NoData(f"no {what} in this interval")
    return df


def _vector(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    df.columns = [f"{sym}x", f"{sym}y", f"{sym}z"]
    df[f"{sym}t"] = np.sqrt((df.to_numpy(dtype=np.float64) ** 2).sum(axis=1))
    return df


def _energy_spectra(entry: dict, t0: pd.Timestamp, t1: pd.Timestamp):
    """ESA energy spectra in [t0, t1], or None without data.

    ESA switches between energy tables during a day. Spectra taken with another table than the most common one in
    the interval are interpolated onto it (log flux against log energy); attrs['tables'] counts the tables."""
    t = _epoch(entry['x'])
    keep = (t >= t0.value) & (t <= t1.value)
    if not keep.any():
        return None
    y = np.asarray(entry['y'], dtype=np.float64)[keep].copy()
    y[np.abs(y) > 1e30] = np.nan
    energies = np.asarray(entry.get('v'), dtype=np.float64)
    if energies.ndim == 1:
        energies = np.broadcast_to(energies, y.shape)
    else:
        energies = energies[keep]
    energies = np.where(np.isfinite(energies) & (energies > 0), energies, 0.0)
    tables, which, count = np.unique(energies, axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    used = [k for k in np.argsort(-count) if (tables[k] > 0).any()]
    if not used:
        return None
    main = used[0]
    ok = tables[main] > 0
    e_main = tables[main][ok]
    flux = np.full((len(y), int(ok.sum())), np.nan)
    flux[which == main] = y[which == main][:, ok]
    for k in used[1:]:
        ch = np.nonzero(tables[k] > 0)[0]
        ch = ch[np.argsort(tables[k][ch])]
        for i in np.nonzero(which == k)[0]:
            good = ch[np.isfinite(y[i, ch]) & (y[i, ch] > 0)]
            if len(good) > 1:
                flux[i] = np.exp(np.interp(np.log(e_main), np.log(tables[k][good]), np.log(y[i, good]),
                                           left=np.nan, right=np.nan))
    has = np.isfinite(flux).any(axis=0)
    if not has.any():
        return None
    df = _frame({'x': np.asarray(entry['x'])[keep], 'y': flux[:, has]}, [f"{e:.4g} eV" for e in e_main[has]], t0, t1)
    df.attrs.update(kind='spectrogram', label='Energy flux', unit='eV/(cm² s sr eV)',
                    energies=[float(e) for e in e_main[has]], energy_unit='eV', tables=len(used))
    return df


def no_file(inst: str, probe: str, start, end) -> DataError:
    """Why PySPEDAS returned nothing: it writes a failed download to its log and raises no error."""
    import requests
    short, (_, have) = INSTRUMENTS[inst].short, cached_days(inst, probe, start, end)
    if have:
        return NoData(f"the {short} files of this interval do not hold these data")
    try:
        if requests.head(THEMIS_SERVER, timeout=10, allow_redirects=True).status_code >= 500:
            raise requests.exceptions.ConnectionError
    except requests.exceptions.RequestException:
        return Unreachable("the THEMIS data server at UC Berkeley could not be reached")
    return NoData(f"the THEMIS data server has no {short} file of {craft(probe)} for this interval")


# Loader

def load(inst: str, rate: str, probe: str, trange, coord: str = 'gse', species: str = 'i') -> dict:
    """Load one product of one probe over trange = ('YYYY-mm-dd HH:MM:SS', ...).

    Returns {name: DataFrame}; every frame carries attrs kind ('vector', 'scalar' or
    'spectrogram'), label, unit, coord, instrument, rate and probe.
    """
    from pyspedas.projects import themis
    logging.getLogger().setLevel(logging.WARNING)    # PySPEDAS logs every download at INFO

    spec = INSTRUMENTS[inst]
    if rate not in spec.rates:
        raise DataError(f"unknown {spec.short} data rate '{rate}'")
    if coord not in spec.coords:
        coord = 'gse'
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    tr = [str(trange[0]), str(trange[1])]
    p = probe.lower()
    out = {}
    common = dict(probe=p, notplot=True, trange=tr)

    if inst in ('fgm', 'scm'):
        name = f"th{p}_{rate}_{coord}"
        fn = themis.fgm if inst == 'fgm' else themis.scm
        with _reading(f"the {spec.short} file"):
            data = fn(level='l2', varnames=[name], **common) or {}
        if not data:
            raise no_file(inst, p, t0, t1)
        df = _nonempty(_frame(_need(data, name, f"{spec.short} {rate}"), 'xyz', t0, t1), f"{spec.short} {rate} data")
        out[spec.short] = _vector(df, 'B')
        out[spec.short].attrs.update(kind='vector', label='B', unit='nT')
    elif inst == 'efi':
        name = f"th{p}_{rate}_dot0_{coord}"
        with _reading("the EFI file"):
            data = themis.efi(level='l2', varnames=[name], **common) or {}
        if not data:
            raise no_file(inst, p, t0, t1)
        df = _nonempty(_frame(_need(data, name, f"EFI {rate}"), 'xyz', t0, t1), f"EFI {rate} data")
        out['EFI'] = _vector(df, 'E')
        out['EFI'].attrs.update(kind='vector', label='E', unit='mV/m')
    elif inst == 'esa':
        sp_list = [s for s in (species or 'i') if s in SPECIES]
        names = []
        for s in sp_list:
            pre = f"th{p}_pe{s}{rate}"
            names += [f"{pre}_density", f"{pre}_velocity_{coord}", f"{pre}_avgtemp", f"{pre}_magt3",
                      f"{pre}_en_eflux"]
        with _reading("the ESA file"):
            data = themis.esa(level='l2', varnames=names, **common) or {}
        if not data:
            raise no_file(inst, p, t0, t1)
        for s in sp_list:
            pre = f"th{p}_pe{s}{rate}"
            who = 'Ion' if s == 'i' else 'Electron'
            what = f"ESA {who.lower()} {rate_label('esa', rate).split(',')[0].lower()} moments"
            n = _nonempty(_frame(_need(data, f"{pre}_density", what), ['N'], t0, t1), what)
            n.attrs.update(kind='scalar', label=f'n{s}', unit='cm⁻³')
            v = _vector(_frame(_need(data, f"{pre}_velocity_{coord}", what), 'xyz', t0, t1), 'V')
            v.attrs.update(kind='vector', label=f'V{s}', unit='km/s')
            temp = _frame(_need(data, f"{pre}_avgtemp", what), ['T'], t0, t1)
            if f"{pre}_magt3" in data:
                m3 = _frame(data[f"{pre}_magt3"], ['T1', 'T2', 'T3'], t0, t1).reindex(temp.index)
                temp['T_par'] = m3['T3']
                temp['T_perp'] = (m3['T1'] + m3['T2']) / 2
            temp.attrs.update(kind='scalar', label=f'T{s}', unit='eV')
            out[f"{who} density"], out[f"{who} velocity"], out[f"{who} temperature"] = n, v, temp
            ef_name = f"{pre}_en_eflux"
            if ef_name in data:
                spec_df = _energy_spectra(data[ef_name], t0, t1)
                if spec_df is not None:
                    out[f"{who} energy flux"] = spec_df
    elif inst == 'state':
        name = f"th{p}_pos_{coord}"
        pad = [str(t0 - pd.Timedelta(minutes=2)), str(t1 + pd.Timedelta(minutes=2))]
        with _reading("the STATE file"):
            data = themis.state(varnames=[name], probe=p, notplot=True, trange=pad) or {}
        if not data:
            raise no_file(inst, p, t0, t1)
        df = _frame(_need(data, name, "STATE position"), 'xyz', t0 - pd.Timedelta(minutes=2),
                    t1 + pd.Timedelta(minutes=2))
        df = _nonempty(df, "STATE position") / R_E_KM
        df.columns = ['X', 'Y', 'Z']
        df['R'] = np.sqrt((df.to_numpy() ** 2).sum(axis=1))
        df.attrs.update(kind='vector', label='R', unit='R_E')
        out['Position'] = df
    else:
        raise DataError(f"unknown instrument '{inst}'")

    for df in out.values():
        if df.attrs.get('kind') == 'vector':
            df.attrs['coord'] = coord.upper()
        df.attrs.update(instrument=spec.short, rate=rate, probe=p, level='L2' if inst != 'state' else 'L1')
    return out


def cached_days(inst: str, probe: str, start, end) -> tuple:
    """(days the interval touches, how many of those daily files are already in the local cache)."""
    import glob
    level = 'l1' if inst == 'state' else 'l2'
    p = probe.lower()
    root = os.environ['SPEDAS_DATA_DIR']
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end) - pd.Timedelta(microseconds=1), freq='D')
    if not len(days):
        days = pd.DatetimeIndex([pd.Timestamp(start).normalize()])
    have = sum(bool(glob.glob(os.path.join(root, 'themis', f"th{p}", level, inst, f"{d:%Y}",
                                           f"th{p}_{level}_{inst}_{d:%Y%m%d}*.cdf"))) for d in days)
    return len(days), have


# Data coverage of one day: survey, fast survey and burst segments

# Fast survey and burst intervals are read from the data themselves.
_COVERAGE_VARS = {
    'fgm': lambda p, r: f"th{p}_{r}_btotal",
    'scm': lambda p, r: f"th{p}_{r}_btotal",
    'efi': lambda p, r: f"th{p}_{r}_dot0_gse",
    'esa': lambda p, r: f"th{p}_pei{r}_density",
}
BURST_RATES = {'fgm': ('fgh',), 'scm': ('scp', 'scw'), 'efi': ('efp', 'efw'), 'esa': ('b',)}


def _segments(t_ns: np.ndarray, min_gap_s: float = 10.0) -> list:
    """Contiguous stretches of a sorted time axis, split where a step exceeds 3 cadences."""
    if len(t_ns) < 2:
        return []
    d = np.diff(t_ns)
    dt = float(np.median(d[d > 0])) if (d > 0).any() else 1e9
    cut = np.nonzero(d > max(3 * dt, min_gap_s * 1e9))[0]
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut, len(t_ns) - 1]
    return [(pd.Timestamp(t_ns[a]), pd.Timestamp(t_ns[b]) + pd.Timedelta(nanoseconds=int(dt)))
            for a, b in zip(starts, ends) if b > a]


def day_coverage(inst: str, probe: str, day: str) -> dict:
    """{rate: [(start, end), ...]} for every data rate of an instrument on one UTC day.

    Reads the same daily file the loader reads, so checking a day also fills the cache.
    """
    from pyspedas.projects import themis
    logging.getLogger().setLevel(logging.WARNING)
    if inst not in _COVERAGE_VARS:
        return {}
    p = probe.lower()
    d0 = pd.Timestamp(day)
    tr = [str(d0), str(d0 + pd.Timedelta(days=1))]
    names = {r: _COVERAGE_VARS[inst](p, r) for r in INSTRUMENTS[inst].rates}
    fn = {'fgm': themis.fgm, 'scm': themis.scm, 'efi': themis.efi, 'esa': themis.esa}[inst]
    with _reading(f"the {INSTRUMENTS[inst].short} file"):
        data = fn(level='l2', probe=p, trange=tr, varnames=list(names.values()), notplot=True) or {}
    if not data:
        raise no_file(inst, p, d0, d0 + pd.Timedelta(days=1))
    out = {}
    for r, name in names.items():
        if name not in data:
            continue
        t = np.unique(_epoch(data[name]['x']))
        t = t[(t >= d0.value) & (t < (d0 + pd.Timedelta(days=1)).value)]
        segs = _segments(t)
        if segs:
            out[r] = segs
    return out


# OMNI solar wind (CDAWeb), for the region and the model field

CDAWEB_REST = "https://cdaweb.gsfc.nasa.gov/WS/cdasr/1/dataviews/sp_phys/datasets"
# 1-min OMNI, time-shifted to the bow shock nose (King and Papitashvili 2005)
OMNI_VARS = {
    'F': 'B', 'BX_GSE': 'Bx', 'BY_GSM': 'By_GSM', 'BZ_GSM': 'Bz_GSM', 'flow_speed': 'V',
    'Vx': 'Vx', 'Vy': 'Vy', 'Vz': 'Vz', 'proton_density': 'n', 'T': 'T', 'Pressure': 'Pdyn',
    'Beta': 'beta', 'Mach_num': 'M_A', 'Mgs_mach_num': 'M_ms', 'BSN_x': 'BSN_x', 'BSN_y': 'BSN_y',
    'BSN_z': 'BSN_z', 'SYM_H': 'SYM_H',
}
OMNI_DIR = os.path.join(APP_DIR, '.cache', 'omni')


def _omni_day(day: pd.Timestamp):
    """One UTC day of 1-min OMNI from the CDAWeb REST service, fill values as NaN; None if not published."""
    import tempfile
    import cdflib
    import requests
    t0 = day.strftime('%Y%m%dT000000Z')
    t1 = (day + pd.Timedelta(days=1)).strftime('%Y%m%dT000000Z')
    url = f"{CDAWEB_REST}/OMNI_HRO_1MIN/data/{t0},{t1}/{','.join(OMNI_VARS)}"
    try:
        r = requests.get(url, params={'format': 'cdf'}, headers={'Accept': 'application/json'}, timeout=(10, 60))
        if r.status_code == 404:          # CDAWeb answers 404 for a range with no data
            return None
        r.raise_for_status()
        files = [f['Name'] for f in r.json().get('FileDescription', []) if f.get('Name')]
        if not files:
            return None
        resp = requests.get(files[0], timeout=(10, 120))
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise explained(e, "OMNI solar wind at CDAWeb") from e
    with tempfile.NamedTemporaryFile(suffix='.cdf', delete=False) as tmp:
        tmp.write(resp.content)
        path = tmp.name
    try:
        with _reading(f"OMNI of {day:%Y-%m-%d}"):
            cdf = cdflib.CDF(path)
            zvars = set(cdf.cdf_info().zVariables)
            times = cdflib.cdfepoch.to_datetime(cdf.varget('Epoch'))
            cols = {}
            for var, name in OMNI_VARS.items():
                if var not in zvars:
                    continue
                v = np.asarray(cdf.varget(var), dtype=np.float64)
                fill = cdf.varattsget(var).get('FILLVAL')
                if fill is not None:
                    v[np.isclose(v, float(np.asarray(fill).ravel()[0]))] = np.nan
                v[np.abs(v) >= 9.99e4] = np.nan           # fill values are runs of 9s
                cols[name] = v
    finally:
        os.unlink(path)
    df = pd.DataFrame(cols, index=pd.DatetimeIndex(times, name='time'))
    for name in ('B', 'Bx', 'By_GSM', 'Bz_GSM', 'BSN_x', 'BSN_y', 'BSN_z'):
        if name in df:
            df.loc[df[name].abs() >= 9999, name] = np.nan
    for name, bad in (('n', 999), ('Pdyn', 99), ('M_A', 999), ('M_ms', 99), ('V', 9999), ('T', 9.99e6)):
        if name in df:
            df.loc[df[name] >= bad, name] = np.nan
    return df


def _unpickled(path: str):
    """The content of a cache file, or None when it is damaged. It is deleted then, and the data are loaded again."""
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:      # a damaged pickle can raise any error, see the documentation of pickle
        log.warning("Damaged cache file deleted: %s", path, exc_info=True)
        os.unlink(path)
        return None


def load_omni(start, end) -> pd.DataFrame:
    """1-min OMNI for [start, end]. Whole days are cached on disk; days in the last
    60 days are fetched again after 12 hours, since OMNI fills in late."""
    import time
    os.makedirs(OMNI_DIR, exist_ok=True)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    frames = []
    day = start.normalize()
    while day <= end:
        path = os.path.join(OMNI_DIR, f"omni_1min_{day:%Y%m%d}.pkl")
        recent = (pd.Timestamp.utcnow().tz_localize(None) - day).days < 60
        if os.path.exists(path) and (not recent or time.time() - os.path.getmtime(path) < 12 * 3600):
            df = _unpickled(path)
        else:
            df = None
        if df is None:
            df = _omni_day(day)
            if df is not None:
                df.to_pickle(path)
        if df is not None:
            frames.append(df)
        day += pd.Timedelta(days=1)
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype='float64') for c in OMNI_VARS.values()},
                            index=pd.DatetimeIndex([], name='time'))
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    return df.loc[start:end]


# Uploaded CDF files

def _cdf_times(cdf, tvar: str, names: list):
    """A time axis as a DatetimeIndex. THEMIS files keep the real times in a Unix-seconds
    variable (thd_fgl_time) next to an empty EPOCH16 placeholder (thd_fgl_epoch16)."""
    import cdflib
    candidates = [tvar] + [re.sub(r'epoch(16)?$', 'time', tvar)]
    for name in candidates:
        if name not in names:
            continue
        vals = np.asarray(cdf.varget(name))
        if vals.size == 0:
            continue
        if cdf.varinq(name).Data_Type_Description in ('CDF_EPOCH', 'CDF_EPOCH16', 'CDF_TIME_TT2000'):
            return pd.DatetimeIndex(cdflib.cdfepoch.to_datetime(vals), name='time')
        return pd.DatetimeIndex(pd.to_datetime(vals.astype(np.float64), unit='s'), name='time')
    return None


def read_cdf(raw: bytes) -> dict:
    """Time series of a CDF file as {variable: DataFrame}: every variable with one value
    or a 3- or 4-component vector per time, on its own time axis (DEPEND_0)."""
    import tempfile
    import cdflib
    with tempfile.NamedTemporaryFile(suffix='.cdf', delete=False) as tmp:
        tmp.write(raw)
        path = tmp.name
    try:
        with _reading("the uploaded file", "Download the file again from where you got it, "
                                            "and check that it opens in another program, such as Autoplot."):
            cdf = cdflib.CDF(path)
            info = cdf.cdf_info()
            names = list(info.zVariables) + list(info.rVariables)
            groups = {}
            for v in names:
                d = cdf.varattsget(v).get('DEPEND_0')
                if isinstance(d, str) and d in names and d != v:
                    groups.setdefault(d, []).append(v)
        if not groups:
            raise NoData("no variable in the file names its time axis (DEPEND_0)", "Choose a CDF file that follows the ISTP "
                         "conventions, as those of CDAWeb do.")
        out = {}
        for tvar, members in groups.items():
            with _reading(f"the time axis {tvar}"):
                times = _cdf_times(cdf, tvar, names)
            if times is None or len(times) < 3:
                continue
            for v in members:
                try:
                    with _reading(f"{v} of the uploaded file"):
                        arr = np.asarray(cdf.varget(v))
                except DataError:       # a variable without records or a damaged one: the others can still be used
                    continue
                if arr.dtype.kind not in 'fiu' or arr.ndim not in (1, 2) or len(arr) != len(times):
                    continue
                arr = arr.astype(np.float64)
                atts = cdf.varattsget(v)
                fill = atts.get('FILLVAL')
                if fill is not None:
                    arr[np.isclose(arr, float(np.asarray(fill).ravel()[0]))] = np.nan
                arr[np.abs(arr) > 1e30] = np.nan
                # THEMIS files write 'nT GSE' and 'cm^-3 (All Qs)' as units
                unit = re.sub(r'\s*\(All Qs\)', '', str(atts.get('UNITS', '') or '')).strip()
                coord = ''
                if m := re.fullmatch(r'(.*\S)\s+(GSE|GSM|DSL|SSL|SPG)', unit):
                    unit, coord = m.groups()
                unit = unit.replace('^-3', '⁻³').replace('^3', '³')
                if arr.ndim == 1:
                    df = pd.DataFrame({v: arr}, index=times)
                    df.attrs.update(kind='scalar', label=v, unit=unit)
                elif arr.shape[1] in (3, 4):
                    df = pd.DataFrame(arr, columns=['X', 'Y', 'Z', 'T'][:arr.shape[1]], index=times)
                    if 'T' not in df:
                        df['T'] = np.sqrt((arr ** 2).sum(axis=1))
                    df.attrs.update(kind='vector', label=v, unit=unit)
                else:
                    continue
                df = df[~df.index.duplicated()].sort_index()
                if np.isfinite(df.to_numpy()).any():
                    df.attrs.update(instrument='CDF', rate='', probe='', level='', coord=coord if arr.ndim == 2 else '')
                    out[v] = df
        if not out:
            raise NoData("the file has no time series with one value or a 3- or 4-component vector per time",
                         "Choose another CDF file, or load the data with the form.")
        return out
    finally:
        os.unlink(path)
