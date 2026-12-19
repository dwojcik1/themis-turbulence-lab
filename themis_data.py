"""
themis_data.py - THEMIS and ARTEMIS data through PySPEDAS
==========================================================
A small catalogue of the level 2 products the turbulence pages use, and one
loader that turns them into pandas DataFrames on a UTC time index.

PySPEDAS downloads the CDF files from the THEMIS data server at UC Berkeley
(themis.ssl.berkeley.edu) and keeps them in a local file cache. It is called
with notplot=True, so nothing goes into the global tplot store and concurrent
Streamlit sessions do not see each other's variables.
"""

import os
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

# The cache folder must be set before PySPEDAS is imported (it reads the
# variable once, at import). PySPEDAS is imported lazily inside load().
APP_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('SPEDAS_DATA_DIR', os.path.join(APP_DIR, '.cache', 'spedas'))

R_E_KM = 6371.2
MISSION_START = date(2007, 2, 18)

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
        {'fgs': 'Spin fit, 3 s', 'fgl': 'Low rate, 4 Hz', 'fgh': 'High rate, 128 Hz (burst only)'},
        {'fgs': 1 / 3, 'fgl': 4, 'fgh': 128}),
    'scm': Instrument(
        'SCM', 'Search-coil magnetometer',
        {'scf': 'Fast survey, 8 Hz', 'scp': 'Particle burst, 128 Hz', 'scw': 'Wave burst, 8192 Hz'},
        {'scf': 8, 'scp': 128, 'scw': 8192},
        note='Calibrated waveforms in nT. Fast survey and burst data exist only in parts of each orbit.'),
    'efi': Instrument(
        'EFI', 'Electric field instrument',
        {'efs': 'Spin fit, 3 s', 'eff': 'Fast survey, 8 Hz', 'efp': 'Particle burst, 128 Hz',
         'efw': 'Wave burst, 8192 Hz'},
        {'efs': 1 / 3, 'eff': 8, 'efp': 128, 'efw': 8192},
        note='E with E·B = 0 used to fill the spin-axis component (the dot0 product).'),
    'esa': Instrument(
        'ESA', 'Electrostatic analyser: moments and energy spectra',
        {'r': 'Reduced, 3 s', 'f': 'Full distribution', 'b': 'Burst, 3 s'},
        {'r': 1 / 3, 'f': 1 / 3, 'b': 1 / 3}, species=True,
        note='Ground-computed moments: density, velocity, temperature and the omnidirectional energy flux.'),
    'state': Instrument(
        'STATE', 'Spacecraft position', {'pos': '1 min'}, {'pos': 1 / 60}, coords=('gse', 'gsm')),
}


def rate_label(inst: str, rate: str) -> str:
    return INSTRUMENTS[inst].rates.get(rate, rate)


def spec_label(spec: dict) -> str:
    """'FGM low rate, 4 Hz' or 'ESA reduced, 3 s, ions' for a load-list entry."""
    inst = INSTRUMENTS[spec['inst']]
    parts = [f"{inst.short} {rate_label(spec['inst'], spec['rate']).split(',')[0].lower()}"]
    if inst.species:
        parts.append(" + ".join(SPECIES[s].lower() for s in spec.get('species') or 'i'))
    return ", ".join(parts)


def expected_samples(spec: dict, seconds: float) -> float:
    inst = INSTRUMENTS[spec['inst']]
    return seconds * inst.nominal_hz.get(spec['rate'], 1.0)


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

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
        raise ValueError(f"no {what} in the files for this day")
    return data[name]


def _nonempty(df: pd.DataFrame, what: str) -> pd.DataFrame:
    if df.empty or not np.isfinite(df.to_numpy(dtype=np.float64)).any():
        raise ValueError(f"no {what} in this interval")
    return df


def _vector(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    df.columns = [f"{sym}x", f"{sym}y", f"{sym}z"]
    df[f"{sym}t"] = np.sqrt((df.to_numpy(dtype=np.float64) ** 2).sum(axis=1))
    return df


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load(inst: str, rate: str, probe: str, trange, coord: str = 'gse', species: str = 'i') -> dict:
    """Load one product of one probe over trange = ('YYYY-mm-dd HH:MM:SS', ...).

    Returns {name: DataFrame}; every frame carries attrs kind ('vector', 'scalar' or
    'spectrogram'), label, unit, coord, instrument, rate and probe.
    """
    import logging
    from pyspedas.projects import themis
    logging.getLogger().setLevel(logging.WARNING)    # PySPEDAS logs every download at INFO

    spec = INSTRUMENTS[inst]
    if rate not in spec.rates:
        raise ValueError(f"unknown {spec.short} data rate '{rate}'")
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
        data = fn(level='l2', varnames=[name], **common) or {}
        df = _nonempty(_frame(_need(data, name, f"{spec.short} {rate}"), 'xyz', t0, t1), f"{spec.short} {rate} data")
        out[spec.short] = _vector(df, 'B')
        out[spec.short].attrs.update(kind='vector', label='B', unit='nT')
    elif inst == 'efi':
        name = f"th{p}_{rate}_dot0_{coord}"
        data = themis.efi(level='l2', varnames=[name], **common) or {}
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
        data = themis.esa(level='l2', varnames=names, **common) or {}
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
                entry = data[ef_name]
                energies = np.asarray(entry.get('v'), dtype=np.float64)
                if energies.ndim == 2:
                    energies = np.nanmedian(energies, axis=0)
                ok = np.isfinite(energies) & (energies > 0)
                spec_df = _frame({'x': entry['x'], 'y': np.asarray(entry['y'], dtype=np.float64)[:, ok]},
                                 [f"{e:.4g} eV" for e in energies[ok]], t0, t1)
                if not spec_df.empty:
                    spec_df.attrs.update(kind='spectrogram', label='Energy flux', unit='eV/(cm² s sr eV)',
                                         energies=[float(e) for e in energies[ok]], energy_unit='eV')
                    out[f"{who} energy flux"] = spec_df
    elif inst == 'state':
        name = f"th{p}_pos_{coord}"
        pad = [str(t0 - pd.Timedelta(minutes=2)), str(t1 + pd.Timedelta(minutes=2))]
        data = themis.state(varnames=[name], probe=p, notplot=True, trange=pad) or {}
        df = _frame(_need(data, name, "STATE position"), 'xyz', t0 - pd.Timedelta(minutes=2),
                    t1 + pd.Timedelta(minutes=2))
        df = _nonempty(df, "STATE position") / R_E_KM
        df.columns = ['X', 'Y', 'Z']
        df['R'] = np.sqrt((df.to_numpy() ** 2).sum(axis=1))
        df.attrs.update(kind='vector', label='R', unit='R_E')
        out['Position'] = df
    else:
        raise ValueError(f"unknown instrument '{inst}'")

    for df in out.values():
        if df.attrs.get('kind') == 'vector':
            df.attrs['coord'] = coord.upper()
        df.attrs.update(instrument=spec.short, rate=rate, probe=p, level='L2' if inst != 'state' else 'L1')
    return out
