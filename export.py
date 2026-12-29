"""
export.py - Files for download
==============================
Loaded data as CDF, netCDF, CSV or text, and the tables of an interval as one file.

CDF files follow the ISTP conventions of the space physics archives (DEPEND_0, FILLVAL, UNITS, CDF_TIME_TT2000
times), so PySPEDAS, SPEDAS, Autoplot and the upload page of this app read them.
"""

import os
import re
import tempfile
from datetime import datetime, timezone

import numpy as np

APP, URL = "THEMIS Turbulence Lab", "https://themis-turbulence-lab.streamlit.app"
FORMATS = {"CSV (.csv)": ('csv', 'text/csv'), "Text, Tab-Separated (.txt)": ('txt', 'text/plain'),
           "CDF, ISTP (.cdf)": ('cdf', 'application/octet-stream'), "netCDF-4 (.nc)": ('nc', 'application/x-netcdf')}
WHOLE = ('cdf', 'nc')          # formats that hold several datasets
_FILL = -1.0e31
_ASCII = str.maketrans({'²': '^2', '³': '^3', '⁻': '-', '⁰': '0', '·': ' ', '−': '-'})


def _slug(name: str) -> str:
    s = re.sub(r'\W+', '_', name.translate(_ASCII).lower()).strip('_')
    return s if s[:1].isalpha() else f"v_{s}"


def _unit(unit: str) -> str:
    """'cm⁻³' -> 'cm^-3' (CDF attributes are plain ASCII)."""
    return unit.replace('⁻³', '^-3').replace('²', '^2').replace('³', '^3').encode('ascii', 'ignore').decode()


def _parts(datasets: dict) -> list:
    """[(name, frame, {variable: columns})]: a vector is one variable and its magnitude another."""
    out = []
    for name, df in datasets.items():
        base, kind, cols = _slug(name), df.attrs.get('kind'), list(df.columns)
        if kind == 'vector' and len(cols) >= 3:
            groups = {base: cols[:3]} | ({f"{base}_magnitude": cols[3:4]} if len(cols) > 3 else {})
        elif kind == 'spectrogram':
            groups = {base: cols}
        else:
            groups = {base if len(cols) == 1 else f"{base}_{_slug(str(c))}": [c] for c in cols}
        out.append((name, df, groups))
    return out


def _source(df) -> str:
    a = df.attrs
    probe = f"THEMIS {a['probe'].upper()}, " if a.get('probe') else ''
    return f"{probe}{a.get('instrument', '')} {a.get('rate', '')} {a.get('level', '')}".strip()


def _tt2000(index) -> np.ndarray:
    """UTC times as CDF_TIME_TT2000, exact to the nanosecond."""
    from cdflib import cdfepoch
    t = index.values.astype('datetime64[ns]')
    days, which = np.unique(t.astype('datetime64[D]'), return_inverse=True)
    zero = []
    for d in days:
        y, m, day = (int(x) for x in str(d).split('-'))
        zero.append(int(np.asarray(cdfepoch.compute_tt2000([y, m, day, 0, 0, 0, 0, 0, 0])).ravel()[0])
                    - int(d.astype('datetime64[ns]').astype(np.int64)))
    return t.astype(np.int64) + np.array(zero, dtype=np.int64)[which.ravel()]


def _to_file(suffix: str, write) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, f"data{suffix}")
        write(path)
        with open(path, 'rb') as fh:
            return fh.read()


def to_cdf(datasets: dict) -> bytes:
    from cdflib import cdfwrite

    def write(path):
        cdf = cdfwrite.CDF(path, cdf_spec={'Compressed': 6})
        text = lambda v: {0: v}
        probes = sorted({df.attrs.get('probe', '').upper() for df in datasets.values()} - {''})
        cdf.write_globalattrs(({
            'Project': text('THEMIS'), 'Source_name': text(f"THEMIS {', '.join(probes)}"),
            'PI_name': text('V. Angelopoulos'), 'PI_affiliation': text('UCLA')} if probes else
            {'Project': text(' '), 'Source_name': text('Uploaded file')}) | {
            'Discipline': text('Space Physics>Magnetospheric Science'), 'Data_type': text('Interval export'),
            'Descriptor': text('Interval export'), 'Data_version': text('1'), 'Generated_by': text(f"{APP}, {URL}"),
            'Generation_date': text(f"{datetime.now(timezone.utc):%Y%m%d}"),
            'TEXT': text('; '.join(f"{n}: {_source(df)}".encode('ascii', 'ignore').decode() for n, df in datasets.items()))})
        for name, df, groups in _parts(datasets):
            epoch = f"{_slug(name)}_epoch"
            cdf.write_var({'Variable': epoch, 'Data_Type': cdf.CDF_TIME_TT2000, 'Num_Elements': 1, 'Rec_Vary': True,
                           'Dim_Sizes': []},
                          {'CATDESC': 'Time, UTC', 'FIELDNAM': 'Time', 'VAR_TYPE': 'support_data', 'UNITS': 'ns',
                           'TIME_BASE': 'J2000'}, _tt2000(df.index))
            depend = {}
            if df.attrs.get('kind') == 'spectrogram':
                energy = f"{_slug(name)}_energy"
                cdf.write_var({'Variable': energy, 'Data_Type': cdf.CDF_DOUBLE, 'Num_Elements': 1, 'Rec_Vary': False,
                               'Dim_Sizes': [df.shape[1]]},
                              {'CATDESC': 'Channel energy', 'FIELDNAM': 'Energy', 'VAR_TYPE': 'support_data',
                               'UNITS': df.attrs.get('energy_unit', 'eV')},
                              np.asarray(df.attrs.get('energies'), dtype=np.float64))
                depend = {'DEPEND_1': energy}
            for var, cols in groups.items():
                data = df[cols].to_numpy(dtype=np.float64)
                data = np.where(np.isfinite(data), data, _FILL)
                unit, coord = _unit(df.attrs.get('unit', '')), df.attrs.get('coord', '') if len(cols) == 3 else ''
                cdf.write_var({'Variable': var, 'Data_Type': cdf.CDF_DOUBLE, 'Num_Elements': 1, 'Rec_Vary': True,
                               'Dim_Sizes': [len(cols)] if len(cols) > 1 else []},
                              {'CATDESC': f"{name}, {', '.join(map(str, cols[:3]))}".encode('ascii', 'ignore').decode(),
                               'FIELDNAM': var, 'VAR_TYPE': 'data', 'DEPEND_0': epoch, 'FILLVAL': [_FILL, 'CDF_DOUBLE'],
                               'UNITS': f"{unit} {coord}".strip() or ' ', 'DISPLAY_TYPE': 'spectrogram' if depend else
                               'time_series', **depend}, data if len(cols) > 1 else data[:, 0])
        cdf.close()
    return _to_file('.cdf', write)


def to_netcdf(datasets: dict) -> bytes:
    """netCDF-4 with one group per dataset, each with its own time."""
    from netCDF4 import Dataset

    def write(path):
        with Dataset(path, 'w', format='NETCDF4') as nc:
            nc.setncatts(dict(Conventions='CF-1.8', title='Interval export', source=f"{APP}, {URL}",
                              history=f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} written by {APP}"))
            for name, df, groups in _parts(datasets):
                g = nc.createGroup(_slug(name))
                g.setncatts(dict(long_name=name, source=_source(df)))
                g.createDimension('time', len(df))
                t = g.createVariable('time', 'i8', ('time',), zlib=True)
                t.setncatts(dict(units='nanoseconds since 1970-01-01 00:00:00', calendar='proleptic_gregorian',
                                 standard_name='time', long_name='Time, UTC'))
                t[:] = df.index.values.astype('datetime64[ns]').astype(np.int64)
                spectrum = df.attrs.get('kind') == 'spectrogram'
                for var, cols in groups.items():
                    dims = ('time',)
                    if len(cols) > 1:
                        dim = 'energy' if spectrum else 'component'
                        if dim not in g.dimensions:
                            g.createDimension(dim, len(cols))
                            c = g.createVariable(dim, 'f8' if spectrum else str, (dim,))
                            if spectrum:
                                c[:] = np.asarray(df.attrs.get('energies'), dtype=np.float64)
                                c.units = df.attrs.get('energy_unit', 'eV')
                            else:
                                c[:] = np.array([str(x) for x in cols], dtype=object)
                        dims += (dim,)
                    v = g.createVariable(var, 'f8', dims, zlib=True, fill_value=np.nan)
                    v.setncatts(dict(units=_unit(df.attrs.get('unit', '')) or '1', long_name=f"{name}, {', '.join(map(str, cols[:3]))}"))
                    if df.attrs.get('coord'):
                        v.coordinate_system = df.attrs['coord']
                    v[:] = df[cols].to_numpy(dtype=np.float64) if len(cols) > 1 else df[cols[0]].to_numpy(dtype=np.float64)
    return _to_file('.nc', write)


def to_bytes(datasets: dict, ext: str) -> bytes:
    """The file in the chosen format; csv and txt hold one dataset."""
    if ext == 'cdf':
        return to_cdf(datasets)
    if ext == 'nc':
        return to_netcdf(datasets)
    df = next(iter(datasets.values()))
    return df.to_csv(sep=',' if ext == 'csv' else '\t').encode('utf-8')


def tables_csv(tables: dict, about: str = '') -> str:
    """Several tables in one CSV file, as numbered sections with empty lines between them."""
    out = [f"# {APP}, {URL}"] + ([f"# {about}"] if about else []) + [f"# {len(tables)} tables: {', '.join(tables)}", ""]
    for i, (name, table) in enumerate(tables.items(), start=1):
        out += ["", f"# {i}. {name}", table.to_csv(index=False).rstrip('\n'), ""]
    return "\n".join(out) + "\n"
