"""
plots.py - Figures

Plotly figures in one white publication style. They are drawn through figure_settings.show, which adds the
palette, the font, the ticks and the settings of the user.
"""

import logging
import re
import warnings
from typing import Any, Dict, List

import numpy as np
import plotly.graph_objects as go

GRID_COLOR = '#E5E5E5'
FONT = dict(family='Arial, Helvetica, sans-serif', color='black')
FRAME = dict(showline=True, linewidth=1, linecolor='black', mirror=True)
COMPONENT_COLORS = ['#1f77b4', '#2ca02c', '#d62728', '#000000']
SCALAR_COLORS = ['#000000', '#d62728', '#1f77b4', '#2ca02c']
RANGE_COLORS = ['#d62728', '#2ca02c', '#1f77b4', '#9467bd', '#ff7f0e']
PSD_WIDTH, PSD_HEIGHT = 760, 640

log = logging.getLogger(__name__)

SEP = ' | '       # between the parts of a title while figures are built; drawn as a comma


def symbol(column, label: str = '', kind: str = 'vector') -> str:
    """Name of a variable for a legend: 'Bx' -> B<sub>x</sub>, 'Vx' of Vi -> V<sub>ix</sub>, 'T_par' of
    Ti -> T<sub>i∥</sub>, a magnitude -> |B|. Names of uploaded variables stay as they are."""
    c, species = str(column), label[1:] if len(label) == 2 and label[1] in 'ie' else ''
    sub = lambda base, low: f"{base}<sub>{low}</sub>" if low else base
    if kind == 'scalar':
        part = {'T_par': '∥', 'T_perp': '⊥'}.get(c, '')
        return sub(label[0], species + part) if species else label or c
    if len(c) == 2 and c[0] in 'BEV' and c[1] in 'xyz':
        return sub(c[0], species + c[1])
    if c in ('Bt', 'Et', 'Vt', 'T'):
        return f"|{sub(label[0], species) if species else label or c[0]}|"
    return c


# Camera button: the size on the screen, three times as sharp. figure_settings.show sets the name and format.
PLOTLY_CONFIG = {
    'toImageButtonOptions': {'format': 'png', 'height': None, 'width': None, 'scale': 3},
    'displayModeBar': 'hover',
    'displaylogo': False,
    'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
}


def curves(df) -> list:
    """[(name, column, color)] of a time series: components in blue, green and red, a magnitude in black."""
    label, kind = str(df.attrs.get('label') or ''), df.attrs.get('kind', 'scalar')
    out = []
    for i, c in enumerate(df.columns):
        total = kind != 'scalar' and str(c).lower() in ('bt', 'vt', 'et', 'r', 't')
        color = SCALAR_COLORS[i % 4] if kind == 'scalar' else '#000000' if total else COMPONENT_COLORS[i % 3]
        out.append((symbol(c, label, kind), c, color))
    return out


def plot_time_series(df, names: list, ytitle: str, title: str = ''):
    """One dataset against time. names: from curves()."""
    fig = go.Figure()
    for name, column, color in names:
        fig.add_trace(go.Scatter(x=df.index, y=df[column], mode='lines', name=name, line=dict(color=color, width=1.4)))
    lab_style(fig, height=450, xtitle="Epoch [UTC]", ytitle=ytitle, title=title)
    fig.update_layout(hovermode='x unified')
    return auto_legend(fig, width=1100)


# Spectrograms and stacked panels

def _bin_time(df, max_cols: int):
    """Average a spectrogram into at most max_cols time bins (mean ignores NaN)."""
    n = len(df)
    values = df.to_numpy(dtype=np.float64)
    if n <= max_cols:
        return df.index, values
    size = int(np.ceil(n / max_cols))
    pad = size * int(np.ceil(n / size)) - n
    if pad:
        values = np.vstack([values, np.full((pad, values.shape[1]), np.nan)])
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        binned = np.nanmean(values.reshape(-1, size, values.shape[1]), axis=1)
    return df.index[::size][:len(binned)], binned


def _energy_map(df, max_cols: int) -> tuple:
    """(times, energies in rising order, log10 of the flux) of a spectrogram dataset."""
    energies = np.asarray(df.attrs.get('energies') or np.arange(df.shape[1]), dtype=np.float64)
    times, values = _bin_time(df, max_cols)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.log10(np.where(values > 0, values, np.nan)).T
    order = np.argsort(energies)
    return _empty_gaps(times, z[order], energies[order])


def _empty_gaps(times, z, energies) -> tuple:
    """(times, energies, z) with an empty column at both ends of every gap. Without them Plotly stretches the last
    spectrum before a gap and the first one after it until they meet."""
    t = times.values.astype('datetime64[ns]').astype(np.int64)
    step = np.diff(t)
    gaps = np.nonzero(step > 3 * np.median(step))[0] if len(step) > 2 else []
    if not len(gaps):
        return times, energies, z
    dt = int(np.median(step))
    at = np.repeat(gaps + 1, 2)
    t = np.insert(t, at, np.column_stack([t[gaps] + dt, t[gaps + 1] - dt]).ravel())
    return type(times)(t.astype('datetime64[ns]')), energies, np.insert(z, at, np.nan, axis=1)


def _log_step(lo: float, hi: float):
    """Tick step of a log axis: every decade, or 1, 2 and 5 when the range is less than two decades."""
    return 1 if lo > 0 and hi / lo >= 100 else 'D2'


def plot_spectrogram(df, title: str = '', max_cols: int = 1500):
    """Energy spectrogram: log10 of the flux, energy on a log axis."""
    unit, energy_unit, label = (df.attrs.get(k, d) for k, d in (('unit', ''), ('energy_unit', 'eV'), ('label', 'Flux')))
    times, energies, z = _energy_map(df, max_cols)
    lo, hi = _heat_limits(z)
    fig = go.Figure(go.Heatmap(
        x=times, y=energies, z=z, zmin=lo, zmax=hi, colorscale='Turbo', zsmooth=False, hoverongaps=False,
        colorbar=dict(title=dict(text=unit, side='right', font=dict(size=14, color='black')), thickness=18,
                      tickfont=dict(size=13, color='black'), outlinecolor='black', outlinewidth=1, **_decade_ticks(lo, hi)),
        hovertemplate=f"%{{x}}<br>%{{y:.3g}} {energy_unit}<br>log₁₀ {label} %{{z:.2f}}<extra></extra>"))
    lab_style(fig, height=520, xtitle="Epoch [UTC]", ytitle=f"Energy [{energy_unit}]", logy=True, title=title or label)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, dtick=_log_step(np.nanmin(energies), np.nanmax(energies)))
    return fig


ELAPSED_UNITS = (('s', 1.0), ('min', 60.0), ('h', 3600.0))


def elapsed_unit(seconds: float) -> tuple:
    """(name, seconds) of the unit that suits an axis of elapsed time."""
    return ELAPSED_UNITS[0 if seconds <= 600 else 1 if seconds <= 6 * 3600 else 2]


def _elapsed(times, start, unit_s: float) -> np.ndarray:
    t = np.asarray(times, dtype='datetime64[ns]').astype(np.int64)
    return (t - np.datetime64(start, 'ns').astype(np.int64)) / 1e9 / unit_s


def _heat_limits(z, lo=1, hi=99.5) -> tuple:
    finite = z[np.isfinite(z)]
    return tuple(float(v) for v in np.percentile(finite, [lo, hi])) if finite.size else (0.0, 1.0)


def _decade_ticks(zmin: float, zmax: float) -> dict:
    """Color bar ticks of log10 values, written as powers of ten."""
    vals = np.arange(np.floor(zmin), np.ceil(zmax) + 1)
    vals = vals[::max(1, int(np.ceil(len(vals) / 7)))]
    return dict(tickvals=vals, ticktext=[f"10<sup>{int(v)}</sup>" for v in vals])


def _bin_wavelet(times, power, max_cols: int):
    """Wavelet power averaged into at most max_cols time bins: (times, power, step)."""
    n = power.shape[1]
    step = max(1, int(np.ceil(n / max_cols)))
    if step == 1:
        return times, power, 1
    whole = n - n % step
    pw = power[:, :whole].reshape(len(power), -1, step).mean(axis=2)
    if n % step:
        pw = np.concatenate([pw, power[:, whole:].mean(axis=1, keepdims=True)], axis=1)
    return times[::step][:pw.shape[1]], pw, step


def wavelet_z(times, power, normalize: bool, max_cols: int = 1500):
    """(times, log10 power, step) as drawn."""
    t, pw, step = _bin_wavelet(times, power, max_cols)
    if normalize:
        pw = pw / np.nanmean(power, axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return t, np.log10(pw), step


def _add_frequency_marks(fig, row: int, marks, f_lo: float, f_hi: float, plot_px: float):
    """Characteristic frequencies across a spectrogram: a thin black line with a soft white edge, which
    stands out on every color scale, and a small label. Labels closer than a line of text are set
    side by side."""
    shown = sorted((float(f), lbl) for lbl, f in marks if np.isfinite(f) and f_lo <= f <= f_hi)
    span, prev, lvl = np.log10(f_hi / f_lo) or 1.0, None, 0
    for f, lbl in shown:
        near = prev is not None and np.log10(f / prev) / span * plot_px < 20
        lvl, prev = (lvl + 1 if near else 0), f
        for line in (dict(color='rgba(255,255,255,0.7)', width=2.4), dict(color='black', width=1.2, dash='dash')):
            fig.add_shape(type='line', x0=0, x1=1, xref='x domain', y0=f, y1=f, line=line, row=row, col=1)
        fig.add_annotation(x=1, xref='x domain', y=np.log10(f), text=lbl, showarrow=False,
                           xanchor='right', yanchor='middle', xshift=-5 - 42 * lvl,
                           font=dict(color='black', size=13), bgcolor='rgba(255,255,255,0.85)',
                           borderpad=1, row=row, col=1)


def _add_wavelet(fig, row: int, x, z, freqs, coi, zlim, colorbar: dict, marks=(), plot_px: float = 400,
                 what: str = 'log₁₀ PSD'):
    """Wavelet spectrogram, cone of influence and frequency marks in one row of a figure."""
    f_lo, f_hi = float(freqs.min()), float(freqs.max())
    fig.add_trace(go.Heatmap(x=x, y=freqs, z=z, zmin=zlim[0], zmax=zlim[1], colorscale='Turbo', zsmooth=False,
                             name='Wavelet power', showlegend=False, colorbar=colorbar, showscale=bool(colorbar),
                             hovertemplate=f'%{{x}}<br>f = %{{y:.3g}} Hz<br>{what} = %{{z:.2f}}<extra></extra>'),
                  row=row, col=1)
    edge = np.clip(coi, f_lo, f_hi)
    fig.add_trace(go.Scatter(x=list(x) + [x[-1], x[0]], y=list(edge) + [f_lo] * 2, fill='toself',
                             fillcolor='rgba(255,255,255,0.55)', line=dict(color='white', width=1), mode='lines',
                             name='Cone of influence', hoverinfo='skip', showlegend=False), row=row, col=1)
    _add_frequency_marks(fig, row, marks, f_lo, f_hi, plot_px)
    fig.update_yaxes(type='log', range=[np.log10(f_lo), np.log10(f_hi)], exponentformat='power', row=row, col=1)


def plot_stack(panels: List[Dict[str, Any]], title: str = '', max_cols: int = 1500, time_axis: str = 'shared',
               panel_height: int = 170):
    """Panels stacked one under another.

    Each panel is a dict with 'ytitle' and either
      kind='lines': 'traces' = [(name, x, y, color)], optional 'log' and 'median', a dashed line whose value
                    is written beside the panel
      kind='spectrogram': 'df' (energy columns, attrs energies), 'unit', 'energy_unit', 'label'
      kind='wavelet': 'times', 'freqs', 'power', 'coi', 'unit', 'marks', 'normalize'
    time_axis: 'shared' (one UTC axis), 'elapsed' (one axis of time since each panel's 'start') or
    'separate' (its own UTC axis under every panel).
    """
    from plotly.subplots import make_subplots
    n = len(panels)
    separate = time_axis == 'separate' and n > 1
    bottom = 50
    heights = [panel.get('height', panel_height) for panel in panels]
    # Names of the curves stand beside their panel; a panel with a single curve is named by its axis title
    named = [list(dict.fromkeys(tr[0] for tr in p_['traces'])) if p_['kind'] == 'lines' else [] for p_ in panels]
    named = [k if len(k) > 1 else [] for k in named]
    medians = [p_.get('median') for p_ in panels]
    first_median = next((i for i, m in enumerate(medians) if m is not None), None)
    room = max([52 + 7 * _text_length(k) for n_ in named for k in n_] + [64 for m in medians if m is not None] + [40])
    top = 46 if title else 16
    gap_px = 46 if separate else 4
    inner = max(360 - top - bottom, sum(heights) + gap_px * (n - 1))
    gap = gap_px / inner
    fig = make_subplots(rows=n, cols=1, shared_xaxes=not separate, vertical_spacing=gap if n > 1 else 0,
                        row_heights=heights)
    unit, unit_s = elapsed_unit(max((p_.get('duration', 0) for p_ in panels), default=0))
    place = (lambda x, p_: _elapsed(x, p_['start'], unit_s)) if time_axis == 'elapsed' else (lambda x, p_: x)

    heat = {}
    for i, panel in enumerate(panels):
        if panel['kind'] == 'spectrogram':
            times, energies, z = _energy_map(panel['df'], max_cols)
            heat[i] = dict(x=times, y=energies, z=z, lim=_heat_limits(z))
        elif panel['kind'] == 'wavelet':
            t, z, step = wavelet_z(panel['times'], panel['power'], panel.get('normalize', False), max_cols)
            heat[i] = dict(x=t, y=panel['freqs'], z=z, step=step, lim=_heat_limits(z, 2, 99.8))

    total = float(sum(heights))
    y_top, legends = 1.0, {}
    for i, panel in enumerate(panels):
        row, height = i + 1, heights[i] / total * (1.0 - gap * (n - 1))
        if i in heat:
            h = heat[i]
            title_ = panel.get('unit', '') if not panel.get('normalize') else 'P / ⟨P⟩'
            bar = dict(y=y_top - height / 2, len=height * 0.95, thickness=12,
                       title=dict(text=title_, side='right', font=dict(size=11, color='black')),
                       tickfont=dict(size=11, color='black'), outlinecolor='black', outlinewidth=1,
                       **_decade_ticks(*h['lim']))
            x = place(h['x'], panel)
        if panel['kind'] == 'spectrogram':
            fig.add_trace(go.Heatmap(
                x=x, y=h['y'], z=h['z'], zmin=h['lim'][0], zmax=h['lim'][1], colorscale='Turbo',
                name=panel.get('label', ''), zsmooth=False, hoverongaps=False, showlegend=False, colorbar=bar,
                hovertemplate=f"%{{x}}<br>%{{y:.3g}} {panel.get('energy_unit', '')}"
                              f"<br>log₁₀ {panel.get('label', '')} %{{z:.2f}}<extra></extra>",
            ), row=row, col=1)
            fig.update_yaxes(type='log', dtick=_log_step(np.nanmin(h['y']), np.nanmax(h['y'])), row=row, col=1)
        elif panel['kind'] == 'wavelet':
            _add_wavelet(fig, row, x, h['z'], h['y'], panel['coi'][::h['step']][:len(x)], h['lim'], bar,
                         panel.get('marks', ()), heights[i])
        else:
            own = f"legend{len(legends) + 1}" if legends else 'legend'
            for name, tx, y, color in panel['traces']:
                fig.add_trace(go.Scattergl(
                    x=place(tx, panel), y=y, mode='lines', name=name, showlegend=name in named[i], legend=own,
                    line=dict(color=color, width=1.2),
                ), row=row, col=1)
            high = False
            if medians[i] is not None:
                y_ref = f"y{row if row > 1 else ''}"
                fig.add_shape(type='line', xref=f"x{row if row > 1 else ''} domain", x0=0, x1=1, yref=y_ref,
                              y0=medians[i], y1=medians[i], line=dict(color='#888888', width=1.2, dash='dash'))
                fig.add_annotation(xref=f"x{row if row > 1 else ''} domain", x=1, xshift=6, yref=y_ref, y=medians[i],
                                   text=("Median<br>" if i == first_median else "") + f"{medians[i]:.4g}".replace('-', '−'),
                                   showarrow=False, xanchor='left', align='left', font=dict(size=12, color='#555555'))
                values = np.concatenate([np.asarray(tr[2], dtype=float) for tr in panel['traces']])
                high = medians[i] > (np.nanmin(values) + np.nanmax(values)) / 2
            if named[i]:             # away from the value of the median
                legends[own] = dict(x=1.008, xanchor='left', y=y_top - height if high else y_top,
                                    yanchor='bottom' if high else 'top', orientation='v', tracegroupgap=0,
                                    bgcolor='rgba(255,255,255,0)', font=dict(size=12, color='black'), itemwidth=30)
            if panel.get('log'):
                values = np.concatenate([np.asarray(tr[2], dtype=float) for tr in panel['traces']])
                values = values[np.isfinite(values) & (values > 0)]
                step = _log_step(values.min(), values.max()) if len(values) else 1
                fig.update_yaxes(type='log', dtick=step, row=row, col=1)
        fig.update_yaxes(title_text=panel['ytitle'], title_font=dict(size=13, color='black'),
                         tickfont=dict(size=11, color='black'), row=row, col=1)
        y_top -= height + gap

    height = inner + top + bottom
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        font=FONT,
        title=dict(text=title, font=dict(size=17, color='black'), x=0.02, y=1 - 22 / height, yanchor='middle'),
        height=height, hovermode='x',
        margin=dict(l=80, r=room, t=top, b=bottom), meta=dict(side=True),
        **legends,
    )
    fig.update_xaxes(**FRAME, showgrid=False, tickfont=dict(size=12, color='black'))
    fig.update_yaxes(**FRAME, showgrid=False, zeroline=False, exponentformat='power')
    x_title = f"Time from the Start of Each Interval [{unit}]" if time_axis == 'elapsed' else "Epoch [UTC]"
    fig.update_xaxes(title_text=x_title, title_font=dict(size=14, color='black'), row=n, col=1)
    return fig


# Legend placement

def _axis_frac(values, rng, log):
    v = np.asarray(values, dtype=np.float64)
    if log:
        with np.errstate(divide='ignore', invalid='ignore'):
            v = np.log10(v)
    return (v - rng[0]) / (rng[1] - rng[0])


def _axis_range(fig, axis, values, log):
    ax = fig.layout[axis]
    if ax.range is not None and None not in ax.range:
        return list(ax.range)
    v = np.asarray(values, dtype=np.float64)
    if log:
        with np.errstate(divide='ignore', invalid='ignore'):
            v = np.log10(v[v > 0])
    v = v[np.isfinite(v)]
    if not len(v):
        return [0, 1]
    lo, hi = v.min(), v.max()
    pad = 0.05 * (hi - lo) if hi > lo else 0.5
    return [lo - (0 if log else pad), hi + (0 if log else pad)]


def _plain(v):
    """Trace data as a numpy array. A figure that went through the Streamlit cache holds its
    arrays in Plotly's packed form {'dtype', 'bdata', 'shape'}; unpack those."""
    if isinstance(v, dict) and 'bdata' in v:
        import base64
        arr = np.frombuffer(base64.b64decode(v['bdata']), dtype=np.dtype(v.get('dtype', 'f8')))
        shape = v.get('shape')
        if shape:
            arr = arr.reshape([int(n) for n in str(shape).split(',')])
        return arr
    return np.asarray(v)


def _to_num(x):
    x = _plain(x)
    if x.dtype.kind == 'M':
        return x.astype('datetime64[ns]').astype('int64').astype(np.float64)
    if x.dtype.kind == 'O':
        try:
            return np.asarray(x.astype('datetime64[ns]').astype('int64'), dtype=np.float64)
        except (TypeError, ValueError):
            return np.asarray(x, dtype=np.float64)
    return x.astype(np.float64)


def auto_legend(fig, width: int = 1000, max_points: int = 4000):
    """Put the legend where it covers no data (leaves the figure as it is if that fails)."""
    fig.update_layout(meta=dict(auto_legend=width))       # placed again when the figure changes height
    try:
        return _auto_legend(fig, width, max_points)
    except Exception:       # the figure matters more than the place of its legend
        log.exception("Legend not placed")
        return fig


def _auto_legend(fig, width: int = 1000, max_points: int = 4000):
    """Put the legend where it covers no data.

    Tries the four inside corners, then the middle of each edge; when every inside
    spot would cover a plotted point the legend goes above the plot area. The box
    size is estimated from the entry names and the figure size.
    """
    names = [t.name for t in fig.data if t.showlegend is not False and t.name and t.visible is not False
             and t.type not in ('heatmap',)]
    names = list(dict.fromkeys(names))
    if not names:
        return fig
    height = fig.layout.height or 450
    width = fig.layout.width or width
    m = fig.layout.margin
    pw = width - (m.l if m.l is not None else 80) - (m.r if m.r is not None else 80)
    ph = height - (m.t if m.t is not None else 100) - (m.b if m.b is not None else 80)
    fs = (fig.layout.legend.font.size if fig.layout.legend and fig.layout.legend.font and fig.layout.legend.font.size else 13)
    box_w = (max(_text_length(n) for n in names) * fs * 0.6 + 50) / pw
    box_h = (len(names) * fs * 1.6 + 12) / ph

    xlog = fig.layout.xaxis.type == 'log'
    ylog = fig.layout.yaxis.type == 'log'
    xs, ys, bars = [], [], []
    for t in fig.data:
        if t.type == 'heatmap' or t.x is None or t.y is None or t.visible == 'legendonly':
            continue
        if getattr(t, 'xaxis', None) not in (None, 'x') or getattr(t, 'yaxis', None) not in (None, 'y'):
            continue
        x, y = _to_num(t.x), _plain(t.y).astype(np.float64)
        if len(x) > max_points:
            step = len(x) // max_points + 1
            # keep extremes of each block so peaks are not skipped
            idx = np.arange(0, len(x), step)
            x, y = x[idx], np.maximum.reduceat(np.nan_to_num(y, nan=-np.inf), idx)
        if t.type == 'bar':
            bars.append((x, y))
            continue
        else:
            # include the line between samples, straight on the axes as they are drawn
            part = np.linspace(0, 1, max(2, min(60, 400 // max(1, len(x)))), endpoint=False)[1:]
            with np.errstate(divide='ignore', invalid='ignore'):
                u, v = (np.log10(a) if log else a for a, log in ((x, xlog), (y, ylog)))
            u, v = ((a[:-1, None] + np.diff(a)[:, None] * part).ravel() for a in (u, v))
            x = np.concatenate([x, 10 ** u if xlog else u])
            y = np.concatenate([y, 10 ** v if ylog else v])
        xs.append(x)
        ys.append(y)
    if not xs and not bars:
        return fig
    X = np.concatenate(xs + [b[0] for b in bars])
    Y = np.concatenate(ys + [b[1] for b in bars])
    xr = _axis_range(fig, 'xaxis', X, xlog)
    if fig.layout.xaxis.type == 'date' or (X.size and X.max() > 1e17):
        xr = [np.nanmin(X), np.nanmax(X)]
        xlog = False
    yr = _axis_range(fig, 'yaxis', Y, ylog)
    fx = _axis_frac(np.concatenate(xs) if xs else np.array([]), xr, xlog)
    fy = _axis_frac(np.concatenate(ys) if ys else np.array([]), yr, ylog)
    for bx, by in bars:
        # a bar fills everything from the bottom of the plot to its top
        top = np.clip(_axis_frac(by, yr, ylog), 0, 1)
        top = np.where(np.isfinite(top), top, 0)
        levels = np.linspace(0, 1, 12)[:, None]
        fx = np.concatenate([fx, np.tile(_axis_frac(bx, xr, xlog), 12)])
        fy = np.concatenate([fy, (levels * top[None, :]).ravel()])
    ok = np.isfinite(fx) & np.isfinite(fy)
    fx, fy = fx[ok], fy[ok]
    pad = 0.015
    spots = [
        (0.99, 0.99, 'right', 'top'), (0.01, 0.99, 'left', 'top'),
        (0.99, 0.01, 'right', 'bottom'), (0.01, 0.01, 'left', 'bottom'),
        (0.5, 0.99, 'center', 'top'), (0.5, 0.01, 'center', 'bottom'),
        (0.99, 0.5, 'right', 'middle'), (0.01, 0.5, 'left', 'middle'),
    ]
    for x, y, xa, ya in spots:
        x0 = {'left': x, 'right': x - box_w, 'center': x - box_w / 2}[xa]
        y0 = {'bottom': y, 'top': y - box_h, 'middle': y - box_h / 2}[ya]
        inside = ((fx > x0 - pad) & (fx < x0 + box_w + pad) & (fy > y0 - pad) & (fy < y0 + box_h + pad))
        if not inside.any():
            fig.update_layout(legend=dict(x=x, y=y, xanchor=xa, yanchor=ya, orientation='v',
                                          bgcolor='rgba(255,255,255,0.9)', bordercolor='rgba(0,0,0,0.25)',
                                          borderwidth=1))
            return fig
    # Nowhere free inside: a row above the plot area
    top = max(m.t if m.t is not None else 80, 70)
    fig.update_layout(legend=dict(x=1, y=1.01, xanchor='right', yanchor='bottom', orientation='h',
                                  bgcolor='rgba(255,255,255,0)', borderwidth=0),
                      margin=dict(t=top + 10))
    return fig


# Shared style

def gaussian_line(fig):
    """Kurtosis of a Gaussian across a plot with a logarithmic vertical axis."""
    fig.add_hline(y=3, line=dict(color='#888', dash='dash', width=1.2))
    fig.add_annotation(x=1, xref='x domain', y=np.log10(3), yref='y', text='Gaussian', showarrow=False,
                       xanchor='right', yanchor='top', font=dict(size=12, color='#555'))
    fig.update_yaxes(dtick='D2')          # 1, 2 and 5 of every decade


def lab_style(fig, height=480, xtitle='', ytitle='', logx=False, logy=False, title=''):
    """White publication style used across the analysis pages."""
    axis = dict(**FRAME, showgrid=True, gridcolor=GRID_COLOR, tickfont=dict(size=13, color='black'),
                title_font=dict(size=15, color='black'), zeroline=False)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=height,
                      font=FONT,
                      title=dict(text=title, font=dict(size=18, color='black'), x=0.02, y=0.97) if title
                      else dict(text=''),
                      margin=dict(l=80, r=30, t=60 if title else 30, b=60), hovermode='closest',
                      legend=dict(font=dict(size=13, color='black')))
    fig.update_xaxes(**axis, title_text=xtitle)
    fig.update_yaxes(**axis, title_text=ytitle)
    if logx:
        fig.update_xaxes(type='log', exponentformat='power', dtick=1)
    if logy:
        fig.update_yaxes(type='log', exponentformat='power', dtick=1)
    return fig


def psd_ranges_plot(frequencies, power, psd_units: str, fits: List[Dict[str, Any]],
                    scales: List[tuple] = (), title: str = '', show_refs: bool = False, noise=None):
    """PSD on log-log axes with fitted ranges and optional scale markers.

    fits: [{'lo','hi','alpha','err','amp','name'}] in frequency order.
    scales: [(label, f)] drawn as dotted vertical lines. noise: PSD of the instrument noise at the same frequencies.
    """
    f = np.asarray(frequencies)
    p = np.asarray(power)
    ok = f > 0
    f, p = f[ok], p[ok]
    fig = go.Figure()
    for i, fit in enumerate(fits):
        c = RANGE_COLORS[i % len(RANGE_COLORS)]
        rgba = f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:7], 16)},0.07)"
        fig.add_vrect(x0=fit['lo'], x1=fit['hi'], fillcolor=rgba, line_width=0, layer='below')
    fig.add_trace(go.Scatter(x=f, y=p, mode='lines', name='PSD', line=dict(color='black', width=1.4),
                             showlegend=False, hovertemplate='f = %{x:.3g} Hz<br>PSD = %{y:.3g}<extra></extra>'))
    if noise is not None:
        level = np.asarray(noise)[ok]
        near = level > np.nanmin(p) / 3           # only where it is within reach of the spectrum
        if near.any() and np.nanmin(p / level) < 30:
            fig.add_trace(go.Scatter(x=f[near], y=level[near], mode='lines', name='Instrument noise',
                                     line=dict(color='#999', width=1.2, dash='dot'), hoverinfo='skip'))
    if show_refs and len(f) > 2:
        mid = np.sqrt(f[0] * f[-1])
        for slope, lbl, dash in ((-5 / 3, 'f<sup>−5/3</sup>', 'dash'), (-8 / 3, 'f<sup>−8/3</sup>', 'dot')):
            fr = np.array([f[0] * 2, f[-1] / 2])
            pa = np.interp(mid, f, p)
            fig.add_trace(go.Scatter(x=fr, y=pa * 3 * (fr / mid) ** slope, mode='lines', name=lbl,
                                     line=dict(color='#888', dash=dash, width=1.5), hoverinfo='skip'))
    for i, fit in enumerate(fits):
        c = RANGE_COLORS[i % len(RANGE_COLORS)]
        fl = np.array([fit['lo'], fit['hi']])
        fig.add_trace(go.Scatter(x=fl, y=fit['amp'] * fl ** fit['alpha'], mode='lines',
                                 name=fit['name'], legendgroup=f"fit{i}",
                                 line=dict(color=c, width=2.5)))
        fm = np.sqrt(fit['lo'] * fit['hi'])
        edge = np.log10(fm / f[0]) / np.log10(f[-1] / f[0]) > 0.75       # no room to the right of the line
        fig.add_annotation(x=np.log10(fm), y=np.log10(fit['amp'] * fm ** fit['alpha']), yshift=34 if edge else 26,
                           xshift=0 if edge else 8,
                           text=f"<b>{_minus(fit['alpha'])}</b> ± {fit['err']:.2f}", showarrow=False,
                           xanchor='center' if edge else 'left', font=dict(size=13, color=c), bgcolor='rgba(255,255,255,0.85)')
    shown = sorted((sf, lbl) for lbl, sf in scales if np.isfinite(sf) and f[0] <= sf <= f[-1])
    prev, lvl = None, 0
    for sf, lbl in shown:
        lvl = lvl + 1 if prev is not None and np.log10(sf) - np.log10(prev) < 0.25 else 0
        prev = sf
        fig.add_shape(type='line', xref='x', yref='paper', x0=sf, x1=sf, y0=0, y1=1,
                      line=dict(color='#555', width=1, dash='dot'))
        fig.add_annotation(x=np.log10(sf), y=0, xref='x', yref='paper', text=lbl, showarrow=False,
                           xanchor='left', yanchor='bottom', xshift=3, yshift=4 + 17 * lvl,
                           bgcolor='rgba(255,255,255,0.85)', font=dict(size=13, color='#222'))
    lab_style(fig, height=PSD_HEIGHT, xtitle='Frequency [Hz]', ytitle=f'PSD [{psd_units}]', logx=True, logy=True,
              title=title)
    fig.update_layout(width=PSD_WIDTH, hovermode='x unified', margin=dict(t=60, r=24, b=64, l=84), title_font_size=16)
    if not fits and not show_refs and all(t.name != 'Instrument noise' for t in fig.data):
        fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[np.log10(f[0]), np.log10(f[-1])])
    return auto_legend(fig, width=PSD_WIDTH)


def _minus(x: float, digits: int = 2) -> str:
    """Number with a real minus sign."""
    return f"{x:.{digits}f}".replace('-', '−')


def wavelet_figure(times, freqs, power, coi, series=None, series_label='', unit='', psd_units='',
                   marks: List[tuple] = (), title='', normalize=False, max_cols=1500):
    """Time series (optional) above a Morlet wavelet spectrogram with the cone of influence.

    marks: [(label, frequency)] drawn across the spectrogram."""
    from plotly.subplots import make_subplots
    t, z, step = wavelet_z(times, power, normalize, max_cols)
    zlim = _heat_limits(z, 2, 99.8)
    rows = 2 if series is not None else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.32, 0.68] if rows == 2 else [1])
    if series is not None:
        for (name, y, color) in series:
            fig.add_trace(go.Scattergl(x=y.index, y=y.to_numpy(), mode='lines', name=name,
                                       line=dict(color=color, width=1)), row=1, col=1)
        fig.update_yaxes(title_text=f"{series_label}<br>[{unit}]" if unit else series_label, row=1, col=1)
    bar = dict(title=dict(text='P / ⟨P⟩' if normalize else f'PSD [{psd_units}]', side='right',
                          font=dict(size=13, color='black')),
               len=0.66 if rows == 2 else 1, y=0.34 if rows == 2 else 0.5, thickness=14,
               tickfont=dict(size=12, color='black'), outlinecolor='black', outlinewidth=1, **_decade_ticks(*zlim))
    height = 640 if rows == 2 else 480
    _add_wavelet(fig, rows, t, z, freqs, coi[::step][:len(t)], zlim, bar, marks, (height - 110) * (0.66 if rows == 2 else 1),
                 'log₁₀ P/⟨P⟩' if normalize else 'log₁₀ PSD')
    fig.update_yaxes(title_text='Frequency [Hz]', row=rows, col=1)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=height,
                      font=FONT,
                      title=dict(text=title, font=dict(size=18, color='black'), x=0.02, y=0.98),
                      margin=dict(l=80, r=30, t=76, b=50),
                      legend=dict(orientation='h', x=1, y=1.01, xanchor='right', yanchor='bottom',
                                  bgcolor='rgba(255,255,255,0)', font=dict(size=12, color='black')))
    fig.update_xaxes(**FRAME, showgrid=False, tickfont=dict(size=12, color='black'))
    fig.update_yaxes(**FRAME, showgrid=False, tickfont=dict(size=12, color='black'), title_font=dict(size=14, color='black'))
    fig.update_xaxes(title_text='Epoch [UTC]', title_font=dict(size=14, color='black'), row=rows, col=1)
    return fig


# Plots one under another

def _legend_entries(fig) -> list:
    """What a legend shows: [(name, color)]."""
    return [(t.name, str(t.line.color) if getattr(t, 'line', None) is not None else '') for t in fig.data
            if t.type != 'heatmap' and t.name and t.showlegend is not False] if fig.layout.showlegend is not False else []


def _text_length(html: str) -> int:
    return len(re.sub(r'<[^>]+>', '', str(html)))


def _is_dates(x) -> bool:
    x = _plain(x) if x is not None else np.array([])
    return x.dtype.kind == 'M' or (x.dtype.kind == 'O' and len(x) > 0 and hasattr(x[0], 'year'))


def _split_titles(figs, labels) -> tuple:
    """(title of the whole figure, heading of each plot): the parts of the titles that all plots share
    go to the top, the rest stays above its plot."""
    parts = [[p_ for p_ in str(f.layout.title.text or '').split(SEP) if p_] for f in figs]
    common = [p_ for p_ in parts[0] if all(p_ in q for q in parts[1:])]
    heads = [", ".join(p_ for p_ in q if p_ not in common) or lbl for q, lbl in zip(parts, labels)]
    return ", ".join(common), heads


def _rows(fig) -> int:
    return max(1, len({t.yaxis or 'y' for t in fig.data}))


def _beside(fig) -> bool:
    return isinstance(fig.layout.meta, dict) and bool(fig.layout.meta.get('side'))


def layout_plan(figs: list, labels: list) -> dict:
    """Heights of the parts of a combined figure: plot areas (inner), legends (above), space over the frame (over)
    and headings (head), one of each per plot, in pixels."""
    n = len(figs)
    if n == 1:
        m = figs[0].layout.margin
        t, b = 60 if m.t is None else m.t, 60 if m.b is None else m.b
        return dict(inner=[(figs[0].layout.height or 450) - t - b], head=[t])
    shrink = 0.75 if n == 2 else 0.6
    title, heads = _split_titles(figs, labels)
    entries = [_legend_entries(f) for f in figs]
    beside = [_beside(f) for f in figs]          # legends that stand beside their panels
    one_legend = not any(beside) and all(e == entries[0] for e in entries)
    inner, above, over = [], [], []
    for i, f in enumerate(figs):
        m = f.layout.margin
        px = (f.layout.height or 450) - (60 if m.t is None else m.t) - (60 if m.b is None else m.b)
        px = max(px * shrink, min(px, 130 * _rows(f)))
        width = (f.layout.meta or {}).get('auto_legend') if isinstance(f.layout.meta, dict) else None
        if width:
            f.update_layout(height=px + (m.t or 0) + (m.b or 0), legend=dict(orientation='v'))
            auto_legend(f, width)
        inner.append(px)
        shown = bool(entries[i]) and not (one_legend and i)
        on_top = shown and not beside[i] and (f.layout.legend.y or 0) >= 1
        wide = sum(7 * _text_length(e[0]) + 56 for e in dict.fromkeys(entries[i]))
        room = min(width or 680, 680) - 120            # width of the plot area, estimated
        lines = int(np.ceil(wide / room)) if on_top else 0
        # The heading shares the line of a short legend
        above.append((lines, 0 if lines == 1 and wide + 7.5 * _text_length(heads[i]) < room else 1 if lines else 0))
        over.append(18 if any(a.yref == 'paper' and a.y == 1 and a.yanchor == 'bottom'
                              for a in f.layout.annotations or ()) else 0)
    head = [24 + 24 * max(0, a[0] + a[1] - 1) + o for a, o in zip(above, over)]
    return dict(title=title, heads=heads, one_legend=one_legend, inner=inner, above=above, over=over,
                head=head)


def align_plans(plans: list):
    """Give figures that stand side by side the same heights, so that their frames line up."""
    if len({len(p_['inner']) for p_ in plans}) != 1:
        return
    for part in ('inner', 'head'):
        tallest = [max(v) for v in zip(*(p_[part] for p_ in plans))]
        for p_ in plans:
            p_[part] = list(tallest)


def combine_figures(figs: list, labels: list, scopes: list, time_axis: str = 'shared', starts=None,
                    duration: float = 0.0, plan: dict = None):
    """Several figures as one, one under another on the same page width.

    labels name the plots, scopes identify them for the limits a user sets. Plots with the same quantity on
    the horizontal axis share it. For time axes time_axis is 'shared', 'elapsed' (time since each of
    starts) or 'separate'. layout.meta['scopes'] tells which plot and row every y axis belongs to.
    plan: from layout_plan, when the heights were matched with another figure."""
    n = len(figs)
    plan = plan or layout_plan(figs, labels)
    if n == 1:
        fig, order = figs[0], sorted({t.yaxis or 'y' for t in figs[0].data}, key=lambda r: int(r[1:] or 1))
        meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
        b = 60 if fig.layout.margin.b is None else fig.layout.margin.b
        fig.update_layout(meta=dict(meta, scopes={y: f"{scopes[0]}#{j}" for j, y in enumerate(order)}, heads={}),
                          title_text=str(fig.layout.title.text or '').replace(SEP, ', '),
                          margin=dict(t=plan['head'][0]), height=plan['inner'][0] + plan['head'][0] + b)
        return fig

    title, heads, one_legend = (plan[k] for k in ('title', 'heads', 'one_legend'))
    inner, above, over, head_px = (plan[k] for k in ('inner', 'above', 'over', 'head'))
    x_titles = {list(f.select_xaxes())[-1].title.text or '' for f in figs}
    dates = all(_is_dates(t.x) for f in figs for t in f.data[:1])
    fixed = any(ax.scaleanchor for f in figs for ax in f.select_xaxes())
    shared = not fixed and (time_axis != 'separate' if dates else len(x_titles) == 1)
    unit, unit_s = elapsed_unit(duration)
    elapsed = dates and time_axis == 'elapsed' and starts is not None
    top, bottom = (44 if title else 14) + head_px[0], 56
    gaps = [head_px[i] + (12 if shared else 58) for i in range(1, n)]
    total = sum(inner) + sum(gaps)

    data, layout = [], dict(annotations=[], shapes=[], images=[])
    scope_of, head_of, tops, nx, ny, nl, y1 = {}, {}, [], 0, 0, 0, 1.0
    for i, f in enumerate(figs):
        y0 = max(0.0, y1 - inner[i] / total)      # rounding must not pass the edge
        tops.append(y1)
        fy = lambda v, lo=y0, hi=y1: lo + v * (hi - lo)
        d = f.to_plotly_json()
        lay = d['layout']

        def ref(r, dx=nx, dy=ny):
            """'x', 'y2' or 'x2 domain' with the number of the axis in the whole figure."""
            if not isinstance(r, str) or r[:1] not in 'xy' or r == 'paper':
                return r
            name, _, rest = r.partition(' ')
            k = int(name[1:] or 1) + (dx if name[0] == 'x' else dy)
            return f"{name[0]}{k if k > 1 else ''}" + (f" {rest}" if rest else '')
        to_x = (lambda x, start=starts[i]: _elapsed(_plain(x), start, unit_s)) if elapsed else (lambda x: x)

        x_axes = sorted((k for k in lay if k.startswith('xaxis')), key=lambda k: int(k[5:] or 1)) or ['xaxis']
        y_axes = sorted((k for k in lay if k.startswith('yaxis')), key=lambda k: int(k[5:] or 1)) or ['yaxis']
        for k in x_axes + y_axes:
            ax, axis = dict(lay.get(k) or {}), k[0]
            for link in ('anchor', 'matches', 'scaleanchor', 'overlaying'):
                if link in ax:
                    ax[link] = ref(ax[link])
            if axis == 'y':
                ax['domain'] = [fy(v) for v in ax.get('domain') or (0, 1)]
            elif shared:
                ax['matches'] = 'x'
                if not nx and k == 'xaxis':
                    del ax['matches']
                if not (i == n - 1 and k == x_axes[-1]):
                    ax['showticklabels'] = False
                    ax['title'] = dict(text='')
                elif elapsed:
                    ax['title'] = dict(ax.get('title') or {}, text=f"Time from the Start of Each Interval [{unit}]")
            new = ref(axis + k[5:])
            ax.setdefault('anchor', ref(('y' if axis == 'x' else 'x') + k[5:]))
            layout[f"{axis}axis{new[1:]}"] = ax
        own = sorted({t.get('legend') or 'legend' for t in d['data']}, key=lambda k: int(k[6:] or 1))
        number = {k: f"legend{nl + j + 1}" if nl + j else 'legend' for j, k in enumerate(own)}
        for t in d['data']:
            t.update({k: _plain(t[k]) for k in 'xyz' if isinstance(t.get(k), dict)})      # packed by to_plotly_json
            t['xaxis'], t['yaxis'] = ref(t.get('xaxis') or 'x'), ref(t.get('yaxis') or 'y')
            if elapsed and t.get('x') is not None:
                t['x'] = to_x(t['x'])
            if t['type'] == 'heatmap':
                bar = dict(t.get('colorbar') or {})
                bar['y'], bar['len'] = fy(bar.get('y', 0.5)), bar.get('len', 1) * (y1 - y0)
                t['colorbar'] = bar
            else:
                t['legend'] = number[t.get('legend') or 'legend']
                if one_legend:
                    t['legend'] = 'legend'
                    t['legendgroup'] = t.get('legendgroup') or t.get('name')
                    if i:
                        t['showlegend'] = False
                elif t.get('legendgroup'):
                    t['legendgroup'] = f"{i}/{t['legendgroup']}"
            if t['yaxis'] not in scope_of:
                scope_of[t['yaxis']] = f"{scopes[i]}#{sum(v.startswith(f'{scopes[i]}#') for v in scope_of.values())}"
                head_of[t['yaxis']] = heads[i]
            data.append(t)
        for kind in ('shapes', 'annotations', 'images'):
            for item in lay.get(kind) or ():
                item = dict(item)
                item.update(xref=item.get('xref') or 'x', yref=item.get('yref') or 'y')      # Plotly's defaults
                x_is_time = elapsed and not item['xref'].endswith(('domain', 'paper'))
                for k in ('y', 'y0', 'y1'):
                    if item['yref'] == 'paper' and item.get(k) is not None:
                        item[k] = fy(item[k])
                for k in ('x', 'x0', 'x1'):
                    if x_is_time and item.get(k) is not None:
                        item[k] = float(to_x([item[k]])[0])
                item['xref'], item['yref'] = ref(item['xref']), ref(item['yref'])
                layout[kind].append({k: v for k, v in item.items() if v is not None})
        # Heading and legend of the plot
        raise_ = 24 * above[i][0] if above[i][1] else 0
        layout['annotations'].append(dict(
            x=0, y=y1, xref='paper', yref='paper', xanchor='left', yanchor='bottom', yshift=2 + over[i] + raise_,
            text=heads[i], showarrow=False, font=dict(size=13, color='black')))
        if not (one_legend and i):
            for k in own:
                leg = dict(lay.get(k) or {})
                y = leg.get('y')
                y = 1.0 if y is None else y
                leg['tracegroupgap'] = 0
                leg['y'] = y1 + (3 + over[i]) / total if y >= 1 and not _beside(f) else fy(y)
                layout[number[k]] = leg
        nl += len(own)
        nx, ny = nx + len(x_axes), ny + len(y_axes)
        if i < n - 1:
            y1 = y0 - gaps[i] / total

    if shared:       # fixed ranges of a shared axis: one that holds them all
        axes = [v for k, v in layout.items() if k.startswith('xaxis')]
        ranges = [a_.get('range') for a_ in axes]
        given = [r for r in ranges if r is not None and None not in r]
        for a_ in axes:
            a_.pop('range', None)
            if len(given) == len(ranges):
                a_['range'] = [min(r[0] for r in given), max(r[1] for r in given)]
    height = round(total + top + bottom)
    margins = [f.layout.margin for f in figs]
    layout.update(
        plot_bgcolor='white', paper_bgcolor='white', height=height, hovermode=figs[0].layout.hovermode,
        font=FONT,
        margin=dict(l=max(m.l or 80 for m in margins), r=max(m.r or 30 for m in margins), t=top, b=bottom),
        meta=dict(scopes=scope_of, heads=head_of, elapsed=elapsed, tops=tops),
        title=dict(text=title, font=dict(size=17, color='black'), x=0.02, y=1 - 22 / height, yanchor='middle'))
    if any(f.layout.width for f in figs):
        layout['width'] = max(f.layout.width or 0 for f in figs)
    if figs[0].layout.bargap is not None:
        layout['bargap'] = figs[0].layout.bargap
    if all(f.layout.showlegend is False for f in figs):
        layout['showlegend'] = False
    return go.Figure(dict(data=data, layout=layout))
