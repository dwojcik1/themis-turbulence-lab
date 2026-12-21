"""
plots.py - Publication-Quality Visualization Module
=====================================================
Plotly-based visualization with LaTeX labels for scientific publications.
"""

import warnings
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from typing import Optional, List, Dict, Any

# Grid color - very light grey (matches TS plots)
GRID_COLOR = '#E5E5E5'

# Plotly config for high-resolution PNG export
PLOTLY_CONFIG = {
    'toImageButtonOptions': {
        'format': 'png',
        'filename': 'themis_time_series',
        'height': 800,
        'width': 1400,
        'scale': 2  # 2x resolution for publication quality
    },
    'displayModeBar': True,
    'displaylogo': False,
    'modeBarButtonsToRemove': ['lasso2d', 'select2d']
}

# PSD plot config with editable shapes for interactive frequency selection
PSD_CONFIG = {
    'toImageButtonOptions': {
        'format': 'png',
        'filename': 'themis_psd',
        'height': 800,
        'width': 800,
        'scale': 2
    },
    'displayModeBar': True,
    'displaylogo': False,
    'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
    'editable': False,  # Disable editable to prevent "Click to enter title" artifacts
    'edits': {
        'shapePosition': False, 
    }
}


@st.cache_data(show_spinner=False)
def plot_time_series(df, meta, title=None):
    """
    Unified "Publication-Standard" Time Series Plot.
    
    Args:
        df: DataFrame (index=Epoch)
        meta: Dict with keys 'label', 'unit', 'type'
              example: {'label': 'B', 'unit': '[nT]', 'type': 'vector'}
    """
    fig = go.Figure()

    # --- 1. Trace Generation ---
    # --- 1. Trace Generation ---
    if meta['type'] == 'vector':
        # Mapping rules for generic vector components
        # We look for x, y, z OR l, m, n and total magnitude columns
        cols = df.columns
        
        # Check for LMN first (since it's a specific mode)
        l_col = next((c for c in cols if c.endswith('L')), None)
        m_col = next((c for c in cols if c.endswith('M')), None)
        n_col = next((c for c in cols if c.endswith('N')), None)
        
        # Check for Standard XYZ
        x_col = next((c for c in cols if c.lower().endswith('x') or c.lower() == 'x'), None)
        y_col = next((c for c in cols if c.lower().endswith('y') or c.lower() == 'y'), None)
        z_col = next((c for c in cols if c.lower().endswith('z') or c.lower() == 'z'), None)
        
        tot_col = next((c for c in cols if c.lower() in ['tot', 'bt', 'vt', 'et', 'mag', 't']), None)

        # Plot LMN if present
        if l_col and m_col and n_col:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[l_col], mode='lines',
                name=f"{meta['label']}_L",
                line=dict(color="#1f77b4", width=1.5) # Blue
            ))
            fig.add_trace(go.Scatter(
                x=df.index, y=df[m_col], mode='lines',
                name=f"{meta['label']}_M",
                line=dict(color="#2ca02c", width=1.5) # Green
            ))
            fig.add_trace(go.Scatter(
                x=df.index, y=df[n_col], mode='lines',
                name=f"{meta['label']}_N",
                line=dict(color="#d62728", width=1.5) # Red
            ))
            
        # Fallback to XYZ
        elif x_col:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[x_col], mode='lines',
                name=f"{meta['label']}_x",
                line=dict(color="#1f77b4", width=1.5)
            ))
            if y_col:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df[y_col], mode='lines',
                    name=f"{meta['label']}_y",
                    line=dict(color="#2ca02c", width=1.5)
                ))
            if z_col:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df[z_col], mode='lines',
                    name=f"{meta['label']}_z",
                    line=dict(color="#d62728", width=1.5)
                ))
        
        if tot_col:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[tot_col], mode='lines',
                name=f"|{meta['label']}|",
                line=dict(color="#000000", width=2, dash='solid')
            ))

    elif meta['type'] == 'scalar':
        # One trace per column (e.g. T_par and T_perp); a single column keeps purple
        scalar_colors = ["#000000", "#d62728", "#1f77b4", "#2ca02c"]
        for i, col in enumerate(df.columns):
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], mode='lines',
                name=meta['label'] if len(df.columns) == 1 else str(col),
                line=dict(color=scalar_colors[i % len(scalar_colors)], width=1.5)
            ))

    # --- 2. Styling & Layout (Strict "FGM Style") ---
    
    # Dynamic Y-Axis Label
    y_title = f"{meta['label']} {meta['unit']}"
    
    fig.update_layout(
        # Background
        plot_bgcolor='white',
        paper_bgcolor='white',
        
        # Font settings
        font=dict(family='Space Grotesk, sans-serif'),
        
        # Title
        title=dict(
            text=title or f"THEMIS {meta['label']} Time Series",
            font=dict(size=22, color='black'),
            x=0.05,
            y=0.95
        ),
        
        # Axes Labels
        xaxis=dict(
            title_text="Epoch [UTC]",
            title_font=dict(size=18, color='black'),
            tickfont=dict(size=14, color='black'),
            showgrid=True,
            gridcolor='#E5E5E5',
            # griddash='dash',  # Note: 'griddash' supported in newer Plotly versions
            zeroline=False
        ),
        yaxis=dict(
            title_text=y_title,
            title_font=dict(size=18, color='black'),
            tickfont=dict(size=14, color='black'),
            showgrid=True,
            gridcolor='#E5E5E5',
            # griddash='dash',
            zeroline=False
        ),
        
        # Legend
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1,
            font=dict(size=14, color='black')
        ),
        
        # Margins
        margin=dict(l=70, r=40, t=80, b=60),
        hovermode='x unified',
    )

    # Axis styling (standardized across all plots)
    fig.update_xaxes(
        griddash='dash',
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True,
        title_standoff=15
    )
    fig.update_yaxes(
        griddash='dash',
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True,
        title_standoff=15
    )

    return fig


# ============================================================================
# SPECTROGRAMS AND STACKED PANELS
# ============================================================================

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


def _log_ticks(lo: float, hi: float):
    """1-2-5 ticks for a log axis, so a narrow energy range is labelled in full numbers."""
    if not (lo > 0 and hi > lo):
        return None
    ticks = [m * 10.0 ** k for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
             for m in (1, 2, 5)]
    return [t for t in ticks if lo * 0.8 <= t <= hi * 1.25]


@st.cache_data(show_spinner=False)
def plot_spectrogram(df, title=None, unit='', energy_unit='keV', label='Flux', max_cols: int = 1500):
    """Energy-time spectrogram: log10 of flux, energy on a log axis, rainbow colour scale."""
    energies = np.asarray(df.attrs.get('energies') or np.arange(df.shape[1]), dtype=np.float64)
    times, values = _bin_time(df, max_cols)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.log10(np.where(values > 0, values, np.nan)).T
    finite = z[np.isfinite(z)]
    zmin, zmax = (np.percentile(finite, [1, 99.5]) if finite.size else (0, 1))
    order = np.argsort(energies)
    energies, z = energies[order], z[order]

    tick_vals = np.arange(np.floor(zmin), np.ceil(zmax) + 1)
    fig = go.Figure(go.Heatmap(
        x=times, y=energies, z=z, zmin=zmin, zmax=zmax,
        colorscale='Turbo', zsmooth=False, hoverongaps=False,
        colorbar=dict(
            title=dict(text=unit, side='right', font=dict(size=14, color='black')),
            tickvals=tick_vals, ticktext=[f"10<sup>{int(t)}</sup>" for t in tick_vals],
            tickfont=dict(size=13, color='black'), outlinecolor='black', outlinewidth=1,
            thickness=18,
        ),
        hovertemplate=f"%{{x}}<br>%{{y:.3g}} {energy_unit}<br>log₁₀ {label} %{{z:.2f}}<extra></extra>",
    ))
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        font=dict(family='Space Grotesk, sans-serif'),
        title=dict(text=title or label, font=dict(size=22, color='black'), x=0.05, y=0.95),
        xaxis=dict(title_text="Epoch [UTC]", title_font=dict(size=18, color='black'),
                   tickfont=dict(size=14, color='black')),
        yaxis=dict(title_text=f"Energy [{energy_unit}]", type='log',
                   tickvals=_log_ticks(np.nanmin(energies), np.nanmax(energies)),
                   title_font=dict(size=18, color='black'), tickfont=dict(size=14, color='black')),
        margin=dict(l=80, r=40, t=80, b=60), height=520,
    )
    fig.update_xaxes(showline=True, linewidth=1, linecolor='black', mirror=True, ticks='outside', showgrid=False)
    fig.update_yaxes(showline=True, linewidth=1, linecolor='black', mirror=True, ticks='outside', showgrid=False)
    return fig


COMPONENT_COLORS = ['#1f77b4', '#2ca02c', '#d62728', '#000000']


def plot_stack(panels: List[Dict[str, Any]], title: str = '', max_cols: int = 1500,
               shade: Optional[tuple] = None):
    """Panels stacked on one shared time axis.

    Each panel is a dict with 'ytitle' and either
      kind='lines': 'traces' = [(name, x, y, color)], optional 'log'
      kind='spectrogram': 'df' (energy columns, attrs energies), 'unit', 'energy_unit', 'label'
    shade: optional (start, end) to highlight on every panel.
    """
    from plotly.subplots import make_subplots
    n = len(panels)
    gap = 0.012 if n > 4 else 0.02
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=gap)
    height_each = (1.0 - gap * (n - 1)) / n
    legend_names = set()

    for i, panel in enumerate(panels, start=1):
        if panel['kind'] == 'spectrogram':
            df = panel['df']
            energies = np.asarray(df.attrs.get('energies') or np.arange(df.shape[1]), dtype=np.float64)
            times, values = _bin_time(df, max_cols)
            with np.errstate(divide='ignore', invalid='ignore'):
                z = np.log10(np.where(values > 0, values, np.nan)).T
            finite = z[np.isfinite(z)]
            zmin, zmax = (np.percentile(finite, [1, 99.5]) if finite.size else (0, 1))
            order = np.argsort(energies)
            energies, z = energies[order], z[order]
            # Colour bar beside its own panel: domain of row i counted from the top
            top = 1.0 - (i - 1) * (height_each + gap)
            tick_vals = np.arange(np.floor(zmin), np.ceil(zmax) + 1)
            fig.add_trace(go.Heatmap(
                x=times, y=energies, z=z, zmin=zmin, zmax=zmax, colorscale='Turbo',
                zsmooth=False, hoverongaps=False, showlegend=False,
                colorbar=dict(y=top - height_each / 2, len=height_each * 0.95, thickness=12,
                              title=dict(text=panel.get('unit', ''), side='right', font=dict(size=11, color='black')),
                              tickvals=tick_vals, ticktext=[f"10<sup>{int(t)}</sup>" for t in tick_vals],
                              tickfont=dict(size=11, color='black'), outlinecolor='black', outlinewidth=1),
                hovertemplate=f"%{{x}}<br>%{{y:.3g}} {panel.get('energy_unit', '')}"
                              f"<br>log₁₀ {panel.get('label', '')} %{{z:.2f}}<extra></extra>",
            ), row=i, col=1)
            fig.update_yaxes(type='log', tickvals=_log_ticks(np.nanmin(energies), np.nanmax(energies)),
                             row=i, col=1)
        else:
            for name, x, y, color in panel['traces']:
                fig.add_trace(go.Scattergl(
                    x=x, y=y, mode='lines', name=name, legendgroup=name,
                    showlegend=name not in legend_names and panel.get('legend', True),
                    line=dict(color=color, width=1.2),
                ), row=i, col=1)
                legend_names.add(name)
            if panel.get('log'):
                fig.update_yaxes(type='log', row=i, col=1)
        fig.update_yaxes(title_text=panel['ytitle'], title_font=dict(size=13, color='black'),
                         tickfont=dict(size=11, color='black'), row=i, col=1)
        if shade:
            fig.add_vrect(x0=shade[0], x1=shade[1], fillcolor='rgba(0,0,0,0.06)', line_width=0, row=i, col=1)

    # Room above the panels for a legend that wraps (estimated at a 550 px wide plot)
    rows = max(1, int(np.ceil(sum(8 * len(str(k)) + 50 for k in legend_names) / 550)))
    top = 70 + 22 * rows
    height = max(360, 170 * n + 20 + top)
    fig.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        font=dict(family='Space Grotesk, sans-serif'),
        title=dict(text=title, font=dict(size=20, color='black'), x=0.05, y=1 - 28 / height, yanchor='middle'),
        height=height, hovermode='x',
        legend=dict(orientation='h', yanchor='bottom', y=1 + 8 / (height - top - 50), xanchor='right', x=1,
                    bgcolor='rgba(255,255,255,0)', font=dict(size=12, color='black')),
        margin=dict(l=80, r=40, t=top, b=50),
    )
    fig.update_xaxes(showline=True, linewidth=1, linecolor='black', mirror=True, ticks='outside',
                     showgrid=False, tickfont=dict(size=12, color='black'))
    fig.update_yaxes(showline=True, linewidth=1, linecolor='black', mirror=True, ticks='outside',
                     showgrid=False, zeroline=False)
    fig.update_xaxes(title_text="Epoch [UTC]", title_font=dict(size=14, color='black'), row=n, col=1)
    return fig


# =============================================================================
# LEGEND PLACEMENT
# =============================================================================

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
    try:
        return _auto_legend(fig, width, max_points)
    except Exception:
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
    box_w = (max(len(n) for n in names) * fs * 0.6 + 50) / pw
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
            # include the line between samples
            xm, ym = (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2
            x, y = np.concatenate([x, xm]), np.concatenate([y, ym])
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


# =============================================================================
# SHARED STYLE
# =============================================================================

def lab_style(fig, height=480, xtitle='', ytitle='', logx=False, logy=False, title=''):
    """White publication style used across the analysis pages."""
    axis = dict(showline=True, linewidth=1, linecolor='black', mirror=True, ticks='outside',
                showgrid=True, gridcolor=GRID_COLOR, tickfont=dict(size=13, color='black'),
                title_font=dict(size=15, color='black'), zeroline=False)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=height,
                      font=dict(family='Space Grotesk, sans-serif', color='black'),
                      title=dict(text=title, font=dict(size=18, color='black'), x=0.02, y=0.97) if title
                      else dict(text=''),
                      margin=dict(l=80, r=30, t=60 if title else 30, b=60), hovermode='closest',
                      legend=dict(font=dict(size=13, color='black')))
    fig.update_xaxes(**axis, title_text=xtitle)
    fig.update_yaxes(**axis, title_text=ytitle)
    if logx:
        fig.update_xaxes(type='log', exponentformat='power', dtick=1,
                         minor=dict(ticks='outside', ticklen=3, showgrid=False))
    if logy:
        fig.update_yaxes(type='log', exponentformat='power', dtick=1,
                         minor=dict(ticks='outside', ticklen=3, showgrid=False))
    return fig


RANGE_COLORS = ['#d62728', '#2ca02c', '#1f77b4', '#9467bd', '#ff7f0e']


def psd_ranges_plot(frequencies, power, psd_units: str, fits: List[Dict[str, Any]],
                    scales: List[tuple] = (), title: str = '', show_refs: bool = False):
    """PSD on log-log axes with non-overlapping fitted ranges and optional scale markers.

    fits: [{'lo','hi','alpha','err','amp','name'}] in frequency order.
    scales: [(label, f)] drawn as dotted vertical lines.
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
    fig.add_trace(go.Scatter(x=f, y=p, mode='lines', name='PSD', line=dict(color='black', width=1.8),
                             hovertemplate='f = %{x:.3g} Hz<br>PSD = %{y:.3g}<extra></extra>'))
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
                                 name=f"{fit['name']}: α = {fit['alpha']:.2f} ± {fit['err']:.2f}",
                                 line=dict(color=c, width=3)))
        fm = np.sqrt(fit['lo'] * fit['hi'])
        fig.add_annotation(x=np.log10(fm), y=np.log10(fit['amp'] * fm ** fit['alpha']), yshift=22,
                           text=f"<b>{fit['alpha']:.2f}</b>", showarrow=False,
                           font=dict(size=14, color=c), bgcolor='rgba(255,255,255,0.85)')
    shown = sorted((sf, lbl) for lbl, sf in scales if np.isfinite(sf) and f[0] <= sf <= f[-1])
    prev, lvl = None, 0
    for sf, lbl in shown:
        lvl = lvl + 1 if prev is not None and np.log10(sf) - np.log10(prev) < 0.15 else 0
        prev = sf
        fig.add_shape(type='line', xref='x', yref='paper', x0=sf, x1=sf, y0=0, y1=1,
                      line=dict(color='#555', width=1, dash='dot'))
        fig.add_annotation(x=np.log10(sf), y=0, xref='x', yref='paper', text=lbl, showarrow=False,
                           xanchor='left', yanchor='bottom', xshift=3, yshift=4 + 17 * lvl,
                           bgcolor='rgba(255,255,255,0.85)', font=dict(size=13, color='#222'))
    lab_style(fig, height=640, xtitle='Frequency [Hz]', ytitle=f'PSD [{psd_units}]', logx=True, logy=True,
              title=title)
    fig.update_layout(width=None, hovermode='x unified')
    fig.update_xaxes(range=[np.log10(f[0]), np.log10(f[-1])])
    return auto_legend(fig, width=1000)


def wavelet_figure(times, freqs, power, coi, series=None, series_label='', unit='', psd_units='',
                   hlines: List[tuple] = (), title='', normalize=False, max_cols=1500):
    """Time series (optional) above a Morlet wavelet spectrogram with the cone of influence."""
    from plotly.subplots import make_subplots
    n = power.shape[1]
    step = max(1, int(np.ceil(n / max_cols)))
    t = times[::step]
    pw = power[:, :n - n % step].reshape(len(freqs), -1, step).mean(axis=2) if step > 1 else power
    if n % step and step > 1:
        pw = np.concatenate([pw, power[:, n - n % step:].mean(axis=1, keepdims=True)], axis=1)
    t = t[:pw.shape[1]]
    if normalize:
        pw = pw / np.nanmean(power, axis=1, keepdims=True)
    with np.errstate(divide='ignore'):
        z = np.log10(pw)
    fin = z[np.isfinite(z)]
    zmin, zmax = (np.percentile(fin, [2, 99.8]) if fin.size else (0, 1))
    rows = 2 if series is not None else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.32, 0.68] if rows == 2 else [1])
    r = 1
    if series is not None:
        for (name, y, color) in series:
            fig.add_trace(go.Scattergl(x=y.index, y=y.to_numpy(), mode='lines', name=name,
                                       line=dict(color=color, width=1)), row=1, col=1)
        fig.update_yaxes(title_text=f"{series_label}<br>[{unit}]" if unit else series_label, row=1, col=1)
        r = 2
    cbar_title = 'log₁₀ P / ⟨P⟩' if normalize else f'log₁₀ PSD<br>[{psd_units}]'
    tick_vals = np.arange(np.floor(zmin), np.ceil(zmax) + 1)
    fig.add_trace(go.Heatmap(x=t, y=freqs, z=z, zmin=zmin, zmax=zmax, colorscale='Turbo', zsmooth=False,
                             showlegend=False,
                             colorbar=dict(title=dict(text=cbar_title, side='right', font=dict(size=12, color='black')),
                                           len=0.66 if rows == 2 else 1, y=0.34 if rows == 2 else 0.5,
                                           thickness=14, tickfont=dict(size=11, color='black'),
                                           tickvals=None if normalize else tick_vals,
                                           ticktext=None if normalize else [f"10<sup>{int(v)}</sup>" for v in tick_vals]),
                             hovertemplate='%{x}<br>f = %{y:.3g} Hz<br>%{z:.2f}<extra></extra>'), row=r, col=1)
    coi_t = times[::step][:len(t)]
    coi_f = np.maximum(coi[::step][:len(t)], freqs.min())
    fig.add_trace(go.Scatter(x=list(coi_t) + [coi_t[-1], coi_t[0]], y=list(coi_f) + [freqs.min()] * 2,
                             fill='toself', fillcolor='rgba(255,255,255,0.55)', line=dict(color='white', width=1),
                             mode='lines', name='Cone of influence', hoverinfo='skip', showlegend=False),
                  row=r, col=1)
    for lbl, hf in hlines:
        if freqs.min() <= hf <= freqs.max():
            fig.add_shape(type='line', xref='x domain', yref=f'y{r if r > 1 else ""}', x0=0, x1=1, y0=hf, y1=hf,
                          line=dict(color='white', width=1.2, dash='dash'), row=r, col=1)
            fig.add_annotation(x=1, xref='x domain', y=np.log10(hf), yref=f'y{r if r > 1 else ""}', text=lbl,
                               showarrow=False, xanchor='right', yanchor='bottom',
                               font=dict(color='white', size=13), row=r, col=1)
    fig.update_yaxes(type='log', title_text='Frequency [Hz]', range=[np.log10(freqs.min()), np.log10(freqs.max())],
                     exponentformat='power', row=r, col=1)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=620 if rows == 2 else 480,
                      font=dict(family='Space Grotesk, sans-serif', color='black'),
                      title=dict(text=title, font=dict(size=18, color='black'), x=0.02, y=0.98),
                      margin=dict(l=80, r=30, t=60, b=50),
                      legend=dict(orientation='h', x=1, y=1.0, xanchor='right', yanchor='bottom',
                                  font=dict(size=12, color='black')))
    fig.update_xaxes(showline=True, linewidth=1, linecolor='black', mirror=True, ticks='outside',
                     showgrid=False, tickfont=dict(size=12, color='black'))
    fig.update_yaxes(showline=True, linewidth=1, linecolor='black', mirror=True, ticks='outside',
                     showgrid=False, tickfont=dict(size=12, color='black'), title_font=dict(size=14, color='black'))
    fig.update_xaxes(title_text='Epoch [UTC]', title_font=dict(size=14, color='black'), row=r, col=1)
    return fig
