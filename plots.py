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

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

# Grid color - very light grey (matches TS plots)
GRID_COLOR = '#E5E5E5'

# Publication-quality layout defaults (matches time series plots)
PUBLICATION_LAYOUT = dict(
    # White background for visibility and clean export
    plot_bgcolor='white',
    paper_bgcolor='white',
    font=dict(color='black', family='Arial, sans-serif'),
    hovermode='x unified',
    # Legend inside plot, large font with border
    legend=dict(
        orientation='h',
        yanchor='top',
        y=0.98,
        xanchor='right',
        x=0.98,
        bgcolor='rgba(255,255,255,0.95)',
        bordercolor='rgba(0,0,0,0.3)',
        borderwidth=1,
        font=dict(size=12, color='black')
    ),
    margin=dict(l=70, r=40, t=80, b=60),
)

# Responsive layout defaults (legacy, for backwards compat)
RESPONSIVE_LAYOUT = dict(
    template='plotly_white',
    hovermode='x unified',
    legend=dict(
        orientation='h',
        yanchor='bottom',
        y=1.02,
        xanchor='right',
        x=1,
        font=dict(size=11)
    ),
    margin=dict(l=50, r=20, t=50, b=40),
    autosize=True
)

# Publication-standard B-field colors (JGR/GRL style)
BFIELD_COLORS = {
    'Bx': '#1f77b4',   # Blue
    'By': '#2ca02c',   # Green
    'Bz': '#d62728',   # Red  
    'Bt': '#000000',   # Black
    'B0': '#1f77b4',
    'B1': '#2ca02c',
    'B2': '#d62728',
    'B3': '#000000',
    'BL': '#1f77b4',   # Max Variance (Blue)
    'BM': '#2ca02c',   # Intermediate (Green)
    'BN': '#d62728',   # Min Variance (Red)
}

# Velocity field colors (same scheme)
VELOCITY_COLORS = {
    'Vx': '#1f77b4',   # Blue
    'Vy': '#2ca02c',   # Green
    'Vz': '#d62728',   # Red  
    'Vt': '#000000',   # Black
    'V0': '#1f77b4',
    'V1': '#2ca02c',
    'V2': '#d62728',
    'V3': '#000000',
    'VL': '#1f77b4',
    'VM': '#2ca02c',
    'VN': '#d62728',
}

# Electric field colors (same scheme)
EFIELD_COLORS = {
    'Ex': '#1f77b4',   # Blue
    'Ey': '#2ca02c',   # Green
    'Ez': '#d62728',   # Red  
    'Et': '#000000',   # Black
}

# Position/ephemeris colors
POSITION_COLORS = {
    'X': '#1f77b4',    # Blue
    'Y': '#2ca02c',    # Green
    'Z': '#d62728',    # Red  
    'R': '#000000',    # Black
}

# Scalar data color (for density, flux, current)
SCALAR_COLOR = '#9467bd'  # Purple

# Instrument unit mapping
INSTRUMENT_UNITS = {
    'fgm': 'nT',
    'scm': 'nT',

    'edp': 'mV/m',
    'edi': 'mV/m',
    'fpi_velocity': 'km/s',
    'fpi_density': 'cm⁻³',
    'hpca': 'cm⁻³',
    'feeps': '1/(cm² s sr keV)',

    'mec': 'km',

}


@st.cache_data(show_spinner=False)
def plot_magnetic_field(
    df,
    title: str = "Magnetic Field",
    height: int = 550,
    show_grid: bool = True
):
    """
    Create publication-quality unified magnetic field plot (JGR/GRL style).
    
    White background ensures visibility of black |B| trace and clean PNG export.
    
    Colors:
    - Bx: Blue (#1f77b4)
    - By: Green (#2ca02c)  
    - Bz: Red (#d62728)
    - |B|: Black (#000000)
    
    Args:
        df: DataFrame with DatetimeIndex and columns Bx, By, Bz, Bt
        title: Dynamic title string
        height: Plot height in pixels
        show_grid: Whether to show grid lines
    
    Returns:
        Tuple of (Figure, config_dict) for st.plotly_chart
    """
    fig = go.Figure()
    
    # HTML subscript labels for legend (LaTeX unreliable in Streamlit)
    label_map = {
        'Bx': 'B<sub>x</sub>',
        'By': 'B<sub>y</sub>',
        'Bz': 'B<sub>z</sub>',
        'Bt': '|<b>B</b>|',
        'B0': 'B<sub>x</sub>',
        'B1': 'B<sub>y</sub>',
        'B2': 'B<sub>z</sub>',
        'B3': '|<b>B</b>|',
        'BL': 'B<sub>L</sub>',
        'BM': 'B<sub>M</sub>',
        'BN': 'B<sub>N</sub>',
    }

    
    # Plot each component with standardized colors
    for col in df.columns:
        color = BFIELD_COLORS.get(col, COLORS[0])
        label = label_map.get(col, col)
        
        # Use thick line for magnitude, thinner for components
        width = 2.5 if col in ['Bt', 'B3'] else 1.8
        
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df[col].values,
            mode='lines',
            name=label,
            line=dict(color=color, width=width),
            hovertemplate=f'{label}: %{{y:.3f}} nT<extra></extra>'
        ))
    
    # Publication-quality WHITE THEME layout
    fig.update_layout(
        # Force white background for visibility and clean export
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='black', family='Arial, sans-serif'),
        
        # Large, bold title with LaTeX
        title=dict(
            text=title,
            font=dict(size=20, color='black'),
            x=0.5,
            xanchor='center',
            y=0.95
        ),
        
        # Axis titles - plain text X-axis, LaTeX Y-axis
        xaxis_title=dict(
            text="Epoch [UTC]",
            font=dict(size=16, color='black')
        ),
        yaxis_title=dict(
            text=r"<b>B</b> [nT]",
            font=dict(size=16, color='black')
        ),

        
        height=height,
        hovermode='x unified',
        
        # Legend inside plot, large font
        legend=dict(
            orientation='h',
            yanchor='top',
            y=0.98,
            xanchor='right',
            x=0.98,
            bgcolor='rgba(255,255,255,0.95)',
            bordercolor='rgba(0,0,0,0.3)',
            borderwidth=1,
            font=dict(size=14, color='black')
        ),
        
        margin=dict(l=70, r=40, t=80, b=60),
    )
    
    # Grid styling - very light grey
    grid_color = '#E5E5E5'  # Light grey
    
    fig.update_xaxes(
        showgrid=show_grid,
        gridcolor=grid_color,
        gridwidth=1,
        tickfont=dict(size=13, color='black'),
        tickformat='%H:%M:%S',
        title_standoff=15,
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True
    )
    
    fig.update_yaxes(
        showgrid=show_grid,
        gridcolor=grid_color,
        gridwidth=1,
        tickfont=dict(size=13, color='black'),
        title_standoff=15,
        zeroline=True,
        zerolinecolor='rgba(0,0,0,0.3)',
        zerolinewidth=1.5,
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True
    )
    
    # Range slider for time navigation
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.04))
    
    return fig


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
def plot_velocity_field(
    df,
    title: str = "Bulk Velocity",
    species: str = "ion",
    height: int = 500,
    show_grid: bool = True
):
    """
    Create publication-quality velocity field plot for FPI data.
    
    Same color scheme as magnetic field:
    - Vx: Blue (#1f77b4)
    - Vy: Green (#2ca02c)  
    - Vz: Red (#d62728)
    - |V|: Black (#000000)
    
    Args:
        df: DataFrame with DatetimeIndex and columns Vx, Vy, Vz, Vt
        title: Dynamic title string
        species: 'ion' or 'electron' for appropriate labeling
        height: Plot height in pixels
        show_grid: Whether to show grid lines
    
    Returns:
        Plotly Figure object
    """
    fig = go.Figure()
    
    # HTML subscript labels for legend
    label_map = {
        'Vx': 'V<sub>x</sub>',
        'Vy': 'V<sub>y</sub>',
        'Vz': 'V<sub>z</sub>',
        'Vt': '|<b>V</b>|',
        'V0': 'V<sub>x</sub>',
        'V1': 'V<sub>y</sub>',
        'V2': 'V<sub>z</sub>',
        'V3': '|<b>V</b>|',
        'VL': 'V<sub>L</sub>',
        'VM': 'V<sub>M</sub>',
        'VN': 'V<sub>N</sub>',
    }
    
    # Plot each component
    for col in df.columns:
        color = VELOCITY_COLORS.get(col, COLORS[0])
        label = label_map.get(col, col)
        width = 2.5 if col in ['Vt', 'V3'] else 1.8
        
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df[col].values,
            mode='lines',
            name=label,
            line=dict(color=color, width=width),
            hovertemplate=f'{label}: %{{y:.1f}} km/s<extra></extra>'
        ))
    
    # Y-axis label based on species
    if species == 'electron':
        ylabel = '<b>V</b><sub>e</sub> [km/s]'
    else:
        ylabel = '<b>V</b><sub>i</sub> [km/s]'
    
    # Publication-quality WHITE THEME layout
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='black', family='Arial, sans-serif'),
        title=dict(
            text=title,
            font=dict(size=18, color='black'),
            x=0.5,
            xanchor='center',
            y=0.95
        ),
        xaxis_title=dict(
            text="Epoch [UTC]",
            font=dict(size=14, color='black')
        ),
        yaxis_title=dict(
            text=ylabel,
            font=dict(size=14, color='black')
        ),
        height=height,
        hovermode='x unified',
        legend=dict(
            orientation='h',
            yanchor='top',
            y=0.98,
            xanchor='right',
            x=0.98,
            bgcolor='rgba(255,255,255,0.95)',
            bordercolor='rgba(0,0,0,0.3)',
            borderwidth=1,
            font=dict(size=12, color='black')
        ),
        margin=dict(l=60, r=30, t=60, b=50),
    )
    
    # Grid styling
    grid_color = '#E5E5E5'
    
    fig.update_xaxes(
        showgrid=show_grid,
        gridcolor=grid_color,
        gridwidth=1,
        tickfont=dict(size=12, color='black'),
        tickformat='%H:%M:%S',
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True
    )
    
    fig.update_yaxes(
        showgrid=show_grid,
        gridcolor=grid_color,
        gridwidth=1,
        tickfont=dict(size=12, color='black'),
        zeroline=True,
        zerolinecolor='rgba(0,0,0,0.3)',
        zerolinewidth=1.5,
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True
    )
    
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.04))
    
    return fig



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


@st.cache_data(show_spinner=False)
def create_psd_plot(
    frequencies, 
    power, 
    title="Power Spectral Density",
    psd_units: str = r"nT²/Hz",
    fit1_range: tuple = None,
    fit2_range: tuple = None,
    show_reference_slopes: bool = True
):
    """
    Create publication-quality log-log PSD plot with dual fit support.
    
    Args:
        frequencies: Frequency array in Hz
        power: Power spectral density array
        title: Plot title
        psd_units: Y-axis units string
        fit1_range: Optional tuple (f_min, f_max) for first fit (displayed in red)
        fit2_range: Optional tuple (f_min, f_max) for second fit (displayed in green)
        show_reference_slopes: Whether to show Kolmogorov and Kinetic reference lines
    
    Returns:
        Tuple of (fig, alpha1, alpha2) where alphas are fitted slopes or None
    """
    fig = go.Figure()
    alpha1, alpha2 = None, None
    fit1_midpoint = None
    fit2_midpoint = None
    
    # Store PSD data - will be added LAST so fit lines render on top
    psd_trace = go.Scatter(
        x=frequencies, y=power, mode='lines', name='PSD',
        line=dict(color='#000000', width=2.2),
        hovertemplate='f=%{x:.3g} Hz<br>PSD=%{y:.3g}<extra></extra>'
    )
    
    # Reference slopes (optional) - add AFTER PSD for correct z-order
    ref_traces = []
    if show_reference_slopes and len(frequencies) > 2:
        f_pos = frequencies[frequencies > 0]
        if len(f_pos) > 0:
            f_min, f_max = f_pos.min(), f_pos.max()
            log_min = np.log10(f_min)
            log_max = np.log10(f_max)
            log_span = log_max - log_min
            # Regions: inertial (left), kinetic (mid-right), dissipation (far right)
            f_inertial_min = 10 ** (log_min + 0.05 * log_span)
            f_inertial_max = 10 ** (log_min + 0.55 * log_span)
            f_kinetic_min = 10 ** (log_min + 0.55 * log_span)
            f_kinetic_max = 10 ** (log_min + 0.90 * log_span)
            f_diss_min = 10 ** (log_min + 0.90 * log_span)
            f_diss_max = 10 ** (log_min + 0.99 * log_span)

            def _ref_segment(f_start, f_end, slope, label, dash):
                if f_start <= 0 or f_end <= 0 or f_end <= f_start:
                    return None
                f_ref = np.array([f_start, f_end])
                f_anchor = np.sqrt(f_start * f_end)
                p_anchor = np.interp(f_anchor, frequencies, power)
                p_ref = p_anchor * (f_ref / f_anchor) ** slope
                return go.Scatter(
                    x=f_ref, y=p_ref, mode='lines',
                    name=label,
                    line=dict(dash=dash, width=2, color='#888888'),
                    visible='legendonly'
                )

            # Kolmogorov -5/3 slope (inertial range)
            tr = _ref_segment(
                f_inertial_min, f_inertial_max, -5/3,
                'f⁻⁵ᐟ³ (Kolmogorov)', 'dash'
            )
            if tr is not None:
                ref_traces.append(tr)

            # Kinetic -8/3 slope (kinetic range)
            tr = _ref_segment(
                f_kinetic_min, f_kinetic_max, -8/3,
                'f⁻⁸ᐟ³ (Kinetic)', 'dot'
            )
            if tr is not None:
                ref_traces.append(tr)

            # Sub-ion range, slope about -2.8
            tr = _ref_segment(
                f_diss_min, f_diss_max, -2.8,
                'f<sup>−2.8</sup> (sub-ion)', 'dashdot'
            )
            if tr is not None:
                ref_traces.append(tr)
    
    # Helper function to compute fit and add to plot
    def add_fit_trace(fit_range, color, fit_name, fit_idx):
        if fit_range is None or len(frequencies) < 3:
            return None, None, None
            
        fit_f_min, fit_f_max = fit_range
        
        # Get data in the fit range
        mask = (frequencies >= fit_f_min) & (frequencies <= fit_f_max) & (frequencies > 0) & (power > 0)
        f_fit = frequencies[mask]
        p_fit = power[mask]
        
        if len(f_fit) < 3:
            return None, None, None
            
        # Linear fit in log-log space
        log_f = np.log10(f_fit)
        log_p = np.log10(p_fit)
        slope, intercept = np.polyfit(log_f, log_p, 1)
        
        # Generate fit line
        f_line = np.array([fit_f_min * 0.9, fit_f_max * 1.1])
        p_line = 10 ** (intercept + slope * np.log10(f_line))
        
        # Add shaded fit region (but NOT the trace - that's added later for z-order)
        rgba_color = f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.08)"
        fig.add_vrect(
            x0=fit_f_min, x1=fit_f_max,
            fillcolor=rgba_color,
            layer="below",
            line_width=0,
        )
        
        # Calculate midpoint for annotation
        mid_f = np.sqrt(fit_f_min * fit_f_max)
        mid_p = 10 ** (intercept + slope * np.log10(mid_f))
        
        return slope, (mid_f, mid_p), (f_line, p_line, color)
    
    # Compute fits first (but don't add traces yet)
    fit1_result = add_fit_trace(fit1_range, '#d62728', 'Fit 1', 1)
    fit2_result = add_fit_trace(fit2_range, '#2ca02c', 'Fit 2', 2)
    
    alpha1 = fit1_result[0] if fit1_result[0] else None
    fit1_midpoint = fit1_result[1] if fit1_result[0] else None
    alpha2 = fit2_result[0] if fit2_result[0] else None
    fit2_midpoint = fit2_result[1] if fit2_result[0] else None
    
    # Add PSD trace FIRST
    fig.add_trace(psd_trace)
    
    # Add reference slopes AFTER PSD so they render on top when enabled
    for tr in ref_traces:
        fig.add_trace(tr)

    
    # Add fit lines AFTER PSD so they render ON TOP
    if fit1_result[0] is not None:
        f_line, p_line, color = fit1_result[2]
        fig.add_trace(go.Scatter(
            x=f_line, y=p_line, mode='lines',
            name='Fit 1',
            line=dict(dash='solid', width=3, color=color),
            showlegend=False
        ))
    
    if fit2_result[0] is not None:
        f_line, p_line, color = fit2_result[2]
        fig.add_trace(go.Scatter(
            x=f_line, y=p_line, mode='lines',
            name='Fit 2',
            line=dict(dash='solid', width=3, color=color),
            showlegend=False
        ))
    
    # Add on-plot annotations for slopes
    if alpha1 is not None and fit1_midpoint is not None:
        fig.add_annotation(
            x=np.log10(fit1_midpoint[0]),
            y=np.log10(fit1_midpoint[1]) + 0.3,
            text=f"<b>α₁ = {alpha1:.2f}</b>",
            showarrow=False,
            font=dict(size=16, color='#d62728', family='Space Grotesk'),
            bgcolor='rgba(255,255,255,0.85)',
            bordercolor='#d62728',
            borderwidth=1,
            borderpad=4,
            xref='x', yref='y'
        )
    
    if alpha2 is not None and fit2_midpoint is not None:
        fig.add_annotation(
            x=np.log10(fit2_midpoint[0]),
            y=np.log10(fit2_midpoint[1]) + 0.3,
            text=f"<b>α₂ = {alpha2:.2f}</b>",
            showarrow=False,
            font=dict(size=16, color='#2ca02c', family='Space Grotesk'),
            bgcolor='rgba(255,255,255,0.85)',
            bordercolor='#2ca02c',
            borderwidth=1,
            borderpad=4,
            xref='x', yref='y'
        )
    
    # Y-axis label
    ylabel = f"PSD [{psd_units}]"
    
    # Publication-quality layout - SQUARE ASPECT RATIO
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='black', family='Space Grotesk, sans-serif'),
        hovermode='x unified',
        
        # Square dimensions
        width=700,
        height=700,
        
        # No title in the plot (use st.subheader instead)
        title=dict(text=""),  # None renders as "undefined" in Plotly 6
        
        xaxis=dict(
            title_text="Frequency [Hz]",
            title_font=dict(size=18, color='black'),
            tickfont=dict(size=14, color='black'),
            type='log',
            exponentformat='power',
            dtick=1,
            showgrid=True,
            gridcolor=GRID_COLOR,
            showline=True,
            linewidth=0.8,
            linecolor='#666666',
            mirror=True,
            minor=dict(ticks="outside", ticklen=4, showgrid=True, gridcolor="rgba(0,0,0,0.08)")
        ),
        
        yaxis=dict(
            title_text=ylabel,
            title_font=dict(size=18, color='black'),
            tickfont=dict(size=14, color='black'),
            type='log',
            exponentformat='power',
            dtick=1,
            showgrid=True,
            gridcolor=GRID_COLOR,
            showline=True,
            linewidth=0.8,
            linecolor='#666666',
            mirror=True,
            minor=dict(ticks="outside", ticklen=4, showgrid=True, gridcolor="rgba(0,0,0,0.08)")
        ),
        
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5,
            bgcolor='rgba(255,255,255,0.95)',
            bordercolor='rgba(0,0,0,0.2)',
            borderwidth=1,
            font=dict(size=13, color='black')
        ),
        
        margin=dict(l=80, r=40, t=60, b=80),
    )

    # Lock x-axis range to data (prevents legend/annotations from expanding range)
    f_pos = frequencies[frequencies > 0]
    if len(f_pos) > 0:
        f_min_plot = float(np.min(f_pos))
        f_max_plot = float(np.max(f_pos))
        if f_min_plot > 0 and f_max_plot > f_min_plot:
            fig.update_xaxes(range=[np.log10(f_min_plot), np.log10(f_max_plot)])
    
    return fig, alpha1, alpha2


@st.cache_data(show_spinner=False)
def create_pdf_plot(
    bin_centers, 
    density, 
    title="PDF",
    xlabel="Value",
    log_y=False, 
    height=400
):
    """Create publication-quality PDF histogram plot with optional Gaussian overlay."""
    fig = go.Figure()
    
    bin_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 1
    
    fig.add_trace(go.Bar(
        x=bin_centers, y=density, name='PDF', 
        marker_color=COLORS[0], opacity=0.75, 
        width=bin_width * 0.85,
        hovertemplate='Value=%{x:.3g}<br>Density=%{y:.3g}<extra></extra>'
    ))
    
    # Gaussian overlay
    if len(density) > 0:
        total = np.sum(density) * bin_width
        if total > 0:
            mean = np.sum(bin_centers * density * bin_width) / total
            var = np.sum((bin_centers - mean)**2 * density * bin_width) / total
            std = np.sqrt(var) if var > 0 else 1
            
            x_gauss = np.linspace(bin_centers.min(), bin_centers.max(), 100)
            y_gauss = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-(x_gauss - mean)**2 / (2 * std**2))
            
            fig.add_trace(go.Scatter(
                x=x_gauss, y=y_gauss, mode='lines', name='Gaussian',
                line=dict(color=COLORS[1], width=2, dash='dash')
            ))
    
    # Publication-quality layout (matches time series plots)
    fig.update_layout(
        **PUBLICATION_LAYOUT,
        title=dict(
            text=title,
            font=dict(size=18, color='black'),
            x=0.5,
            xanchor='center',
            y=0.95
        ),
        xaxis_title=dict(
            text=xlabel,
            font=dict(size=14, color='black')
        ),
        yaxis_title=dict(
            text="Probability Density",
            font=dict(size=14, color='black')
        ),
        height=height,
        bargap=0.05
    )
    
    # Axis styling (matches time series plots)
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        tickfont=dict(size=12, color='black'),
        title_standoff=15,
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True
    )
    
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        tickfont=dict(size=12, color='black'),
        title_standoff=15,
        showline=True,
        linewidth=1,
        linecolor='black',
        mirror=True
    )
    
    if log_y:
        fig.update_yaxes(type='log')
    
    return fig


def create_stats_display(stats) -> Dict[str, Any]:
    """Format statistics for display."""
    return {
        "Mean": f"{stats.mean:.6g}",
        "Median": f"{stats.median:.6g}",
        "Std Dev": f"{stats.std:.6g}",
        "Variance": f"{stats.variance:.6g}",
        "Skewness": f"{stats.skewness:.4f}",
        "Excess kurtosis": f"{stats.kurtosis:.4f}",
        "Min": f"{stats.min_val:.6g}",
        "Max": f"{stats.max_val:.6g}",
        "Samples": f"{stats.n_samples:,}",
        "NaN Count": f"{stats.n_nan:,}"
    }

# ============================================================================
# Orbit Visualization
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


PROBE_COLORS = {'1': '#000000', '2': '#d62728', '3': '#2ca02c', '4': '#1f77b4'}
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
                              title=dict(text=panel.get('unit', ''), side='right', font=dict(size=11)),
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
                             colorbar=dict(title=dict(text=cbar_title, side='right', font=dict(size=12)),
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
