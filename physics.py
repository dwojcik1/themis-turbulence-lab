"""
physics.py - Turbulence Analysis Engine
========================================
Pure mathematical functions for spectral analysis, statistics, and turbulence.
"""

import numpy as np
from typing import Tuple, Dict, Optional, Union
from dataclasses import dataclass
import streamlit as st


@dataclass
class PSDResult:
    """Container for Power Spectral Density results."""
    frequencies: np.ndarray
    power: np.ndarray
    sampling_frequency: float
    nperseg: int
    method: str = 'welch'


@dataclass
class PDFResult:
    """Container for Probability Density Function results."""
    bin_centers: np.ndarray
    density: np.ndarray
    bin_edges: np.ndarray
    n_samples: int
    n_bins: int


@dataclass
class StatisticsResult:
    """Container for statistical moments and descriptors."""
    mean: float
    median: float
    std: float
    variance: float
    skewness: float
    kurtosis: float
    min_val: float
    max_val: float
    n_samples: int
    n_nan: int


def clean_data(data: np.ndarray, fill_value: float = np.nan) -> Tuple[np.ndarray, int]:
    """
    Clean data by removing NaN and infinite values.
    
    Args:
        data: Input data array
        fill_value: Value to identify as invalid (default: np.nan)
        
    Returns:
        Tuple of (cleaned_data, number_of_removed_points)
    """
    # Create mask for valid data
    valid_mask = np.isfinite(data)
    
    if fill_value != np.nan:
        valid_mask &= (data != fill_value)
    
    n_removed = np.sum(~valid_mask)
    cleaned = data[valid_mask]
    
    return cleaned, n_removed


def _clean_data_and_time(
    data: np.ndarray,
    time_data: np.ndarray,
    fill_value: float = np.nan
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Clean data and time arrays together to keep alignment.
    """
    if data is None or time_data is None:
        raise ValueError("Data and time arrays are required for PSD.")
    # Ensure 1D arrays
    data = np.asarray(data).reshape(-1)
    time_data = np.asarray(time_data).reshape(-1)

    # Align lengths if needed
    n = min(len(data), len(time_data))
    data = data[:n]
    time_data = time_data[:n]

    valid_mask = np.isfinite(data)
    if fill_value != np.nan:
        valid_mask &= (data != fill_value)

    # Filter invalid time values
    if np.issubdtype(time_data.dtype, np.datetime64):
        # datetime64 can be NaT
        valid_mask &= ~np.isnat(time_data)
    else:
        valid_mask &= np.isfinite(time_data.astype(float))

    return data[valid_mask], time_data[valid_mask]


def _estimate_typical_dt(time_data: np.ndarray) -> float:
    """
    Estimate typical sampling interval, robust to gaps.
    """
    if len(time_data) < 2:
        raise ValueError("Need at least 2 time points")

    if np.issubdtype(time_data.dtype, np.datetime64):
        dt = np.diff(time_data).astype('timedelta64[ns]').astype(float) / 1e9
    else:
        dt = np.diff(time_data.astype(float))

    positive_dt = dt[dt > 0]
    if len(positive_dt) == 0:
        raise ValueError("Invalid time delta")

    # Use lower-quantile median to avoid large gaps
    q = np.quantile(positive_dt, 0.2)
    dt_core = positive_dt[positive_dt <= q] if np.any(positive_dt <= q) else positive_dt
    return float(np.median(dt_core))


def calculate_sampling_frequency(time_data: np.ndarray) -> float:
    """
    Calculate sampling frequency from time array.
    
    Args:
        time_data: Array of datetime64 values
        
    Returns:
        Sampling frequency in Hz
    """
    typical_dt = _estimate_typical_dt(time_data)
    if typical_dt <= 0:
        raise ValueError("Invalid time delta")
    return 1.0 / typical_dt


def _largest_contiguous_segment(
    time_data: np.ndarray,
    gap_factor: float = 5.0
) -> slice:
    """
    Return slice for the largest contiguous segment without large gaps.
    """
    if len(time_data) < 2:
        return slice(0, len(time_data))

    if np.issubdtype(time_data.dtype, np.datetime64):
        dt = np.diff(time_data).astype('timedelta64[ns]').astype(float) / 1e9
    else:
        dt = np.diff(time_data.astype(float))

    positive_dt = dt[dt > 0]
    if len(positive_dt) == 0:
        return slice(0, len(time_data))

    typical_dt = _estimate_typical_dt(time_data)
    gap_thresh = gap_factor * typical_dt

    # Identify segment boundaries where gaps are large
    gap_idxs = np.where(dt > gap_thresh)[0]
    if len(gap_idxs) == 0:
        return slice(0, len(time_data))

    # Build segments
    starts = np.concatenate(([0], gap_idxs + 1))
    ends = np.concatenate((gap_idxs + 1, [len(time_data)]))

    # Choose longest segment
    lengths = ends - starts
    max_idx = int(np.argmax(lengths))
    return slice(int(starts[max_idx]), int(ends[max_idx]))


# Not cached here: callers cache with the data hashed (see main.py).
# st.cache_data skips '_'-prefixed arguments, so caching this function
# returned one input's result for every other input.
def compute_psd_welch(
    _data: np.ndarray,
    _time_data: np.ndarray,
    fs_override: Optional[float] = None,
    nperseg: Optional[int] = None,
    noverlap: Optional[int] = None,
    window: str = 'hann',
    detrend: str = 'linear',
    scaling: str = 'density'
) -> PSDResult:
    """
    Compute PSD for spacecraft data, handling gaps by averaging PSDs of valid segments.
    """
    # 1. Clean NaNs (Basic cleanup) and keep time aligned
    from scipy import signal
    data = np.asarray(_data).reshape(-1)
    time_data = np.asarray(_time_data).reshape(-1)
    n = min(len(data), len(time_data))
    data = data[:n]
    time_data = time_data[:n]

    if np.issubdtype(time_data.dtype, np.datetime64):
        time_valid = ~np.isnat(time_data)
    else:
        time_valid = np.isfinite(time_data.astype(float))

    mask = np.isfinite(data) & time_valid
    clean_data = data[mask]
    clean_time = time_data[mask]

    if len(clean_data) < 16:
        raise ValueError("Insufficient data points.")

    # 2. Robust Sampling Frequency (Median Diff)
    # in Space Physics, always use median to ignore gaps/jitter
    if np.issubdtype(clean_time.dtype, np.datetime64):
        dt_array = np.diff(clean_time).astype('timedelta64[ns]').astype(float) / 1e9
    else:
        dt_array = np.diff(clean_time.astype(float))
    dt_array = dt_array[dt_array > 0]
    if len(dt_array) == 0:
        raise ValueError("Invalid time cadence.")
    dt_median = np.median(dt_array)
    fs = fs_override if fs_override and fs_override > 0 else (1.0 / dt_median)
    
    # 3. Gap Handling: Identify continuous segments
    # Define a gap threshold (e.g., 1.5x the sampling rate)
    gap_indices = np.where(dt_array > 1.5 * dt_median)[0]
    
    # Create slices for start/end of valid blocks
    segment_slices = []
    start_idx = 0
    for gap_idx in gap_indices:
        end_idx = gap_idx + 1  # +1 because diff is shorter by 1
        segment_slices.append(slice(start_idx, end_idx))
        start_idx = end_idx
    segment_slices.append(slice(start_idx, len(clean_data)))  # Last segment
    
    # 4. Set nperseg based on the longest segment (or user input)
    # We want a consistent frequency binning for all segments
    if nperseg is None:
        lengths = [s.stop - s.start for s in segment_slices]
        max_len = max(lengths)
        nperseg = min(max_len // 4, 4096)
        nperseg = max(nperseg, 64)  # Floor constraint
    
    if noverlap is None:
        noverlap = nperseg // 2
    
    psd_list = []
    
    # 5. Compute PSD for each valid segment
    for sl in segment_slices:
        segment_data = clean_data[sl]
        
        # Skip segments shorter than nperseg
        if len(segment_data) < nperseg:
            continue
        
        freqs, p_seg = signal.welch(
            segment_data,
            fs=fs,
            window=window,
            nperseg=nperseg,
            noverlap=noverlap,
            detrend=detrend,
            scaling=scaling
        )
        psd_list.append(p_seg)
    
    if not psd_list:
        raise ValueError(f"No contiguous data segments were long enough for nperseg={nperseg}")
    
    # 6. Average the PSDs (weighted by number of windows could be done, but simple mean is standard)
    # Note: signal.welch returns same freq bins if fs and nperseg are constant
    avg_power = np.mean(psd_list, axis=0)
    
    return PSDResult(
        frequencies=freqs,  # Frequencies are consistent across segments
        power=avg_power,
        sampling_frequency=fs,
        nperseg=nperseg,
        method='welch_multi_segment'
    )


def compute_pdf(
    _data: np.ndarray,
    n_bins: int = 50,
    range_sigma: float = 5.0,
    density: bool = True
) -> PDFResult:
    """
    Compute Probability Density Function using histogram.
    
    Args:
        data: 1D data array
        n_bins: Number of histogram bins
        range_sigma: Range in standard deviations from mean (for auto range)
        density: If True, normalize to probability density
        
    Returns:
        PDFResult with bin centers and density values
    """
    # Clean data
    clean, n_removed = clean_data(_data)
    
    if len(clean) < 10:
        raise ValueError(f"Insufficient data points: {len(clean)}")
    
    # Calculate range based on data statistics
    mean = np.mean(clean)
    std = np.std(clean)
    
    # Set range to ±range_sigma standard deviations
    data_min = np.min(clean)
    data_max = np.max(clean)
    
    # Use actual data range if it's narrower than sigma range
    bin_min = max(data_min, mean - range_sigma * std)
    bin_max = min(data_max, mean + range_sigma * std)
    
    # Compute histogram
    counts, bin_edges = np.histogram(
        clean,
        bins=n_bins,
        range=(bin_min, bin_max),
        density=density
    )
    
    # Calculate bin centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    return PDFResult(
        bin_centers=bin_centers,
        density=counts,
        bin_edges=bin_edges,
        n_samples=len(clean),
        n_bins=n_bins
    )





def compute_statistics(_data: np.ndarray) -> StatisticsResult:
    """
    Compute statistical moments and descriptors.
    
    Args:
        data: 1D data array
        
    Returns:
        StatisticsResult with mean, median, std, variance, skewness, kurtosis
    """
    if len(_data) == 0:
        return StatisticsResult(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    
    # Lazy import
    from scipy import stats

    # Count NaN before cleaning
    n_nan = np.sum(~np.isfinite(_data))
    
    # Clean data
    clean, _ = clean_data(_data)
    
    if len(clean) < 4:
        raise ValueError(f"Insufficient data points: {len(clean)}")
    
    return StatisticsResult(
        mean=float(np.mean(clean)),
        median=float(np.median(clean)),
        std=float(np.std(clean, ddof=1)),
        variance=float(np.var(clean, ddof=1)),
        skewness=float(stats.skew(clean)),
        kurtosis=float(stats.kurtosis(clean)),
        min_val=float(np.min(clean)),
        max_val=float(np.max(clean)),
        n_samples=len(clean),
        n_nan=int(n_nan)
    )


def fit_power_law(
    _x: np.ndarray,
    _y: np.ndarray,
    x_range: Optional[Tuple[float, float]] = None
) -> Tuple[float, float, float]:
    """
    Fit a power law y = A * x^alpha to data.
    
    Args:
        x: Independent variable (e.g., frequency)
        y: Dependent variable (e.g., PSD)
        x_range: Optional (min, max) range for fitting
        
    Returns:
        Tuple of (alpha, A, r_squared) where y = A * x^alpha
    """
    from scipy import stats
    # Filter to positive values
    mask = (_x > 0) & (_y > 0) & np.isfinite(_x) & np.isfinite(_y)
    
    if x_range is not None:
        mask &= (_x >= x_range[0]) & (_x <= x_range[1])
    
    x_fit = _x[mask]
    y_fit = _y[mask]
    
    if len(x_fit) < 3:
        raise ValueError("Insufficient data points for power law fit")
    
    # Linear regression in log-log space
    log_x = np.log10(x_fit)
    log_y = np.log10(y_fit)
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_y)
    
    alpha = slope
    A = 10 ** intercept
    r_squared = r_value ** 2
    
    return alpha, A, r_squared


def find_target_alpha_range(
    _frequencies: np.ndarray,
    _power: np.ndarray,
    target_alpha: float = -5/3,
    tolerance: float = 0.4,       # Relaxed tolerance
    min_bandwidth: float = 0.3    # Slightly shorter min bandwidth
) -> Tuple[float, float, float]:
    """
    Find the widest frequency range where the spectral slope matches target_alpha.
    
    Robust algorithm for space physics turbulence:
    1. Smooths the PSD in log-log space.
    2. Computes local slope gradient.
    3. Finds the longest contiguous region where specific slope is sustained.
    4. Fallback: Scans a fixed wide window (0.8 decade) to find best global match.
    
    Args:
        frequencies: Frequency array in Hz
        power: Power spectral density array
        target_alpha: Target spectral index (e.g. -1.67)
        tolerance: Allowed deviation from target slope (default 0.4)
        min_bandwidth: Minimum width of the fit in decades (default 0.3)
        
    Returns:
        Tuple of (f_min, f_max, fitted_alpha) for the best matching range.
    """
    from scipy import signal, stats
    # 1. Filter valid data
    mask = (_frequencies > 0) & (_power > 0) & np.isfinite(_frequencies) & np.isfinite(_power)
    f_valid = _frequencies[mask]
    p_valid = _power[mask]
    
    if len(f_valid) < 10:
        raise ValueError("Insufficient data points")
    
    log_f = np.log10(f_valid)
    log_p = np.log10(p_valid)
    
    # 2. Compute local slope using Savitzky-Golay (smooth derivative)
    window_len = min(len(log_f), 31)
    if window_len % 2 == 0: window_len -= 1
    if window_len < 5: return f_valid[0], f_valid[-1], -1.0
    
    local_slopes = signal.savgol_filter(log_p, window_length=window_len, polyorder=2, deriv=1, delta=np.mean(np.diff(log_f)))
    
    # 3. Identify regions where slope is within tolerance
    diff = np.abs(local_slopes - target_alpha)
    match_mask = diff <= tolerance
    
    best_segment = None
    best_width = -1.0
    
    # Check for contiguous matches
    if np.any(match_mask):
        match_indices = np.where(match_mask)[0]
        splits = np.where(np.diff(match_indices) > 1)[0] + 1
        segments = np.split(match_indices, splits)
        
        for seg in segments:
            if len(seg) < 10: continue
            
            f_start = f_valid[seg[0]]
            f_end = f_valid[seg[-1]]
            width_decades = np.log10(f_end) - np.log10(f_start)
            
            # Bonus score for being close to target (tie-breaker)
            # But primarily width
            if width_decades > best_width:
                best_width = width_decades
                best_segment = seg

    # 4. Result or Fallback
    if best_segment is not None and best_width >= min_bandwidth:
        # Found a good contiguous segment
        start_idx = best_segment[0]
        end_idx = best_segment[-1]
    else:
        # Fallback: "Sliding Decade" Search
        # Scan with a fixed width of ~0.8 decades (or max possible)
        total_decades = log_f[-1] - log_f[0]
        target_width = min(0.8, total_decades * 0.5) 
        
        best_err = np.inf
        start_idx, end_idx = 0, len(f_valid)-1
        
        # Scan indices
        min_pts_fallback = 15
        if len(f_valid) < min_pts_fallback:
             start_idx, end_idx = 0, len(f_valid)-1
        else:
            for i in range(len(f_valid) - min_pts_fallback):
                # Define window start
                f_start_val = log_f[i]
                
                # Find index corresponding to f_start_val + target_width
                target_log_end = f_start_val + target_width
                j = np.searchsorted(log_f, target_log_end)
                
                if j >= len(f_valid):
                    break
                    
                if (j - i) < min_pts_fallback:
                    continue
                
                # Fit this window
                slope, _, _, _, _ = stats.linregress(log_f[i:j], log_p[i:j])
                err = abs(slope - target_alpha)
                
                if err < best_err:
                    best_err = err
                    start_idx = i
                    end_idx = j

    # Final Return
    f_seg = f_valid[start_idx:end_idx]
    p_seg = p_valid[start_idx:end_idx]
    
    # Safety: ensure > 2 points
    if len(f_seg) < 3:
         # Extreme fallback
         return f_valid[0], f_valid[-1], -1.0
         
    fitted_alpha, _, _ = fit_power_law(f_seg, p_seg)
    return f_valid[start_idx], f_valid[end_idx-1] if end_idx < len(f_valid) else f_valid[-1], fitted_alpha


@st.cache_data(show_spinner=False)
def compute_pdf_robust(data_tuple: tuple, bins: int = 50) -> PDFResult:
    """
    Cached wrapper for PDF computation with strict shape validation.
    Prevents broadcasting errors by ensuring bin_centers and density match.
    """
    data = np.asarray(data_tuple)
    
    # Handle singular or empty data
    if len(data) == 0 or np.ptp(data) == 0:
        empty = np.array([])
        return PDFResult(
            bin_centers=empty,
            density=empty,
            bin_edges=empty,
            n_samples=len(data),
            n_bins=bins
        )

    # 1. Define strict edges to guarantee basic shape consistency
    min_val, max_val = data.min(), data.max()
    # Expand slightly to cover endpoints robustly
    bin_edges = np.linspace(min_val, max_val, bins + 1)
    
    # 2. Compute Histogram with fixed edges
    hist, _ = np.histogram(data, bins=bin_edges, density=True)
    
    # 3. Calculate Centers
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # Final sanity check (should always pass with linspace)
    if len(hist) != len(bin_centers):
        min_len = min(len(hist), len(bin_centers))
        hist = hist[:min_len]
        bin_centers = bin_centers[:min_len]
        bin_edges = bin_edges[:min_len+1]
        
    return PDFResult(
        bin_centers=bin_centers,
        density=hist,
        bin_edges=bin_edges,
        n_samples=len(data),
        n_bins=len(hist)
    )


@st.cache_data(show_spinner=False)
def cached_stats(data_tuple: tuple) -> StatisticsResult:
    """Cached wrapper for statistics."""
    data = np.asarray(data_tuple)
    return compute_statistics(data)


KDE_MAX_SAMPLES = 50_000


@st.cache_data(show_spinner=False)
def compute_kde(
    data: np.ndarray,
    kernel: str = 'gaussian',  # Kept for signature compatibility, but only gaussian is supported
    bandwidth: float = None,
    n_points: int = 200
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Kernel Density Estimation using scipy (lightweight).
    
    Args:
        data: 1D data array
        kernel: Ignored (scipy uses gaussian) - kept for API compatibility
        bandwidth: Bandwidth parameter (or None for scott/silverman)
        n_points: Number of points for the evaluation grid
        
    Returns:
        Tuple of (x_grid, density)
    """
    data_clean = data[np.isfinite(data)]
    if len(data_clean) == 0:
        return np.array([]), np.array([])
        
    min_val = data_clean.min()
    max_val = data_clean.max()
    range_val = max_val - min_val
    margin = range_val * 0.1
    x_grid = np.linspace(min_val - margin, max_val + margin, n_points)

    try:
        from scipy import stats
        # scipy gaussian_kde uses 'scott' or 'silverman' rule, or a scalar constant for bandwidth multiplier
        # mapping bandwidth to scipy format if provided as float (approximation)
        bw_method = bandwidth if bandwidth else 'scott'

        # Cost is O(N * n_points); fit on a fixed random subsample for large N.
        # The histogram PDF still uses every sample.
        sample = data_clean
        if len(sample) > KDE_MAX_SAMPLES:
            rng = np.random.default_rng(0)
            sample = rng.choice(sample, KDE_MAX_SAMPLES, replace=False)

        kde = stats.gaussian_kde(sample, bw_method=bw_method)
        density = kde(x_grid)
        return x_grid, density
        
    except Exception as e:
        # Fallback
        print(f"KDE Error: {e}")
        return np.array([]), np.array([])


# =============================================================================
# FOUR-SPACECRAFT GEOMETRY
# =============================================================================

_E = 1.602176634e-19       # C
_ME = 9.1093837015e-31     # kg
_MP = 1.67262192369e-27    # kg
_MU0 = 1.25663706212e-6    # H/m
_EPS0 = 8.8541878128e-12   # F/m
_C = 299792458.0           # m/s


def plasma_parameters(b_nt: float, n_i: float, n_e: float, t_i_ev: float, t_e_ev: float,
                      v_kms: float) -> Dict[str, Tuple[float, str]]:
    """Characteristic plasma scales for a proton-electron plasma.

    Inputs: |B| in nT, densities in cm^-3, scalar temperatures in eV, flow speed in km/s.
    Thermal speed v_th = sqrt(2 k T / m). Gyroradius rho = v_th / Omega_c.
    Taylor frequencies f = V / (2 pi L) map each length L onto the
    spacecraft-frame frequency axis of a spectrum (valid when V >> V_A).
    Returns {name: (value, unit)}.
    """
    b = b_nt * 1e-9
    ni, ne = n_i * 1e6, n_e * 1e6
    ti, te = t_i_ev * _E, t_e_ev * _E
    v = v_kms * 1e3
    p_b = b * b / (2 * _MU0)
    omega_ci = _E * b / _MP
    omega_ce = _E * b / _ME
    omega_pi = np.sqrt(ni * _E ** 2 / (_EPS0 * _MP))
    omega_pe = np.sqrt(ne * _E ** 2 / (_EPS0 * _ME))
    vth_i = np.sqrt(2 * ti / _MP)
    vth_e = np.sqrt(2 * te / _ME)
    d_i, d_e = _C / omega_pi, _C / omega_pe
    rho_i, rho_e = vth_i / omega_ci, vth_e / omega_ce
    v_a = b / np.sqrt(_MU0 * ni * _MP)
    two_pi = 2 * np.pi
    return {
        '|B|': (b_nt, 'nT'),
        'Ion density n_i': (n_i, 'cm⁻³'),
        'Electron density n_e': (n_e, 'cm⁻³'),
        'Ion temperature T_i': (t_i_ev, 'eV'),
        'Electron temperature T_e': (t_e_ev, 'eV'),
        'Flow speed |V_i|': (v_kms, 'km/s'),
        'Ion beta β_i': (ni * ti / p_b, ''),
        'Electron beta β_e': (ne * te / p_b, ''),
        'Alfvén speed V_A': (v_a / 1e3, 'km/s'),
        'Alfvén Mach number V/V_A': (v / v_a, ''),
        'Ion gyrofrequency f_ci': (omega_ci / two_pi, 'Hz'),
        'Lower hybrid frequency f_LH': (np.sqrt(omega_ci * omega_ce) / two_pi, 'Hz'),
        'Electron gyrofrequency f_ce': (omega_ce / two_pi, 'Hz'),
        'Ion plasma frequency f_pi': (omega_pi / two_pi, 'Hz'),
        'Electron plasma frequency f_pe': (omega_pe / two_pi, 'Hz'),
        'Ion inertial length d_i': (d_i / 1e3, 'km'),
        'Ion gyroradius ρ_i': (rho_i / 1e3, 'km'),
        'Electron inertial length d_e': (d_e / 1e3, 'km'),
        'Electron gyroradius ρ_e': (rho_e / 1e3, 'km'),
        'Taylor frequency of d_i': (v / (two_pi * d_i), 'Hz'),
        'Taylor frequency of ρ_i': (v / (two_pi * rho_i), 'Hz'),
        'Taylor frequency of d_e': (v / (two_pi * d_e), 'Hz'),
        'Taylor frequency of ρ_e': (v / (two_pi * rho_e), 'Hz'),
    }


# =============================================================================
# KERNEL DENSITY ESTIMATE WITH A CHOICE OF KERNEL
# =============================================================================

def _kernel(name: str, u: np.ndarray) -> np.ndarray:
    """Kernel shapes in the scikit-learn convention: bandwidth h is the support half-width
    (compact kernels) or the scale (Gaussian, exponential)."""
    a = np.abs(u)
    if name == 'gaussian':
        return np.exp(-0.5 * u * u)
    if name == 'tophat':
        return (a < 1).astype(float)
    if name == 'epanechnikov':
        return np.clip(1 - u * u, 0, None)
    if name == 'exponential':
        return np.exp(-a)
    if name == 'linear':
        return np.clip(1 - a, 0, None)
    if name == 'cosine':
        return np.where(a < 1, np.cos(np.pi * u / 2), 0.0)
    raise ValueError(f"unknown kernel {name}")


def silverman_bandwidth(x: np.ndarray) -> float:
    """h = 0.9 min(sigma, IQR/1.34) n^(-1/5) (Silverman 1986)."""
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 1.0
    q75, q25 = np.percentile(x, [75, 25])
    s = min(np.std(x, ddof=1), (q75 - q25) / 1.34) or np.std(x, ddof=1) or 1.0
    return 0.9 * s * len(x) ** (-0.2)


def kde_binned(data: np.ndarray, kernel: str = 'gaussian', bw_scale: float = 1.0,
               n_points: int = 512) -> Tuple[np.ndarray, np.ndarray, float]:
    """Kernel density estimate on a grid, by linear binning and convolution.

    Uses every sample (no subsampling), cost O(n + G log G). Returns (x, density, h).
    """
    x = np.asarray(data, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.ptp(x) == 0:
        return np.array([]), np.array([]), 0.0
    h = silverman_bandwidth(x) * bw_scale
    reach = 4 * h if kernel in ('gaussian', 'exponential') else h
    if kernel == 'exponential':
        reach = 8 * h
    lo, hi = x.min() - reach, x.max() + reach
    grid = np.linspace(lo, hi, n_points)
    dx = grid[1] - grid[0]
    # Linear binning: each sample shares its weight between the two nearest nodes
    pos = (x - lo) / dx
    i = np.clip(np.floor(pos).astype(int), 0, n_points - 2)
    w = pos - i
    counts = np.bincount(i, 1 - w, n_points) + np.bincount(i + 1, w, n_points)
    m = int(np.ceil(reach / dx))
    k = _kernel(kernel, np.arange(-m, m + 1) * dx / h)
    from scipy.signal import fftconvolve
    dens = fftconvolve(counts, k, mode='same')
    dens = np.clip(dens, 0, None)
    area = dens.sum() * dx
    return grid, dens / area if area > 0 else dens, h


# =============================================================================
# INTERVAL STATISTICS
# =============================================================================

def correlation_time(x: np.ndarray, dt: float) -> float:
    """Time for the autocorrelation of x to fall to 1/e (seconds). NaN if it never does.

    Gaps are filled by linear interpolation; the mean is removed first.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    if n < 8:
        return float('nan')
    idx = np.arange(n)
    acf = np.zeros(n)
    for c in range(x.shape[1]):
        col = x[:, c]
        ok = np.isfinite(col)
        if ok.sum() < 8:
            continue
        col = np.interp(idx, idx[ok], col[ok])
        col = col - col.mean()
        f = np.fft.rfft(col, 2 * n)
        acf += np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] <= 0:
        return float('nan')
    acf /= acf[0]
    below = np.nonzero(acf < np.exp(-1))[0]
    if not len(below):
        return float('nan')
    j = below[0]
    # Linear interpolation between j-1 and j
    a0, a1 = acf[j - 1], acf[j]
    frac = (a0 - np.exp(-1)) / (a0 - a1) if a0 != a1 else 0.0
    return float((j - 1 + frac) * dt)


def extended_statistics(x: np.ndarray, dt: float) -> Dict[str, float]:
    """Moments, robust spread and the effective sample size of one series."""
    from scipy import stats
    finite = x[np.isfinite(x)]
    n = len(finite)
    if n < 4:
        raise ValueError(f"Insufficient data points: {n}")
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1))
    p = np.percentile(finite, [1, 5, 25, 50, 75, 95, 99])
    tau_c = correlation_time(x, dt)
    duration = len(x) * dt
    n_eff = duration / tau_c if np.isfinite(tau_c) and tau_c > 0 else float('nan')
    n_eff = min(n_eff, n) if np.isfinite(n_eff) else n_eff
    skew = float(stats.skew(finite))
    kurt = float(stats.kurtosis(finite, fisher=False))
    return {
        'mean': mean, 'median': float(p[3]), 'std': std, 'rms': float(np.sqrt(np.mean(finite ** 2))),
        'min': float(finite.min()), 'max': float(finite.max()),
        'p1': float(p[0]), 'p5': float(p[1]), 'p95': float(p[5]), 'p99': float(p[6]),
        'iqr': float(p[4] - p[2]), 'mad': float(stats.median_abs_deviation(finite, scale='normal')),
        'cv': std / abs(mean) if mean else float('nan'),
        'skewness': skew, 'flatness': kurt,
        'skew_err': float(np.sqrt(6 / n_eff)) if np.isfinite(n_eff) and n_eff > 0 else float('nan'),
        'flat_err': float(np.sqrt(24 / n_eff)) if np.isfinite(n_eff) and n_eff > 0 else float('nan'),
        'tau_c': tau_c, 'n_eff': n_eff, 'n': n, 'n_nan': int(len(x) - n),
        'sem': std / np.sqrt(n_eff) if np.isfinite(n_eff) and n_eff > 0 else float('nan'),
    }


def data_quality(index: np.ndarray) -> Dict[str, float]:
    """Cadence, gaps and coverage of a time index (datetime64)."""
    t = np.asarray(index, dtype='datetime64[ns]').astype('int64') / 1e9
    if len(t) < 2:
        return {'dt': float('nan'), 'gaps': 0, 'gap_time': 0.0, 'coverage': float('nan'), 'duration': 0.0}
    d = np.diff(t)
    dt = float(np.median(d))
    gap = d > 1.5 * dt
    duration = float(t[-1] - t[0] + dt)
    gap_time = float(np.sum(d[gap] - dt))
    return {'dt': dt, 'gaps': int(gap.sum()), 'gap_time': gap_time,
            'coverage': 1 - gap_time / duration if duration > 0 else float('nan'),
            'duration': duration, 'longest_gap': float(d[gap].max() - dt) if gap.any() else 0.0}


# =============================================================================
# INCREMENTS, PVI, STRUCTURE FUNCTIONS, SCALE-DEPENDENT KURTOSIS
# =============================================================================

def pvi_series(vectors: np.ndarray, lag: int, window: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """Partial variance of increments (Greco et al. 2008, 2018).

    PVI(t, tau) = |dB(t, tau)| / sqrt(<|dB(t, tau)|^2>),  dB = B(t + tau) - B(t).
    The average <...> is over the whole interval (window=None) or over a centred
    moving window of `window` increments, which should span many correlation times.
    Returns (pvi, rms) with rms the global RMS increment.
    """
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    if len(v) <= lag:
        return np.array([]), 0.0
    d2 = np.sum((v[lag:] - v[:-lag]) ** 2, axis=1)
    mag = np.sqrt(d2)
    rms = float(np.sqrt(np.nanmean(d2)))
    if window and window < len(d2):
        ok = np.isfinite(d2)
        c = np.concatenate([[0.0], np.cumsum(np.where(ok, d2, 0.0))])
        k = np.concatenate([[0], np.cumsum(ok)])
        half = window // 2
        i = np.arange(len(d2))
        lo, hi = np.clip(i - half, 0, len(d2)), np.clip(i + half + 1, 0, len(d2))
        with np.errstate(invalid='ignore', divide='ignore'):
            local = (c[hi] - c[lo]) / (k[hi] - k[lo])
        return mag / np.sqrt(local), rms
    return (mag / rms if rms > 0 else np.zeros_like(mag)), rms


def pvi_events(pvi: np.ndarray, times: np.ndarray, threshold: float, dt: float, max_events: int = 50):
    """Contiguous runs above threshold: list of dicts (peak time, peak PVI, duration s)."""
    above = np.isfinite(pvi) & (pvi > threshold)
    if not above.any():
        return [], 0
    edges = np.diff(np.concatenate([[0], above.astype(np.int8), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    events = []
    for s, e in zip(starts, ends):
        j = s + int(np.argmax(pvi[s:e]))
        events.append({'time': times[j], 'peak': float(pvi[j]), 'duration': (e - s) * dt})
    events.sort(key=lambda ev: -ev['peak'])
    return events[:max_events], len(starts)


def log_lags(n: int, max_lag: Optional[int] = None, count: int = 40) -> np.ndarray:
    max_lag = max_lag or max(2, n // 10)
    return np.unique(np.logspace(0, np.log10(max(1, max_lag)), count).astype(int))


def structure_functions(vectors: np.ndarray, lags: np.ndarray, orders=(1, 2, 3, 4, 5, 6),
                        max_samples: int = 2_000_000) -> Dict[str, np.ndarray]:
    """Structure functions and scale-dependent kurtosis of a (N, ncomp) series.

    S_p(tau) = <|dB(tau)|^p> with |dB| the magnitude of the vector increment.
    K(tau)   = <dB_i^4> / <dB_i^2>^2 for each component, averaged over components
               (Gaussian 3; the usual intermittency measure, e.g. Chasapis et al. 2017).
    Long series are averaged over every k-th increment so each lag uses at most
    max_samples increments (all increments are still a valid, unbiased sample).
    """
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    n = len(v)
    out = {f'S{p}': np.full(len(lags), np.nan) for p in orders}
    out['K'] = np.full(len(lags), np.nan)
    out['K_comp'] = np.full((len(lags), v.shape[1]), np.nan)
    out['count'] = np.zeros(len(lags), dtype=np.int64)
    for i, lag in enumerate(lags):
        if lag >= n - 4:
            break
        d = v[lag:] - v[:-lag]
        step = max(1, len(d) // max_samples)
        d = d[::step]
        d = d[np.all(np.isfinite(d), axis=1)]
        if len(d) < 10:
            continue
        mag = np.sqrt(np.sum(d * d, axis=1))
        for p in orders:
            out[f'S{p}'][i] = np.mean(mag ** p)
        m2 = np.mean(d * d, axis=0)
        m4 = np.mean(d ** 4, axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            kc = m4 / m2 ** 2
        out['K_comp'][i] = kc
        out['K'][i] = np.nanmean(kc)
        out['count'][i] = len(d)
    return out


def scaling_exponents(lags_s: np.ndarray, sf: Dict[str, np.ndarray], orders, tau_range,
                      ess: bool = False) -> Dict[int, Tuple[float, float]]:
    """zeta_p from log-log fits of S_p against tau (or against S_3 for extended self-similarity,
    Benzi et al. 1993). Returns {p: (zeta, std error)}."""
    from scipy import stats
    sel = (lags_s >= tau_range[0]) & (lags_s <= tau_range[1])
    res = {}
    for p in orders:
        y = sf[f'S{p}'][sel]
        x = sf['S3'][sel] if ess else lags_s[sel]
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() < 3:
            res[p] = (float('nan'), float('nan'))
            continue
        fit = stats.linregress(np.log10(x[ok]), np.log10(y[ok]))
        zeta = fit.slope if not ess else fit.slope  # relative to zeta_3 = 1 under ESS
        res[p] = (float(zeta), float(fit.stderr))
    return res


# =============================================================================
# ENERGY CASCADE RATE AND ANISOTROPY
# =============================================================================

_MU0 = 4e-7 * np.pi


def alfven_units(b_nt: np.ndarray, n_cm3: float) -> np.ndarray:
    """Magnetic field in velocity units, b = B / sqrt(mu0 rho), km/s, with rho = n m_p."""
    return np.asarray(b_nt, dtype=np.float64) * 1e-9 / np.sqrt(_MU0 * n_cm3 * 1e6 * _MP) / 1e3


def cascade_rate(v_kms: np.ndarray, b_kms: np.ndarray, lags: np.ndarray, dt: float,
                 max_samples: int = 2_000_000) -> Dict[str, np.ndarray]:
    """Energy cascade rate from the Politano and Pouquet (1998) third-order law.

    With the Elsasser fields z± = v ± b (b in Alfvén units) the isotropic law for
    homogeneous incompressible MHD turbulence reads
        Y±(ℓ) = ⟨δz∓_ℓ |δz±|²⟩ = −(4/3) ε± ℓ,
    δ the increment over the separation ℓ and δz_ℓ its component along ℓ. With Taylor's
    hypothesis a time lag τ samples ℓ = −U τ along the mean flow U, so
        ε± = 3 ⟨(δz∓ · Û) |δz±|²⟩ / (4 U τ),   ε = (ε+ + ε−)/2,
    positive for a direct cascade (Sorriso-Valvo et al. 2007; MacBride et al. 2008;
    Bandyopadhyay et al. 2018). ε is in J kg⁻¹ s⁻¹ (m² s⁻³).
    The standard error of each mean counts one independent sample per lag length.
    """
    v = np.asarray(v_kms, dtype=np.float64)
    b = np.asarray(b_kms, dtype=np.float64)
    u0 = np.nanmean(v, axis=0)
    speed = float(np.linalg.norm(u0))
    e = u0 / speed
    zp, zm = v + b, v - b
    out = {k: np.full(len(lags), np.nan) for k in ('eps', 'eps_p', 'eps_m', 'err')}
    out['count'] = np.zeros(len(lags), dtype=np.int64)
    n = len(v)
    for i, lag in enumerate(lags):
        if lag >= n - 4:
            break
        dp, dm = zp[lag:] - zp[:-lag], zm[lag:] - zm[:-lag]
        step = max(1, len(dp) // max_samples)
        dp, dm = dp[::step], dm[::step]
        ok = np.all(np.isfinite(dp), axis=1) & np.all(np.isfinite(dm), axis=1)
        dp, dm = dp[ok], dm[ok]
        if len(dp) < 20:
            continue
        yp = (dm @ e) * np.sum(dp * dp, axis=1)
        ym = (dp @ e) * np.sum(dm * dm, axis=1)
        scale = 3.0 / (4.0 * speed * lag * dt) * 1e6          # (km/s)³ / km → m² s⁻³
        y = 0.5 * (yp + ym)
        n_ind = max(2.0, len(y) * step / max(lag, 1))
        out['eps_p'][i] = scale * yp.mean()
        out['eps_m'][i] = scale * ym.mean()
        out['eps'][i] = scale * y.mean()
        out['err'][i] = scale * y.std() / np.sqrt(n_ind)
        out['count'][i] = len(y)
    out['speed'] = speed
    return out


def field_aligned(b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors (e_par, e_perp1, e_perp2) of the frame aligned with the mean field."""
    b0 = np.nanmean(np.asarray(b, dtype=np.float64), axis=0)
    e_par = b0 / np.linalg.norm(b0)
    ref = np.array([1.0, 0.0, 0.0]) if abs(e_par[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(e_par, ref)
    e1 /= np.linalg.norm(e1)
    return e_par, e1, np.cross(e_par, e1)


def variance_anisotropy(b: np.ndarray) -> Dict[str, float]:
    """Variance anisotropy and compressibility of the fluctuations about the mean field.

    A = (σ²⊥1 + σ²⊥2)/σ²∥ in the mean-field frame (≫ 1: transverse, Alfvénic
    fluctuations; 2 for isotropy). C∥ = σ²(|B|)/Σσ²(B_i), the magnetic
    compressibility. δB/B0 = sqrt(Σσ²(B_i))/|⟨B⟩|.
    """
    v = np.asarray(b, dtype=np.float64)
    v = v[np.all(np.isfinite(v), axis=1)]
    e_par, e1, e2 = field_aligned(v)
    var_par = float(np.var(v @ e_par))
    var_perp = float(np.var(v @ e1) + np.var(v @ e2))
    total = float(np.sum(np.var(v, axis=0)))
    b0 = float(np.linalg.norm(v.mean(axis=0)))
    return {'A': var_perp / var_par if var_par > 0 else float('nan'),
            'C': float(np.var(np.linalg.norm(v, axis=1))) / total if total > 0 else float('nan'),
            'dB_B0': np.sqrt(total) / b0 if b0 > 0 else float('nan'),
            'B0': b0, 'var_par': var_par, 'var_perp': var_perp, 'e_par': e_par}


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Acute angle between two directions, degrees (0 to 90): θ_BV does not depend on the sign of B."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    c = abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(min(1.0, c))))


# =============================================================================
# CONTINUOUS WAVELET TRANSFORM (MORLET)
# =============================================================================

MORLET_W0 = 6.0
_FOURIER_FACTOR = 4 * np.pi / (MORLET_W0 + np.sqrt(2 + MORLET_W0 ** 2))   # period / scale


def morlet_cwt_power(x: np.ndarray, dt: float, freqs: np.ndarray) -> np.ndarray:
    """Morlet wavelet power as a spectral density, shape (len(freqs), N), float32.

    Torrence & Compo (1998) normalisation: each scale has unit energy, so for white
    noise of variance s2 the mean |W|^2 is s2. Multiplying by 2 dt gives a one-sided
    PSD in units^2/Hz that matches a Fourier (Welch) spectrum on average.
    x: (N,) or (N, ncomp); components are summed (trace power). NaN are interpolated.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    idx = np.arange(n)
    npad = 1 << int(np.ceil(np.log2(n)))
    omega = 2 * np.pi * np.fft.fftfreq(npad, dt)
    scales = 1.0 / (freqs * _FOURIER_FACTOR)
    power = np.zeros((len(freqs), n), dtype=np.float32)
    for c in range(x.shape[1]):
        col = x[:, c]
        ok = np.isfinite(col)
        if ok.sum() < 8:
            continue
        col = np.interp(idx, idx[ok], col[ok])
        col = col - col.mean()
        fx = np.fft.fft(col, npad)
        for k, s in enumerate(scales):
            psi = np.sqrt(2 * np.pi * s / dt) * np.pi ** -0.25 * np.exp(-0.5 * (s * omega - MORLET_W0) ** 2)
            psi[omega <= 0] = 0.0
            w = np.fft.ifft(fx * psi)[:n]
            power[k] += (w.real ** 2 + w.imag ** 2).astype(np.float32)
    return power * np.float32(2 * dt)


def cone_of_influence(n: int, dt: float) -> np.ndarray:
    """Lowest frequency (Hz) free of edge effects at each sample: e-folding time sqrt(2) s."""
    t = np.minimum(np.arange(n), np.arange(n)[::-1]) * dt + dt / 2
    return 1.0 / (_FOURIER_FACTOR * np.sqrt(2) * t)


# =============================================================================
# SPECTRAL RANGES: PIECEWISE POWER LAWS WITHOUT OVERLAP
# =============================================================================

def log_bin_spectrum(f: np.ndarray, p: np.ndarray, per_decade: int = 20):
    """Average a spectrum in equal log-frequency bins (geometric means)."""
    ok = (f > 0) & (p > 0) & np.isfinite(p)
    lf, lp = np.log10(f[ok]), np.log10(p[ok])
    if len(lf) < 4:
        return lf, lp
    edges = np.arange(lf.min(), lf.max() + 1.0 / per_decade, 1.0 / per_decade)
    which = np.digitize(lf, edges)
    xs, ys = [], []
    for b in np.unique(which):
        m = which == b
        xs.append(lf[m].mean())
        ys.append(lp[m].mean())
    return np.array(xs), np.array(ys)


def _segment_cost(x, y):
    """Prefix sums so the least-squares error of a line on x[i:j] costs O(1)."""
    c = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    return c(np.ones_like(x)), c(x), c(y), c(x * x), c(x * y), c(y * y)


def _sse(S, i, j):
    n = S[0][j] - S[0][i]
    sx, sy, sxx, sxy, syy = (S[k][j] - S[k][i] for k in range(1, 6))
    vx = sxx - sx * sx / n
    if vx <= 0:
        return syy - sy * sy / n
    b = (sxy - sx * sy / n) / vx
    return max(0.0, syy - sy * sy / n - b * (sxy - sx * sy / n))


def spectral_breaks(f: np.ndarray, p: np.ndarray, max_ranges: int = 4, min_decades: float = 0.35,
                    min_slope_change: float = 0.3, f_lo: float = None, f_hi: float = None):
    """Split a spectrum into contiguous, non-overlapping power-law ranges.

    The spectrum is log-binned (20 bins per decade), then the best split into k
    straight lines (least squares in log-log) is found exactly by dynamic programming
    for k = 1..max_ranges; k is chosen by the Bayesian information criterion. Adjacent
    ranges whose slopes differ by less than min_slope_change are merged.
    Returns a list of (f_start, f_end) in Hz.
    """
    x, y = log_bin_spectrum(f, p)
    sel = np.ones_like(x, dtype=bool)
    if f_lo:
        sel &= x >= np.log10(f_lo)
    if f_hi:
        sel &= x <= np.log10(f_hi)
    x, y = x[sel], y[sel]
    n = len(x)
    if n < 8:
        return [(10 ** x[0], 10 ** x[-1])] if n else []
    min_pts = max(4, int(round(min_decades * 20)))
    S = _segment_cost(x, y)
    INF = float('inf')
    best = {}
    cost = [[INF] * (n + 1) for _ in range(max_ranges + 1)]
    back = [[-1] * (n + 1) for _ in range(max_ranges + 1)]
    cost[0][0] = 0.0
    for k in range(1, max_ranges + 1):
        for j in range(k * min_pts, n + 1):
            for i in range((k - 1) * min_pts, j - min_pts + 1):
                if cost[k - 1][i] == INF:
                    continue
                c = cost[k - 1][i] + _sse(S, i, j)
                if c < cost[k][j]:
                    cost[k][j], back[k][j] = c, i
        if cost[k][n] < INF:
            cuts, j = [], n
            for kk in range(k, 0, -1):
                i = back[kk][j]
                cuts.append((i, j))
                j = i
            best[k] = (cost[k][n], cuts[::-1])
    bic = {k: n * np.log(max(c, 1e-12) / n) + 3 * k * np.log(n) for k, (c, _) in best.items()}
    k_best = min(bic, key=bic.get)
    segs = best[k_best][1]

    def slope(i, j):
        return np.polyfit(x[i:j], y[i:j], 1)[0]
    merged = True
    while merged and len(segs) > 1:
        merged = False
        for a in range(len(segs) - 1):
            if abs(slope(*segs[a]) - slope(*segs[a + 1])) < min_slope_change:
                segs = segs[:a] + [(segs[a][0], segs[a + 1][1])] + segs[a + 2:]
                merged = True
                break
    # Boundaries sit half-way between the last bin of one range and the first of the next
    out = []
    for a, (i, j) in enumerate(segs):
        lo = x[i] if a == 0 else 0.5 * (x[i - 1] + x[i])
        hi = x[j - 1] if a == len(segs) - 1 else 0.5 * (x[j - 1] + x[j])
        out.append((10 ** lo, 10 ** hi))
    return out


def fit_range(f: np.ndarray, p: np.ndarray, lo: float, hi: float):
    """Power-law fit on the log-binned spectrum within [lo, hi]: (alpha, stderr, A)."""
    from scipy import stats
    x, y = log_bin_spectrum(f, p)
    m = (x >= np.log10(lo) - 1e-9) & (x <= np.log10(hi) + 1e-9)
    if m.sum() < 3:
        raise ValueError("fewer than 3 points in range")
    r = stats.linregress(x[m], y[m])
    return float(r.slope), float(r.stderr), float(10 ** r.intercept)


# Typical spectral indices of the magnetic spectrum in each range, for the table
RANGE_TYPICAL = {
    "Energy-containing range": "≈ −1",
    "Inertial range": "−5/3 to −3/2",
    "Ion transition range": "steeper, often −3 to −4",
    "Sub-ion (kinetic) range": "≈ −2.8",
    "Electron transition": "steepening",
    "Sub-electron range": "−3.5 to −4, or exponential",
    "Instrument roll-off": "",
    "Noise floor": "flattens",
}


def name_range(alpha: float, lo: float, hi: float, position: int, count: int,
               f_corr: Optional[float] = None, ion_f: Optional[float] = None,
               electron_f: Optional[float] = None, prev_alpha: Optional[float] = None,
               f_nyquist: Optional[float] = None) -> str:
    """Name a spectral range from where it sits against the characteristic frequencies.

    The boundaries are scales, not slopes (Bruno and Carbone 2013; Kiyani et al. 2015;
    Alexandrova et al. 2013):
      f < f_corr          energy-containing range; f_corr = 1/(2π τ_c), τ_c the
                          correlation time (Matthaeus and Goldstein 1986)
      f_corr < f < f_i    inertial range
      f ≈ f_i             ion transition range (Sahraoui et al. 2010; Kiyani et al. 2015)
      f_i < f < f_e       sub-ion (kinetic) range (Alexandrova et al. 2009; Sahraoui et al. 2010)
      f > f_e             sub-electron range (Alexandrova et al. 2009, 2012; Sahraoui et al. 2009, 2013)
    f_i is the Taylor-shifted frequency of the larger of ρ_i and d_i, where the ion break sits
    (Chen et al. 2014); f_e that of ρ_e, where the electron break is observed (Alexandrova et al.
    2012; Sahraoui et al. 2013). Without ion and electron scales
    no physical name is given: the slope alone does not fix the range.
    """
    if f_nyquist and lo >= 0.4 * f_nyquist:
        # The on-board anti-alias filters cut the top octave below Nyquist
        return "Instrument roll-off"
    if position == count - 1 and position > 0 and prev_alpha is not None \
            and alpha > prev_alpha + 1.0 and alpha > -1.6:
        return "Noise floor"
    if not ion_f:
        if f_corr and hi <= 1.5 * f_corr:
            return "Energy-containing range"
        return f"Range {position + 1}"

    edges = [0.0, f_corr or 0.0, ion_f, electron_f or np.inf, np.inf]
    zones = ["Energy-containing range", "Inertial range", "Sub-ion (kinetic) range", "Sub-electron range"]
    l0, l1 = np.log10(lo), np.log10(hi)
    width = max(l1 - l0, 1e-9)
    share = []
    for a, b in zip(edges[:-1], edges[1:]):
        a = np.log10(a) if a > 0 else -np.inf
        b = np.log10(b) if np.isfinite(b) else np.inf
        share.append(max(0.0, min(l1, b) - max(l0, a)) / width)
    best = int(np.argmax(share))
    if share[best] >= 0.6:
        return zones[best]
    # The range straddles a boundary without a clear majority on either side
    if lo < ion_f < hi and l1 - l0 <= 1.2:
        return "Ion transition range"
    if electron_f and lo < electron_f < hi and l1 - l0 <= 1.2:
        return "Electron transition"
    top = sorted(range(4), key=lambda i: -share[i])[:2]
    a, b = sorted(top)
    return f"{zones[a].replace(' range', '')} to {zones[b].replace(' range', '').lower()}"
    return f"{zones[a].replace(' range', '')} to {zones[b].replace(' range', '').lower()}"


# =============================================================================
# MAGNETOPAUSE AND BOW SHOCK MODELS, REGION
# =============================================================================

R_E_KM = 6371.2


def shue_magnetopause(theta: np.ndarray, pdyn: float, bz: float) -> np.ndarray:
    """Magnetopause distance (R_E) at angle theta (rad) from the Sun-Earth line (Shue et al. 1998).

    r = r0 (2 / (1 + cos θ))^α,
    r0 = (10.22 + 1.29 tanh(0.184 (Bz + 8.14))) Dp^(−1/6.6),
    α  = (0.58 − 0.007 Bz)(1 + 0.024 ln Dp),
    with Bz (GSM, nT) and Dp (nPa) of the upstream solar wind. θ is measured in GSM.
    """
    r0 = (10.22 + 1.29 * np.tanh(0.184 * (bz + 8.14))) * pdyn ** (-1 / 6.6)
    alpha = (0.58 - 0.007 * bz) * (1 + 0.024 * np.log(pdyn))
    return r0 * (2.0 / (1.0 + np.cos(theta))) ** alpha


# Fairfield (1971) average bow shock in the aberrated GSE x-y plane, as in SPEDAS bshock_2:
# y² + A x y + B x² + C y + D x + E = 0, nose at 14.33 R_E
_FAIRFIELD_BS = dict(A=0.2164, B=-0.0986, C=-4.26, D=44.916, E=-623.77)
FAIRFIELD_BS_NOSE = 14.33


def fairfield_bow_shock(phi: np.ndarray, nose: Optional[float] = None) -> np.ndarray:
    """Bow shock distance (R_E) along the direction phi (rad, from +X GSE towards +Y).

    The Fairfield (1971) surface, scaled self-similarly so that its nose sits at `nose`
    (for example the OMNI bow shock nose, from Farris and Russell 1994). NaN where the
    direction does not meet the surface (far downstream).
    """
    k = _FAIRFIELD_BS
    c, s = np.cos(phi), np.sin(phi)
    a = s ** 2 + k['A'] * s * c + k['B'] * c ** 2
    b = k['C'] * s + k['D'] * c
    disc = b ** 2 - 4 * a * k['E']
    with np.errstate(invalid='ignore', divide='ignore'):
        r1 = (-b + np.sqrt(disc)) / (2 * a)
        r2 = (-b - np.sqrt(disc)) / (2 * a)
    r = np.where((r1 > 0) & ((r1 < r2) | (r2 <= 0)), r1, r2)
    r = np.where((r > 0) & (disc >= 0), r, np.nan)
    scale = 1.0 if nose is None else np.where(np.isfinite(nose), np.asarray(nose, dtype=float) / FAIRFIELD_BS_NOSE, 1.0)
    return r * scale


def classify_region(pos_gse: np.ndarray, pos_gsm: np.ndarray, pdyn: np.ndarray, bz: np.ndarray,
                    bs_nose: np.ndarray, mp_margin: float = 1.0, bs_margin: float = 1.5) -> Dict[str, np.ndarray]:
    """Region of each position from the model boundaries.

    pos_gse, pos_gsm: (N, 3) in R_E. pdyn, bz, bs_nose: upstream conditions at the same times.
    The bow shock is treated as cylindrically symmetric about the aberrated x-axis of the
    Fairfield model: the y of the model plane is ±√(y² + z²) with the sign of y.
    mp_margin, bs_margin: R_E within which a position counts as near a boundary, about the
    scatter of the models (Shue et al. 1998; Chao et al. 2002 quote 1.6 R_E for the shock).
    """
    r_gsm = np.linalg.norm(pos_gsm, axis=1)
    theta = np.arccos(np.clip(pos_gsm[:, 0] / r_gsm, -1, 1))
    r_mp = shue_magnetopause(theta, pdyn, bz)
    x, y, z = pos_gse.T
    rho = np.sign(np.where(y == 0, 1, y)) * np.hypot(y, z)
    r_gse = np.hypot(x, rho)
    phi = np.arctan2(rho, x)
    r_bs = fairfield_bow_shock(phi, bs_nose)
    # Inside or outside from the boundary distance in the position's own direction; the
    # distance itself is the shortest one to the boundary curve, which stays meaningful
    # on the flanks and in the tail
    out_mp = r_gsm > r_mp
    out_bs = r_gse > r_bs
    th = np.linspace(0, np.radians(175), 400)
    rho_gsm = np.hypot(pos_gsm[:, 1], pos_gsm[:, 2])
    d_mp = np.full(len(r_gsm), np.nan)
    for i in range(len(r_gsm)):
        rm = shue_magnetopause(th, pdyn[i], bz[i])
        dmin = np.nanmin(np.hypot(rm * np.cos(th) - pos_gsm[i, 0], rm * np.sin(th) - rho_gsm[i]))
        d_mp[i] = dmin if out_mp[i] else -dmin
    ph = np.linspace(-np.radians(175), np.radians(175), 700)
    d_bs = np.full(len(r_gsm), np.nan)
    nose_arr = np.broadcast_to(np.asarray(bs_nose, dtype=float), r_gsm.shape)
    for i in range(len(r_gsm)):
        rb = fairfield_bow_shock(ph, nose_arr[i])
        if np.isnan(r_bs[i]) and np.isnan(rb).all():
            continue
        dmin = np.nanmin(np.hypot(rb * np.cos(ph) - x[i], rb * np.sin(ph) - rho[i]))
        d_bs[i] = dmin if out_bs[i] else -dmin
    d_mp = np.where(np.isnan(r_mp), np.nan, d_mp)
    region = np.full(len(r_gsm), 'Magnetosheath', dtype=object)
    region[d_mp < 0] = 'Magnetosphere'
    region[(d_mp >= 0) & out_bs] = 'Solar wind'
    region[np.isnan(r_mp) | (np.isnan(r_bs) & (d_mp >= 0))] = 'Unknown'
    near = np.where(np.abs(d_mp) < mp_margin, 'magnetopause',
                    np.where(np.abs(d_bs) < bs_margin, 'bow shock', ''))
    return {'region': region, 'near': near, 'r_mp': r_mp, 'r_bs': r_bs, 'd_mp': d_mp, 'd_bs': d_bs,
            'r': r_gsm}


_IGRF_DIR = __import__('os').path.join(__import__('os').path.dirname(__file__), 'assets', 'igrf')


def _geopack():
    """The geopack and t96 modules, with IGRF-14 read from assets/igrf.

    On import, geopack creates a folder inside its own installed package and downloads the IGRF
    coefficients from NOAA. Both fail on a read-only host (Streamlit Cloud), so its module is
    loaded here from source with the bundled coefficients and without the download.
    """
    import sys
    import types
    key = 'geopack.geopack'
    mod = sys.modules.get(key)
    if mod is not None and getattr(mod, '_IGRF_DIR', None) == _IGRF_DIR:
        from geopack import t96
        return mod, t96
    import importlib.util
    import geopack as pkg
    from geopack import t96
    spec = importlib.util.find_spec(key)
    src = open(spec.origin, encoding='utf-8').read()
    edits = {"local_dir = os.path.join(os.path.dirname(__file__), 'igrf_coeffs')": "local_dir = _IGRF_DIR",
             "    update_igrf(local_dir)\n": "    pass\n"}
    for old, new in edits.items():
        if src.count(old) != 1:
            raise ImportError("unexpected geopack version: cannot point it at the bundled IGRF coefficients")
        src = src.replace(old, new)
    mod = types.ModuleType(key)
    mod.__file__, mod.__package__, mod._IGRF_DIR = spec.origin, 'geopack', _IGRF_DIR
    sys.modules[key] = mod
    try:
        exec(compile(src, spec.origin, 'exec'), mod.__dict__)
    except Exception:
        sys.modules.pop(key, None)
        raise
    pkg.geopack = mod
    return mod, t96


T96_VALID = {'Pdyn': (0.5, 10.0), 'SYM_H': (-100.0, 20.0), 'By_GSM': (-10.0, 10.0), 'Bz_GSM': (-10.0, 10.0)}


def tsyganenko_t96(times: np.ndarray, pos_gsm: np.ndarray, pdyn: np.ndarray, dst: np.ndarray,
                   by: np.ndarray, bz: np.ndarray, external: bool = True) -> Dict[str, np.ndarray]:
    """IGRF plus T96 (Tsyganenko 1995, 1996) field at positions in GSM (R_E), in nT.

    times: datetime64 array; pdyn (nPa), dst (nT; SYM-H is the usual 1-min proxy),
    by, bz (GSM, nT) of the upstream solar wind at the same times. external=False gives
    IGRF alone. Returns GSM and GSE components and the dipole tilt (deg). T96 is fitted
    for Pdyn 0.5 to 10 nPa, Dst −100 to +20 nT and |By|, |Bz| ≤ 10 nT.
    """
    geopack, t96 = _geopack()
    t_unix =np.asarray(times, dtype='datetime64[ns]').astype(np.int64) / 1e9
    n = len(t_unix)
    b_gsm = np.full((n, 3), np.nan)
    b_gse = np.full((n, 3), np.nan)
    tilt = np.full(n, np.nan)
    last_t = None
    for i in range(n):
        x, y, z = pos_gsm[i]
        if not np.all(np.isfinite(pos_gsm[i])):
            continue
        if last_t is None or abs(t_unix[i] - last_t) >= 60:  # the tilt changes slowly
            ps = geopack.recalc(t_unix[i])
            last_t = t_unix[i]
        bx, by_, bz_ = geopack.igrf_gsm(x, y, z)
        if external:
            par = [pdyn[i], dst[i], by[i], bz[i], 0, 0, 0, 0, 0, 0]
            if not np.all(np.isfinite(par[:4])):
                continue
            ex, ey, ez = t96.t96(par, ps, x, y, z)
            bx, by_, bz_ = bx + ex, by_ + ey, bz_ + ez
        b_gsm[i] = (bx, by_, bz_)
        b_gse[i] = geopack.gsmgse(bx, by_, bz_, 1)
        tilt[i] = np.degrees(ps)
    return {'gsm': b_gsm, 'gse': b_gse, 'tilt': tilt}
