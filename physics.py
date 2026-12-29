"""
physics.py - Analysis
=====================
Spectra, wavelets, statistics, increments, phase coherence, cascade rate, plasma parameters, boundary models.
Nothing here is cached: streamlit_app.py caches the results with the data hashed.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class PSDResult:
    frequencies: np.ndarray
    power: np.ndarray
    sampling_frequency: float
    nperseg: int
    n_segments: int      # half-overlapping windows averaged, over all blocks


def compute_psd_welch(data: np.ndarray, times: np.ndarray) -> PSDResult:
    """Welch spectrum of a series with datetime64 times.

    Gaps split the series into blocks. Their spectra are averaged, weighted by the number of windows in each, so
    every window counts the same however the gaps fall."""
    from scipy import signal
    data, times = np.asarray(data).reshape(-1), np.asarray(times).reshape(-1)
    ok = np.isfinite(data) & ~np.isnat(times)
    data, times = data[ok], times[ok]
    if len(data) < 16:
        raise ValueError("fewer than 16 valid samples")
    step = np.diff(times).astype('timedelta64[ns]').astype(float) / 1e9
    dt = np.median(step[step > 0]) if (step > 0).any() else 0
    if not dt:
        raise ValueError("the times do not increase")
    blocks = np.split(data, np.nonzero(step > 1.5 * dt)[0] + 1)
    nperseg = max(min(max(map(len, blocks)) // 4, 16384), 64)
    overlap = nperseg // 2
    spectra, windows = [], []
    for block in blocks:
        if len(block) >= nperseg:
            f, p = signal.welch(block, fs=1 / dt, window='hann', nperseg=nperseg, noverlap=overlap, detrend='linear')
            spectra.append(p)
            windows.append((len(block) - overlap) // (nperseg - overlap))
    if not spectra:
        raise ValueError(f"no stretch without gaps is {nperseg} samples long")
    return PSDResult(f, np.average(spectra, axis=0, weights=windows), 1 / dt, nperseg, int(sum(windows)))


def find_target_alpha_range(f: np.ndarray, p: np.ndarray, target_alpha: float = -5/3, tolerance: float = 0.1,
                            local_tolerance: float = 0.5, min_decades: float = 0.3) -> Tuple[float, float, float]:
    """Widest frequency range whose spectral index is target_alpha within the tolerance.

    Every min_decades-wide stretch inside it must have a slope within local_tolerance, so a range cannot straddle
    a break. Returns (f_min, f_max, slope); raises ValueError, naming the closest slope, when nothing qualifies.
    """
    x, y = log_bin_spectrum(f, p)
    m = max(4, int(round(min_decades * 20)) + 1)      # points in the shortest range
    if len(x) < m:
        raise ValueError("the spectrum is too short for a fit")

    def slope(i, j):
        dx = x[i:j] - x[i:j].mean()
        return float(dx @ y[i:j] / (dx @ dx))
    local = np.array([slope(i, i + m) for i in range(len(x) - m + 1)])
    good = np.abs(local - target_alpha) <= local_tolerance
    best = None
    for i in range(len(local)):
        for j in range(i + m, len(x) + 1):
            if not good[i] or not good[j - m]:
                break
            a = slope(i, j)
            if abs(a - target_alpha) <= tolerance and (best is None or x[j - 1] - x[i] > best[1] - best[0]):
                best = (x[i], x[j - 1], a)
    if best is None:
        k = int(np.argmin(np.abs(local - target_alpha)))
        raise ValueError(f"no part of this spectrum at least {min_decades:g} decades wide has α = {target_alpha:.2f} "
                         f"± {tolerance:g}; the closest slope is {local[k]:.2f}, near {10 ** x[k + m // 2]:.3g} Hz")
    return float(10 ** best[0]), float(10 ** best[1]), best[2]


def histogram(x: np.ndarray, bins: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Probability density in equal bins: (centers, density, bin width)."""
    if len(x) == 0 or np.ptp(x) == 0:
        return np.array([]), np.array([]), 0.0
    density, edges = np.histogram(x, bins=bins, density=True)
    return (edges[:-1] + edges[1:]) / 2, density, float(edges[1] - edges[0])


# =============================================================================
# PLASMA PARAMETERS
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

    |B| in nT, densities in cm^-3, temperatures in eV, flow speed in km/s. v_th = sqrt(2kT/m), rho = v_th/Omega_c,
    Taylor frequencies f = V/(2 pi L), valid when V >> V_A. Returns {name: (value, unit)}.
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

KERNELS = {'gaussian': 'Gaussian', 'epanechnikov': 'Epanechnikov', 'uniform': 'Uniform (Boxcar)',
           'triangular': 'Triangular', 'cosine': 'Cosine', 'exponential': 'Exponential (Laplace)'}

# Half-width (compact kernels) or scale that gives each kernel the standard deviation 1
_KERNEL_WIDTH = {'gaussian': 1.0, 'epanechnikov': 5 ** 0.5, 'uniform': 3 ** 0.5, 'triangular': 6 ** 0.5,
                 'cosine': (1 - 8 / np.pi ** 2) ** -0.5, 'exponential': 0.5 ** 0.5}


def _kernel(name: str, u: np.ndarray) -> np.ndarray:
    """Kernel of standard deviation 1, not normalised."""
    a = np.abs(u) / _KERNEL_WIDTH[name]
    if name == 'gaussian':
        return np.exp(-0.5 * a * a)
    if name == 'exponential':
        return np.exp(-a)
    inside = {'uniform': 1.0, 'epanechnikov': 1 - a * a, 'triangular': 1 - a, 'cosine': np.cos(np.pi * a / 2)}[name]
    return np.where(a < 1, inside, 0.0)


def silverman_bandwidth(x: np.ndarray) -> float:
    """h = 0.9 min(sigma, IQR/1.34) n^(-1/5) (Silverman 1986)."""
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 1.0
    q75, q25 = np.percentile(x, [75, 25])
    s = min(np.std(x, ddof=1), (q75 - q25) / 1.34) or np.std(x, ddof=1) or 1.0
    return 0.9 * s * len(x) ** (-0.2)


def kde_binned(data: np.ndarray, kernel: str = 'gaussian', bw_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Kernel density estimate of every sample, by linear binning and convolution: (x, density, h).

    h is the standard deviation of the kernel, whatever its shape, so all kernels smooth equally."""
    x = np.asarray(data, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.ptp(x) == 0:
        return np.array([]), np.array([]), 0.0
    h = silverman_bandwidth(x) * bw_scale
    reach = {'gaussian': 5, 'exponential': 10}.get(kernel, 1.0) * _KERNEL_WIDTH[kernel] * h
    lo, hi = x.min() - reach, x.max() + reach
    n_points = int(np.clip(np.ceil(8 * (hi - lo) / h), 512, 1 << 14))      # heavy tails need a fine grid
    grid = np.linspace(lo, hi, n_points)
    dx = grid[1] - grid[0]
    pos = (x - lo) / dx              # each sample shares its weight between the two nearest nodes
    i = np.clip(np.floor(pos).astype(int), 0, n_points - 2)
    w = pos - i
    counts = np.bincount(i, 1 - w, n_points) + np.bincount(i + 1, w, n_points)
    m = min(int(np.ceil(reach / dx)), (n_points - 1) // 2)
    from scipy.signal import fftconvolve
    dens = fftconvolve(counts, _kernel(kernel, np.arange(-m, m + 1) * dx / h), mode='same')
    dens[dens < 1e-12 * dens.max()] = 0           # rounding of the FFT
    return grid, dens / (dens.sum() * dx), h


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

    PVI = |dB| / sqrt(<|dB|^2>), dB = B(t + tau) - B(t), averaged over the whole interval or over a centered window
    of that many increments. Returns (pvi, RMS increment of the interval).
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

    S_p = <|dB|^p> with |dB| the magnitude of the vector increment; K = <dB_i^4>/<dB_i^2>^2 per component and
    averaged (Gaussian 3). Long series use every k-th increment, at most max_samples per lag.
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
# PHASE COHERENCE INDEX
# =============================================================================

def longest_block(values: np.ndarray, max_fill: int = 3) -> Tuple[np.ndarray, int, int]:
    """Longest stretch of a uniform (N, ncomp) series without a gap longer than max_fill samples.

    Shorter gaps inside it are filled by linear interpolation. Returns (block, first, last + 1)."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    good = np.nonzero(np.all(np.isfinite(v), axis=1))[0]
    if not len(good):
        return v[:0], 0, 0
    cut = np.nonzero(np.diff(good) > max_fill + 1)[0]
    first, last = good[np.r_[0, cut + 1]], good[np.r_[cut, len(good) - 1]]
    k = int(np.argmax(last - first))
    a, b = int(first[k]), int(last[k]) + 1
    block = v[a:b].copy()
    idx = np.arange(len(block))
    ok = np.all(np.isfinite(block), axis=1)
    if not ok.all():
        for c in range(block.shape[1]):
            block[~ok, c] = np.interp(idx[~ok], idx[ok], block[ok, c])
    return block, a, b


def close_series(x: np.ndarray, order: Optional[int]) -> np.ndarray:
    """Subtract a polynomial fit (None: nothing) and make the series close on itself.

    At most 2 % is trimmed so that both ends are at nearly the same level, and the line that joins them is
    subtracted. The length returned is even and suits a fast Fourier transform."""
    from scipy.fft import prev_fast_len
    x = np.asarray(x, dtype=np.float64)
    if order is not None:
        t = np.linspace(-1, 1, len(x))
        x = x - np.polyval(np.polyfit(t, x, order), t)
    n = prev_fast_len(len(x) - len(x) // 50, real=True)
    while n % 2:
        n = prev_fast_len(n - 1, real=True)
    a = int(np.argmin(np.abs(x[n - 1:] - x[:len(x) - n + 1])))
    x = x[a:a + n]
    return x - np.linspace(x[0], x[-1], n)


def phase_coherence(x: np.ndarray, lags: np.ndarray, n_copies: int = 100, detrend: Optional[int] = 3,
                    seed: int = 0, max_increments: int = 200_000, max_error: float = 0.25) -> Dict[str, np.ndarray]:
    """Phase coherence index of one gap-free series (Hada et al. 2003; Koga et al. 2007).

        C(τ) = (S_PRS − S_ORG) / (S_PRS − S_PCS),   S(τ) = ⟨|x(t + τ) − x(t)|⟩

    ORG is the series, PRS the mean of copies with the same amplitudes and random phases, PCS the copy with all
    phases equal. A jump between the ends of the series would alone give C of 0.4 to 0.8, so close_series removes it.
    Returns C, the band [lo, hi] of 95 % of the copies and err, their standard deviation; lags with err above
    max_error are NaN.
    """
    from scipy import fft
    x = close_series(x, detrend)
    x = x - x.mean()
    n = len(x)
    amp = np.abs(fft.rfft(x))
    amp[0] = 0.0
    lags = np.asarray(lags, dtype=int)

    def path(y):
        return np.array([np.mean(np.abs(y[lag:] - y[:-lag])[::max(1, (n - lag) // max_increments)]) for lag in lags])
    rng = np.random.default_rng(seed)
    s_copies = np.empty((n_copies, len(lags)))
    for i in range(n_copies):
        phase = np.exp(2j * np.pi * rng.random(len(amp)))
        phase[-1] = 1.0                      # the Nyquist term of an even series is real
        s_copies[i] = path(fft.irfft(amp * phase, n))
    s_org = path(x)
    s_pcs = path(np.roll(fft.irfft(amp.astype(complex), n), n // 2))       # its peak in the middle
    s_prs = s_copies.mean(axis=0)
    span = s_prs - s_pcs
    with np.errstate(invalid='ignore', divide='ignore'):
        c = (s_prs - s_org) / span
        spread = (s_prs - s_copies) / span
        err = spread.std(axis=0, ddof=1)
    lo, hi = np.percentile(spread, [2.5, 97.5], axis=0)
    bad = ~(np.isfinite(c) & (span > 0) & (err <= max_error))
    for a in (c, lo, hi):
        a[bad] = np.nan
    return {'C': c, 'lo': lo, 'hi': hi, 'err': err}


# =============================================================================
# ENERGY CASCADE RATE AND ANISOTROPY
# =============================================================================

def alfven_units(b_nt: np.ndarray, n_cm3: float) -> np.ndarray:
    """Magnetic field in velocity units, b = B / sqrt(mu0 rho), km/s, with rho = n m_p."""
    return np.asarray(b_nt, dtype=np.float64) * 1e-9 / np.sqrt(_MU0 * n_cm3 * 1e6 * _MP) / 1e3


def cascade_rate(v_kms: np.ndarray, b_kms: np.ndarray, lags: np.ndarray, dt: float,
                 max_samples: int = 2_000_000) -> Dict[str, np.ndarray]:
    """Energy cascade rate from the Politano and Pouquet (1998) third-order law.

    Isotropic, incompressible MHD: ⟨δz∓_ℓ |δz±|²⟩ = −(4/3) ε± ℓ with z± = v ± b. A time lag τ samples ℓ = −Uτ along
    the mean flow U, so ε± = 3⟨(δz∓·Û)|δz±|²⟩/(4Uτ) and ε = (ε⁺ + ε⁻)/2, positive for a direct cascade
    (Sorriso-Valvo et al. 2007), in J kg⁻¹ s⁻¹. The standard error counts one independent sample per lag length.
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

    Normalized as in Torrence and Compo (1998) and multiplied by 2 dt, which matches a one-sided Welch spectrum on
    average. x: (N,) or (N, ncomp); the power of the components is summed. NaN are interpolated.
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

def log_bin_spectrum(f: np.ndarray, p: np.ndarray, per_decade: int = 20, counts: bool = False):
    """Average a spectrum in equal log-frequency bins (geometric means).

    Returns (log10 f, log10 p), and the number of spectral points in each bin when counts=True."""
    ok = (f > 0) & (p > 0) & np.isfinite(p)
    lf, lp = np.log10(f[ok]), np.log10(p[ok])
    if len(lf) < 4:
        return (lf, lp, np.ones(len(lf))) if counts else (lf, lp)
    edges = np.arange(lf.min(), lf.max() + 1.0 / per_decade, 1.0 / per_decade)
    which = np.digitize(lf, edges)
    xs, ys, ms = [], [], []
    for b in np.unique(which):
        m = which == b
        xs.append(lf[m].mean())
        ys.append(lp[m].mean())
        ms.append(int(m.sum()))
    if counts:
        return np.array(xs), np.array(ys), np.array(ms, dtype=np.float64)
    return np.array(xs), np.array(ys)


def _segment_cost(x, y, w):
    """Prefix sums so the weighted least-squares error of a line on x[i:j] costs O(1)."""
    c = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    return c(w), c(w * x), c(w * y), c(w * x * x), c(w * x * y), c(w * y * y)


def _sse(S, i, j):
    n = S[0][j] - S[0][i]
    sx, sy, sxx, sxy, syy = (S[k][j] - S[k][i] for k in range(1, 6))
    vx = sxx - sx * sx / n
    if vx <= 0:
        return syy - sy * sy / n
    b = (sxy - sx * sy / n) / vx
    return max(0.0, syy - sy * sy / n - b * (sxy - sx * sy / n))


def without_lines(f: np.ndarray, p: np.ndarray, factor: float = 6.0, half_width: float = 1.25):
    """Spectrum without narrow lines, such as the spin tone and its harmonics.

    A point is dropped when it exceeds factor times the median of its neighborhood [f/half_width,
    f*half_width]. Below 20 frequency steps the neighborhood is too small to tell, so nothing is dropped."""
    f, p = np.asarray(f, dtype=float), np.asarray(p, dtype=float)
    keep = np.ones(len(f), dtype=bool)
    lo, hi = np.searchsorted(f, f / half_width), np.searchsorted(f, f * half_width, side='right')
    for i in np.nonzero(f >= 20 * (f[1] - f[0]))[0] if len(f) > 1 else ():
        step = max(1, (hi[i] - lo[i]) // 200)         # 200 neighbors are enough for a median
        keep[i] = p[i] <= factor * np.median(p[lo[i]:hi[i]:step])
    return f[keep], p[keep]


def spectral_breaks(f: np.ndarray, p: np.ndarray, max_ranges: int = 3, min_decades: float = 0.4,
                    min_slope_change: float = 0.4, f_lo: float = None, f_hi: float = None):
    """Split a spectrum into contiguous power-law ranges.

    The best split of the log-binned spectrum into k straight lines is found by dynamic programming, k by the
    Bayesian information criterion. Bins are weighted by their number of points (up to 30). Neighbors whose slopes
    differ by less than min_slope_change are joined, and a break is moved to where its two lines cross, if that is
    close. Returns [(f_start, f_end)] in Hz.
    """
    x, y, w = log_bin_spectrum(f, p, counts=True)
    sel = np.ones_like(x, dtype=bool)
    if f_lo:
        sel &= x >= np.log10(f_lo) - 1e-9
    if f_hi:
        sel &= x <= np.log10(f_hi) + 1e-9
    x, y, w = x[sel], y[sel], np.minimum(w[sel], 30.0)
    n = len(x)
    ends = [f_lo or 0.0, f_hi or np.inf]
    if n < 8:
        return [(10 ** x[0], 10 ** x[-1])] if n > 1 else []
    min_pts = max(4, int(round(min_decades * 20)))
    S = _segment_cost(x, y, w / w.mean())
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
    if not best:
        return [(max(10 ** x[0], ends[0]), min(10 ** x[-1], ends[1]))]
    bic = {k: n * np.log(max(c, 1e-12) / n) + 3 * k * np.log(n) for k, (c, _) in best.items()}
    segs = best[min(bic, key=bic.get)][1]

    def line(i, j):
        return np.polyfit(x[i:j], y[i:j], 1, w=np.sqrt(w[i:j]))
    while len(segs) > 1:
        change = [abs(line(*segs[a])[0] - line(*segs[a + 1])[0]) for a in range(len(segs) - 1)]
        a = int(np.argmin(change))
        if change[a] >= min_slope_change:
            break
        segs = segs[:a] + [(segs[a][0], segs[a + 1][1])] + segs[a + 2:]
    edges = [x[0]]
    for (i, j), (k, m) in zip(segs[:-1], segs[1:]):
        cut = 0.5 * (x[j - 1] + x[k])
        (s1, c1), (s2, c2) = line(i, j), line(k, m)
        cross = (c2 - c1) / (s1 - s2)
        edges.append(cross if abs(cross - cut) <= 0.15 else cut)
    edges.append(x[-1])
    return [(float(10 ** a), float(10 ** b)) for a, b in zip(edges[:-1], edges[1:])]


def fit_range(f: np.ndarray, p: np.ndarray, lo: float, hi: float):
    """Power-law fit on the log-binned spectrum within [lo, hi]: (alpha, stderr, A)."""
    from scipy import stats
    x, y = log_bin_spectrum(f, p)
    m = (x >= np.log10(lo) - 1e-9) & (x <= np.log10(hi) + 1e-9)
    if m.sum() < 3:
        raise ValueError("fewer than 3 points in range")
    r = stats.linregress(x[m], y[m])
    return float(r.slope), float(r.stderr), float(10 ** r.intercept)


# Noise density of one component in pT/sqrt(Hz) at the given frequencies. FGM: 12 at 1 Hz in flight (Auster et
# al. 2008), and close to that up to 64 Hz in quiet burst data. SCM: Roux et al. (2008), continued as 1/f below 10 Hz.
INSTRUMENT_NOISE = {'FGM': ((0.1, 12.0), (64.0, 12.0)),
                    'SCM': ((0.1, 76.0), (10.0, 0.76), (100.0, 0.08), (1000.0, 0.022), (4096.0, 0.022))}


def noise_spectrum(instrument: str, f: np.ndarray, components: int = 1) -> Optional[np.ndarray]:
    """Noise PSD of the instrument in nT^2/Hz for a variable summed over components, or None."""
    if instrument not in INSTRUMENT_NOISE:
        return None
    fx, pt = np.array(INSTRUMENT_NOISE[instrument]).T
    density = 10 ** np.interp(np.log10(np.asarray(f, dtype=float)), np.log10(fx), np.log10(pt)) * 1e-3
    return components * density ** 2


def noise_onset(f: np.ndarray, p: np.ndarray, noise: Optional[np.ndarray], factor: float = 3.0) -> float:
    """Lowest frequency from which on the log-binned spectrum is below factor times the noise (inf: never).

    Up to a quarter of the bins above it may stand out, such as interference lines."""
    if noise is None:
        return float('inf')
    x, y = log_bin_spectrum(f, p)
    below = y <= np.interp(x, np.log10(f), np.log10(noise)) + np.log10(factor)
    rest = np.cumsum(below[::-1])[::-1] / np.arange(len(x), 0, -1)       # share of the bins from here on
    start = np.nonzero(below & (rest >= 0.75))[0]
    return float(10 ** x[start[0]]) if len(start) else float('inf')


def fit_limits(f: np.ndarray, p: np.ndarray, f_nyquist: float, noise: Optional[np.ndarray] = None,
               high_pass: bool = False) -> tuple:
    """(lowest, highest, why the highest) frequency worth fitting.

    The first two frequency steps hold too few periods. Averaging on board and aliasing distort the top of the
    spectrum, so it ends at 0.75 of the Nyquist frequency, or where the instrument noise takes over. Search-coil data
    are high-pass filtered (high_pass): the fit starts at the maximum of the spectrum."""
    lo, hi, why = 3 * float(f[0]), 0.75 * f_nyquist, "0.75 of the Nyquist frequency"
    if (start := noise_onset(f, p, noise)) < hi:
        hi, why = start, "the instrument noise"
    if high_pass:
        x, y = log_bin_spectrum(f, p)
        lo = max(lo, float(10 ** x[int(np.argmax(y))]))
    if hi < 3 * lo:                       # nothing would be left
        lo, hi, why = float(f[0]), float(f[-1]), "the end of the spectrum"
    return max(lo, float(f[0])), min(hi, float(f[-1])), why


# Typical spectral indices of the magnetic spectrum in each range, for the table
RANGE_TYPICAL = {
    "Energy-containing scales": "≈ −1",
    "MHD scales": "−5/3 (solar wind), −1 to −5/3 (sheath), −1.5 to −2.2 (tail)",
    "Ion transition": "−2 to −4",
    "Sub-ion scales": "−2.4 to −3.3",
    "Electron scales": "−3.5 to −4, or exponential",
}


def ion_break_frequency(f_ci: float, f_rho_i: float, f_d_i: float, mach: float) -> tuple:
    """(frequency, what it is) where the ion break is expected in the spacecraft frame.

    In a flow faster than twice the Alfvén speed: the Taylor-shifted frequency of the larger of ρ_i and d_i
    (Chen et al. 2014). In a slower flow Taylor's hypothesis fails, and the break is observed near the proton
    gyrofrequency (Kozak et al. 2018, magnetotail)."""
    if np.isfinite(mach) and mach >= 2:
        return min(f_rho_i, f_d_i), 'ρ_i' if f_rho_i <= f_d_i else 'd_i'
    return f_ci, 'f_ci'


def name_range(lo: float, hi: float, position: int, f_corr: Optional[float] = None,
               ion_f: Optional[float] = None, electron_f: Optional[float] = None) -> str:
    """Name a spectral range from where it sits against the characteristic frequencies, not from its slope.

      f < f_corr          energy-containing scales; f_corr = 1/(2π τ_c), τ_c the correlation time
      f_corr < f < f_i    MHD scales, the usual name in the magnetosheath, where a −5/3 inertial range is
                          often missing (Huang et al. 2017; Rakhmanova et al. 2024)
      around f_i          ion transition (Sahraoui et al. 2010; Kiyani et al. 2015)
      f_i < f < f_e       sub-ion scales (Alexandrova et al. 2009)
      f > f_e             electron scales (Alexandrova et al. 2012; Sahraoui et al. 2013)
    Without the ion frequency f_i the ranges are only numbered.
    """
    if not ion_f:
        return f"Range {position + 1}"
    edges = [0.0, f_corr or 0.0, ion_f, electron_f or np.inf, np.inf]
    zones = ["Energy-containing scales", "MHD scales", "Sub-ion scales", "Electron scales"]
    l0, l1 = np.log10(lo), np.log10(hi)
    width = max(l1 - l0, 1e-9)
    share = []
    for a, b in zip(edges[:-1], edges[1:]):
        a = np.log10(a) if a > 0 else -np.inf
        b = np.log10(b) if np.isfinite(b) else np.inf
        share.append(max(0.0, min(l1, b) - max(l0, a)) / width)
    if max(share) < 0.65 and lo < ion_f < hi and l1 - l0 <= 1.0:
        return "Ion transition"
    a, *_, b = [i for i in range(4) if share[i] >= 0.25] * 2
    return zones[a] if a == b else f"{zones[a].replace(' scales', '')} to {zones[b][0].lower()}{zones[b][1:]}"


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

    Positions are (N, 3) in R_E, the upstream conditions at the same times. The bow shock is symmetric about the
    aberrated x axis: the y of the model plane is ±√(y² + z²) with the sign of y. The margins, in R_E, say what
    counts as near a boundary, about the scatter of the models.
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

    On import geopack writes into its own package and downloads the coefficients, which fails on a read-only host.
    It is therefore loaded from source with the bundled coefficients.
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

    pdyn (nPa), dst (nT, SYM-H as its proxy), by and bz (GSM, nT) are the upstream conditions at the same times.
    external=False gives IGRF alone. Returns GSM and GSE components and the dipole tilt in degrees.
    """
    geopack, t96 = _geopack()
    t_unix = np.asarray(times, dtype='datetime64[ns]').astype(np.int64) / 1e9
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
