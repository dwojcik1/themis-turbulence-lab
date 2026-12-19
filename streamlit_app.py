"""
THEMIS Turbulence Lab
=====================
Turbulence diagnostics for THEMIS and ARTEMIS data in the browser. Data are
loaded with PySPEDAS; the analysis follows the MMS Turbulence Lab.
"""

import time
from contextlib import contextmanager

import streamlit as st

# MUST be the first Streamlit command
st.set_page_config(page_title="THEMIS Turbulence Lab", page_icon="assets/favicon.png", layout="wide",
                   initial_sidebar_state="expanded")

import numpy as np

from styles import apply_custom_css
from physics import compute_psd_welch
from themis_data import INSTRUMENTS, PROBES, SPECIES, COORDS, MISSION_START, rate_label, spec_label, \
    expected_samples

APP_NAME = "THEMIS Turbulence Lab"
MAX_SAMPLES = 8_000_000      # per product: keeps a free Streamlit Cloud instance within memory


# ============================================================================
# Utilities
# ============================================================================

@contextmanager
def _timed(label: str, enabled: bool, container=None):
    if not enabled:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        (container if container is not None else st).caption(f"Timing: {label} {time.perf_counter() - start:.2f}s")


def _break_gaps(sub, full):
    """Insert one NaN row just after every data gap (step > 3 cadences) so lines are not drawn across it."""
    import pandas as pd
    t = full.index.values.astype('datetime64[ns]').astype('int64')
    if len(t) < 3:
        return sub
    d = np.diff(t)
    dt = np.median(d[:20_000])
    gaps = np.nonzero(d > 3 * dt)[0]
    if not len(gaps) or len(gaps) > 5000:
        return sub
    nan_rows = pd.DataFrame(np.nan, columns=sub.columns, index=pd.to_datetime(t[gaps] + d[gaps] // 2))
    return pd.concat([sub, nan_rows]).sort_index()


def _subsample_minmax(df, target_pts: int):
    """About target_pts rows for display, keeping each bucket's min and max so spikes survive."""
    n = len(df)
    if target_pts <= 0 or n <= target_pts:
        return df
    cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    n_buckets = max(1, target_pts // (2 * max(1, len(cols))))
    size = int(np.ceil(n / n_buckets))
    keep = [np.array([0, n - 1])]
    starts = np.arange(n_buckets) * size
    for c in cols:
        col = df[c].to_numpy()
        if col.dtype.kind != 'f':
            col = col.astype(np.float64)
        nan = np.isnan(col)
        buf = np.empty(n_buckets * size, dtype=col.dtype)
        buf[:n] = col
        buf[:n][nan] = np.inf
        buf[n:] = np.inf
        keep.append(starts + buf.reshape(n_buckets, size).argmin(axis=1))
        buf[:n][nan] = -np.inf
        buf[n:] = -np.inf
        keep.append(starts + buf.reshape(n_buckets, size).argmax(axis=1))
    idx = np.unique(np.clip(np.concatenate(keep), 0, n - 1))
    return df.iloc[idx]


def _subsample_df(df, target_pts: int):
    return _break_gaps(_subsample_minmax(df, target_pts), df)


def _show(fig, key: str, config=None):
    from plots import PLOTLY_CONFIG
    st.plotly_chart(fig, width="stretch", config=config or PLOTLY_CONFIG, key=f"fig_{key}")


def _period(df) -> str:
    a, b = df.index[0], df.index[-1]
    if a.date() == b.date():
        return f"between {a:%H:%M:%S} and {b:%H:%M:%S} UT on {a.day} {a:%B %Y}"
    return f"between {a:%d %B %Y %H:%M} and {b:%d %B %Y %H:%M} UT"


def _table_html(rows) -> str:
    return ("<table class='lab-stats'>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
            + "</table>")


def _duration_text(start, end) -> str:
    seconds = int((end - start).total_seconds())
    if seconds <= 0:
        return ""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return " ".join(p for p in (f"{h} h" if h else "", f"{m} min" if m else "", f"{s} s" if s else "") if p)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def cached_psd(data, time_data, fs_override: float = 0.0):
    fs = fs_override if fs_override and fs_override > 0 else None
    return compute_psd_welch(np.asarray(data), np.asarray(time_data, dtype='datetime64[ns]'), fs_override=fs)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=48)
def load_product(inst: str, rate: str, probe: str, trange: tuple, coord: str, species: str = 'i') -> dict:
    """One product of one probe (cached for every session of this server)."""
    from themis_data import load
    return load(inst, rate, probe, trange, coord, species)


# ============================================================================
# Requests, shareable links
# ============================================================================

PAGES = {}
_FMT = '%Y-%m-%d %H:%M:%S'
_LINK_FMT = '%Y-%m-%dT%H:%M:%S'


def _go(page: str):
    st.switch_page(PAGES[page], query_params=_share_params() or None)


def _spec_code(sp: dict) -> str:
    return ".".join(x for x in (sp['inst'], sp['rate'], sp.get('species') or '') if x)


def _share_params() -> dict:
    req = st.session_state.get('request')
    if not st.session_state.get('data_loaded') or not req:
        return {}
    return {'probe': req['probe'], 't0': req['trange'][0].replace(' ', 'T'),
            't1': req['trange'][1].replace(' ', 'T'), 'c': req['coord'],
            'p': [_spec_code(sp) for sp in req['specs']]}


def _request_from_link():
    """The request in the address, or None. Raises ValueError for a malformed link."""
    from datetime import datetime
    qp = st.query_params
    if not {'probe', 't0', 't1', 'p'} <= set(qp.keys()):
        return None
    probe = qp.get('probe')
    if probe not in PROBES:
        raise ValueError(f"unknown probe '{probe}'")
    t0, t1 = (datetime.strptime(qp.get(k), _LINK_FMT) for k in ('t0', 't1'))
    if not t0 < t1:
        raise ValueError("the interval ends before it starts")
    coord = qp.get('c') or 'gse'
    if coord not in COORDS:
        raise ValueError(f"unknown coordinate system '{coord}'")
    specs = []
    for item in qp.get_all('p'):
        parts = item.split('.')
        inst, rate = parts[0], parts[1] if len(parts) > 1 else ''
        if inst not in INSTRUMENTS or rate not in INSTRUMENTS[inst].rates:
            raise ValueError(f"unknown product '{item}'")
        species = parts[2] if len(parts) > 2 else ('i' if INSTRUMENTS[inst].species else '')
        specs.append({'inst': inst, 'rate': rate, 'species': species})
    return {'probe': probe, 'trange': [t0.strftime(_FMT), t1.strftime(_FMT)], 'coord': coord, 'specs': specs}


def _open_link():
    """Load the request in the address once per session, when nothing is loaded yet."""
    if st.session_state.get('data_loaded') or st.session_state.get('link_tried'):
        return
    st.session_state['link_tried'] = True
    try:
        req = _request_from_link()
    except ValueError as e:
        st.session_state['link_error'] = f"The link could not be read: {e}"
        return
    if not req:
        return
    with st.spinner("Loading the linked interval"):
        errors = _run_load(req)
    if st.session_state.get('request') != req:
        st.session_state['link_error'] = "Could not load the linked interval: " + ("; ".join(errors) or "no data")
    else:
        _set_form(req)


def _sync_link():
    want = _share_params()
    if not want:
        return
    have = {k: (st.query_params.get_all(k) if k == 'p' else st.query_params.get(k)) for k in st.query_params.keys()}
    if have != want:
        st.query_params.from_dict(want)


def _share_link() -> str:
    from urllib.parse import urlencode
    base = (st.context.url or '').split('?')[0]
    return f"{base}?{urlencode(_share_params(), doseq=True)}"


def _request_summary(req: dict) -> tuple:
    products = " + ".join(spec_label(s) for s in req['specs'])
    t0, t1 = req['trange']
    when = f"{t0[:16]} – {t1[11:16] if t0[:10] == t1[:10] else t1[:16]}"
    return products, f"TH{req['probe'].upper()}", when


def _run_load(req: dict) -> list:
    """Load every product of a request into the session. Returns the errors."""
    import pandas as pd
    datasets, errors = {}, []
    trange = tuple(req['trange'])
    seconds = (pd.Timestamp(trange[1]) - pd.Timestamp(trange[0])).total_seconds()
    with _timed("Download", st.session_state.get("perf_telemetry", False)):
        for sp in req['specs']:
            if expected_samples(sp, seconds) > MAX_SAMPLES:
                errors.append(f"{spec_label(sp)}: about {expected_samples(sp, seconds):,.0f} samples, more than "
                              f"the {MAX_SAMPLES:,} this app handles; choose a shorter interval")
                continue
            try:
                loaded = load_product(sp['inst'], sp['rate'], req['probe'], trange, req['coord'],
                                      sp.get('species') or 'i')
            except Exception as e:
                errors.append(f"{spec_label(sp)}: {e}")
                continue
            for k, df in loaded.items():
                key = k
                while key in datasets:
                    key += "'"
                datasets[key] = df
    if not datasets:
        return errors or ["no data"]
    st.session_state.data = datasets
    st.session_state.data_loaded = True
    st.session_state.subsample_cache = {}
    st.session_state.load_warnings = errors
    st.session_state.download_info = {'probe': req['probe'], 'trange': list(trange), 'coord': req['coord']}
    st.session_state.request = {k: (list(v) if k == 'trange' else v) for k, v in req.items()}
    return errors


def _shift_request(direction: int):
    """Load the same products for the previous (-1) or next (+1) window of the same length."""
    from datetime import datetime
    req = st.session_state.get('request')
    if not req:
        return
    t0, t1 = (datetime.strptime(t, _FMT) for t in req['trange'])
    d = (t1 - t0) * direction
    new = dict(req, trange=[(t0 + d).strftime(_FMT), (t1 + d).strftime(_FMT)])
    errors = _run_load(new)
    if st.session_state.get('request', {}).get('trange') != new['trange']:
        st.session_state['sidebar_error'] = "; ".join(errors)
    else:
        _set_form(new)


def _set_form(req: dict):
    """Put a request back into the data form."""
    from datetime import datetime
    a, b = (datetime.strptime(t, _FMT) for t in req['trange'])
    st.session_state["start_date"], st.session_state["start_time"] = a.date(), a.time()
    st.session_state["end_date"], st.session_state["end_time"] = b.date(), b.time()
    st.session_state["probe"] = req['probe']
    st.session_state["coord"] = req['coord']
    st.session_state["instruments"] = [sp['inst'] for sp in req['specs']]
    for sp in req['specs']:
        st.session_state[f"rate_{sp['inst']}"] = sp['rate']
        if INSTRUMENTS[sp['inst']].species:
            st.session_state["esa_species"] = sp.get('species') or 'i'


# ============================================================================
# Data form
# ============================================================================

APP_LEDE = (
    "Load field and plasma data from NASA's THEMIS mission and its two ARTEMIS probes in lunar orbit, "
    "then study an interval in one place: plasma parameters, power and wavelet spectra with spectral "
    "ranges classified by plasma scale, PDFs, turbulence intensity, structure functions, scale-dependent "
    "kurtosis, the energy cascade rate and PVI. Data are read with PySPEDAS from the THEMIS data server "
    "at UC Berkeley."
)

# Starting points with data on every instrument (checked)
EXAMPLE_EVENTS = [
    ("Substorm onset in the near-Earth tail, THEMIS D (Angelopoulos et al. 2008)", 'd',
     "2008-02-26 04:00:00", "2008-02-26 05:00:00",
     [{'inst': 'fgm', 'rate': 'fgl', 'species': ''}, {'inst': 'esa', 'rate': 'r', 'species': 'ie'}]),
    ("Solar wind upstream of the Moon, ARTEMIS P2 (THEMIS C)", 'c',
     "2015-01-20 12:00:00", "2015-01-20 14:00:00",
     [{'inst': 'fgm', 'rate': 'fgs', 'species': ''}, {'inst': 'esa', 'rate': 'r', 'species': 'ie'}]),
]


def _use_example():
    choice = st.session_state.get("example_event")
    for name, probe, t0, t1, specs in EXAMPLE_EVENTS:
        if name == choice:
            _set_form({'probe': probe, 'trange': [t0, t1], 'coord': st.session_state.get('coord', 'gse'),
                       'specs': specs})
    st.session_state["example_event"] = None


def _sync_end_date():
    st.session_state["end_date"] = st.session_state["start_date"]


def render_data_loader():
    from datetime import date, datetime, time as dtime
    st.markdown(f"## {APP_NAME}")
    st.markdown(f"<p class='lede'>{APP_LEDE}</p>", unsafe_allow_html=True)

    req = st.session_state.get('request')
    if st.session_state.get('data_loaded') and req:
        products, sc, when = _request_summary(req)
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown(f"<div class='loaded-banner'><span>Loaded</span> {products}, {sc}, {when}</div>",
                    unsafe_allow_html=True)
        if c2.button("Back to Analysis", width="stretch"):
            _go('ts')

    defaults = {"probe": 'd', "coord": 'gse', "instruments": ['fgm', 'esa'], "esa_species": 'ie',
                "start_date": date(2008, 2, 26), "end_date": date(2008, 2, 26),
                "start_time": dtime(4, 0), "end_time": dtime(5, 0)}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    with st.container(border=True):
        st.selectbox("Start from an example", [e[0] for e in EXAMPLE_EVENTS], index=None, key="example_event",
                     placeholder="Pick a published interval to fill in the form", on_change=_use_example)
        c1, c2 = st.columns(2)
        probe = c1.selectbox("Probe", list(PROBES), key="probe", format_func=PROBES.get)
        coord = c2.selectbox("Coordinates", list(COORDS), key="coord", format_func=COORDS.get,
                             help="For vector fields. Position is in GSE or GSM; DSL falls back to GSE there.")
        insts = st.multiselect("Instruments", list(INSTRUMENTS), key="instruments",
                               format_func=lambda k: f"{INSTRUMENTS[k].short}: {INSTRUMENTS[k].name}")
        specs = []
        if insts:
            cols = st.columns(len(insts))
            for col, k in zip(cols, insts):
                inst = INSTRUMENTS[k]
                rates = list(inst.rates)
                if st.session_state.get(f"rate_{k}") not in rates:
                    st.session_state[f"rate_{k}"] = rates[0] if k != 'fgm' else 'fgl'
                rate = col.selectbox(f"{inst.short} data rate", rates, key=f"rate_{k}",
                                     format_func=lambda r, k=k: rate_label(k, r), help=inst.note or None)
                species = ''
                if inst.species:
                    species = col.selectbox("Species", ['i', 'e', 'ie'], key="esa_species",
                                            format_func=lambda s: " and ".join(SPECIES[x] for x in s))
                specs.append({'inst': k, 'rate': rate, 'species': species})

        today = date.today()
        t1, t2, t3, t4 = st.columns(4)
        t1.date_input("Start date", key="start_date", min_value=MISSION_START, max_value=today,
                      format="YYYY-MM-DD", on_change=_sync_end_date)
        t2.time_input("Start time (UTC)", key="start_time", step=60)
        t3.date_input("End date", key="end_date", min_value=MISSION_START, max_value=today, format="YYYY-MM-DD")
        t4.time_input("End time (UTC)", key="end_time", step=60)
        start = datetime.combine(st.session_state["start_date"], st.session_state["start_time"])
        end = datetime.combine(st.session_state["end_date"], st.session_state["end_time"])
        seconds = (end - start).total_seconds()

        problems = []
        if seconds <= 0:
            problems.append("The end must be after the start.")
        if not specs:
            problems.append("Choose at least one instrument.")
        for sp in specs:
            n = expected_samples(sp, max(seconds, 0))
            if n > MAX_SAMPLES:
                problems.append(f"{spec_label(sp)}: about {n:,.0f} samples in {_duration_text(start, end)}, more "
                                f"than {MAX_SAMPLES:,}. Choose a shorter interval or a lower rate.")
        for p in problems:
            st.caption(p)
        if seconds > 0 and specs and not problems:
            st.caption(f"{_duration_text(start, end)} of {PROBES[probe]}. Files are fetched by day from "
                       "themis.ssl.berkeley.edu, so the first load of a day takes longer; burst and wave products "
                       "exist only in parts of each orbit.")
        if st.button("Load Data", type="primary", disabled=bool(problems)):
            new = {'probe': probe, 'trange': [start.strftime(_FMT), end.strftime(_FMT)], 'coord': coord,
                   'specs': specs}
            with st.spinner("Loading THEMIS data with PySPEDAS"):
                errors = _run_load(new)
            if st.session_state.get('request') == new:
                for e in errors:
                    st.warning(f"Not loaded: {e}")
                _go('ts')
            else:
                st.error("Nothing could be loaded: " + "; ".join(errors))

    with st.expander("About THEMIS and ARTEMIS"):
        st.markdown(
            "THEMIS (Time History of Events and Macroscale Interactions during Substorms) launched five identical "
            "probes in February 2007 to time the onset of substorms in the magnetotail "
            "([Angelopoulos 2008](https://doi.org/10.1007/s11214-008-9336-1)). Since 2010–2011 probes B and C "
            "orbit the Moon as ARTEMIS and sample the solar wind, the magnetosheath and the distant tail; "
            "probes A, D and E remain in near-Earth orbits. Each probe carries a fluxgate (FGM) and a search-coil "
            "(SCM) magnetometer, an electric field instrument (EFI), electrostatic analysers (ESA) and solid state "
            "telescopes (SST). Survey data cover each orbit; fast survey and burst data cover selected parts.")
    st.markdown(
        """
        <div class="ack">
            We acknowledge NASA contract NAS5-02099 and V. Angelopoulos for use of data from the THEMIS mission,
            C. W. Carlson and J. P. McFadden for ESA data, K. H. Glassmeier, U. Auster and W. Baumjohann for FGM
            data, J. W. Bonnell and F. S. Mozer for EFI data, and A. Roux and O. Le Contel for SCM data.
            <p class="author">Built by <a href="https://dwojcik1.github.io" target="_blank">Dariusz A. Wójcik</a></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# Sidebar
# ============================================================================

_RESOLUTIONS = [2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 0]


def _sb_label(text: str, first: bool = False):
    st.markdown(f"<div class='sb-label{' first' if first else ''}'>{text}</div>", unsafe_allow_html=True)


def _render_export(data: dict):
    keys = [k for k, v in data.items() if hasattr(v, 'to_csv')]
    name = keys[0] if len(keys) == 1 else st.selectbox("Dataset", keys, key="export_dataset")
    fmt = st.selectbox("Format", ["CSV (.csv)", "Text (.txt)"], key="export_format")
    df = data[name]
    stem = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
    probe = st.session_state.get('download_info', {}).get('probe', '')
    sep, ext, mime = (',', 'csv', 'text/csv') if fmt.startswith("CSV") else ('\t', 'txt', 'text/plain')
    st.download_button(f"Download {ext.upper()}", data=lambda: df.to_csv(sep=sep), file_name=f"th{probe}_{stem}.{ext}",
                       mime=mime, width="stretch", on_click="ignore")


def render_sidebar() -> int:
    import pandas as pd
    with st.sidebar:
        # Logo at the top of the sidebar (placed by CSS in the header row); opens the home page
        if st.button("THEMIS Turbulence Laboratory, home", key="sb_logo"):
            _go('load')
        data = st.session_state.get('data') or {}
        loaded = st.session_state.get('data_loaded', False) and data
        req = st.session_state.get('request')
        pts = 50_000
        if loaded and req:
            _sb_label("Loaded data", first=True)
            products, sc, when = _request_summary(req)
            st.markdown(f"<div class='sb-card'><b>{products}</b><br>{sc}, "
                        f"{_duration_text(*[pd.Timestamp(t) for t in req['trange']])}"
                        f"<br><span class='mono'>{when}</span></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            if c1.button("← Earlier", width="stretch", help="Same products, the window just before this one"):
                with st.spinner("Loading"):
                    _shift_request(-1)
                st.rerun()
            if c2.button("Later →", width="stretch", help="Same products, the window just after this one"):
                with st.spinner("Loading"):
                    _shift_request(+1)
                st.rerun()
            if err := st.session_state.pop('sidebar_error', None):
                st.caption(f"Could not load that window: {err}")
            if st.button("New Request", width="stretch", help="Back to the data form, filled in with this request"):
                _go('load')

            _sb_label("Display")
            largest = max((len(v) for v in data.values() if isinstance(v, pd.DataFrame)), default=0)
            if st.session_state.get("plot_res") not in _RESOLUTIONS:
                st.session_state["plot_res"] = 50_000
            res = st.select_slider("Plot resolution", _RESOLUTIONS, key="plot_res",
                                   format_func=lambda v: "Full" if v == 0 else f"{v // 1000}k",
                                   help="Points drawn per time-series plot. Each time bin keeps its minimum and "
                                        "maximum, so spikes stay visible. Analysis always uses every sample.")
            pts = res or 10 ** 12
            if largest:
                shown = min(pts, largest)
                st.caption(f"{shown:,} of {largest:,} samples drawn ({100 * shown / largest:.0f}%)")

            _sb_label("Tools")
            c1, c2 = st.columns(2)
            with c1.popover("Export", width="stretch"):
                _render_export(data)
            with c2.popover("Share Link", width="stretch"):
                st.caption("This link reopens the same probe, products, interval and page. "
                           "The address bar holds it too.")
                st.code(_share_link(), language=None, wrap_lines=True)
        st.checkbox("Show timing", key="perf_telemetry", help="Show how long downloads and computations take")
        st.markdown("<div class='sidebar-author'>Built by "
                    "<a href='https://dwojcik1.github.io' target='_blank'>Dariusz A. Wójcik</a></div>",
                    unsafe_allow_html=True)
    st.session_state["subsample_pts"] = pts
    return pts


# ============================================================================
# Shared helpers for the analysis pages
# ============================================================================

_MAGNITUDES = ('bt', 'et', 'vt')


def _probe_of(df, info) -> str:
    return str(getattr(df, 'attrs', {}).get('probe') or info.get('probe', '?')).upper()


def _interval_title(probe, label, coord, index) -> str:
    a, b = index[0], index[-1]
    if a.date() == b.date():
        parts = (f"TH{probe}", label, coord, a.strftime('%d %B %Y'), f"{a:%H:%M:%S} – {b:%H:%M:%S}")
    else:
        parts = (f"TH{probe}", label, coord, f"{a:%d %b %Y %H:%M} – {b:%d %b %Y %H:%M}")
    return " | ".join(p for p in parts if p)


def _psd_unit(unit: str) -> str:
    if not unit:
        return "a.u."
    return f"{unit}²/Hz" if unit.isalpha() else f"({unit})²/Hz"


def _unit_of(key, df) -> str:
    return getattr(df, 'attrs', {}).get('unit', '')


def _cadence(df) -> float:
    return float(np.median(np.diff(df.index.values[:20_000]).astype('int64')) / 1e9) if len(df) > 1 else float('nan')


def _dataset_line(key, df, info) -> str:
    probe = _probe_of(df, info)
    instr = df.attrs.get('instrument', str(key).split()[0])
    rate = df.attrs.get('rate', '')
    inst_key = instr.lower()
    rate_txt = rate_label(inst_key, rate).split(',')[0].lower() if inst_key in INSTRUMENTS else rate
    dt = _cadence(df)
    cadence = f"{1 / dt:.4g} samples/s" if dt and dt <= 1 else f"one sample every {dt:.3g} s"
    return f"TH{probe} {instr} {rate_txt}, level {df.attrs.get('level', 'L2')}, {cadence}, {len(df):,} samples"


def _data_sentence(key, df, info) -> str:
    coord = (df.attrs.get('coord') or '') if df.attrs.get('kind') == 'vector' else ''
    return f"{_dataset_line(key, df, info)}{f' ({coord})' if coord else ''}, {_period(df)}"


def _valid(datasets: dict) -> dict:
    import pandas as pd
    return {k: v for k, v in datasets.items() if isinstance(v, pd.DataFrame) and not v.empty}


def _lines(datasets: dict) -> dict:
    return {k: v for k, v in _valid(datasets).items() if v.attrs.get('kind') != 'spectrogram'}


def _components(df) -> list:
    return [c for c in df.columns if str(c).lower() not in ('bt', 'vt', 'et', 'r', 'n', 't_par', 't_perp', 't')
            and df.attrs.get('kind') == 'vector'][:3]


def _col_name(col) -> str:
    return {'bt': '|B|', 'et': '|E|', 'vt': '|V|'}.get(str(col).lower(), str(col))


def _var_label(df, col) -> str:
    return f"trace of {df.attrs.get('label') or 'the vector'}" if col == "Trace" else _col_name(col)


def _subsampled(key, df, subsample_pts):
    cache_key = f"{key}_{subsample_pts}_{len(df)}"
    cache = st.session_state.setdefault('subsample_cache', {})
    if cache_key not in cache:
        cache[cache_key] = _subsample_df(df, subsample_pts)
        while len(cache) > 16:
            cache.pop(next(iter(cache)))
    return cache[cache_key]


def _on_grid(df, cols):
    """Columns on a uniform time grid at the median cadence, NaN in data gaps.
    Returns (times, values (n, len(cols)), dt seconds)."""
    import pandas as pd
    t_ns = df.index.values.astype('datetime64[ns]').astype('int64')
    dt = float(np.median(np.diff(t_ns[:20_000]))) / 1e9 if len(t_ns) > 1 else 1.0
    n = int(round((t_ns[-1] - t_ns[0]) / (dt * 1e9))) + 1
    if n > 3 * len(t_ns) + 10:
        return df.index, df[cols].to_numpy(dtype=np.float64), dt
    grid = np.full((n, len(cols)), np.nan)
    slot = np.clip(np.round((t_ns - t_ns[0]) / (dt * 1e9)).astype(np.int64), 0, n - 1)
    grid[slot] = df[cols].to_numpy(dtype=np.float64)
    return pd.to_datetime(t_ns[0] + np.arange(n) * dt * 1e9), grid, dt


# ============================================================================
# Time series
# ============================================================================

def _line_panel(key, df, subsample_pts):
    from plots import COMPONENT_COLORS
    plot_df = _subsampled(key, df, subsample_pts)
    scalar = df.attrs.get('kind') == 'scalar'
    traces = []
    for i, c in enumerate(plot_df.columns):
        if scalar:
            color = ["#000000", "#d62728", "#1f77b4", "#2ca02c"][i % 4]
        elif str(c).lower() in ('bt', 'vt', 'et', 'r'):
            color = '#000000'
        else:
            color = COMPONENT_COLORS[i % 3]
        name = f"|{df.attrs.get('label', '')}|" if str(c).lower() in _MAGNITUDES else str(c)
        traces.append((name, plot_df.index, plot_df[c].to_numpy(), color))
    coord, unit = df.attrs.get('coord', ''), df.attrs.get('unit', '')
    return {'kind': 'lines', 'traces': traces,
            'ytitle': f"{key}{f' {coord}' if coord else ''}" + (f"<br>[{unit}]" if unit else ""),
            'log': key.endswith(('density', 'temperature'))}


def _spectrogram_panel(key, df):
    return {'kind': 'spectrogram', 'df': df, 'unit': df.attrs.get('unit', ''),
            'energy_unit': df.attrs.get('energy_unit', 'eV'), 'label': df.attrs.get('label', 'Flux'),
            'ytitle': f"{key}<br>E [{df.attrs.get('energy_unit', 'eV')}]"}


def render_time_series_analysis(datasets: dict, info: dict, subsample_pts: int):
    from plots import plot_time_series, plot_stack, plot_spectrogram, auto_legend
    st.markdown("### Time Series")
    for warning in st.session_state.get('load_warnings') or []:
        st.warning(f"Not loaded: {warning}")
    valid = _valid(datasets)
    layout = "Stacked Panels"
    if len(valid) > 1:
        layout = st.segmented_control("Layout", ["Stacked Panels", "One Plot per Dataset"], default="Stacked Panels",
                                      key="ts_layout", label_visibility="collapsed") or "Stacked Panels"
    if len(valid) > 1 and layout == "Stacked Panels":
        budget = max(2000, subsample_pts // max(1, len(valid)))
        panels = [(_spectrogram_panel(k, df) if df.attrs.get('kind') == 'spectrogram'
                   else _line_panel(k, df, budget)) for k, df in valid.items()]
        first = next(iter(valid.values()))
        _show(plot_stack(panels, title=_interval_title(_probe_of(first, info), '', '', first.index)), "stack")
        st.caption("All panels share the time axis: zoom one and the others follow. Click a legend item to show "
                   "or hide it; double-click to reset.")
        for k, df in valid.items():
            st.caption(f"{k}: {_dataset_line(k, df, info)}")
        return
    for key, df in valid.items():
        probe = _probe_of(df, info)
        if df.attrs.get('kind') == 'spectrogram':
            fig = plot_spectrogram(df, title=_interval_title(probe, key, '', df.index), unit=df.attrs.get('unit', ''),
                                   energy_unit=df.attrs.get('energy_unit', 'eV'), label=df.attrs.get('label', 'Flux'))
            _show(fig, f"spec_{key}")
            st.caption(f"{len(df):,} spectra × {df.shape[1]} energy channels, colour is log₁₀ energy flux "
                       f"[{df.attrs.get('unit', '')}]. The PSD page treats each channel as a variable.")
            continue
        kind = df.attrs.get('kind', 'scalar')
        unit = df.attrs.get('unit', '')
        meta = {'label': df.attrs.get('label', key), 'unit': f"[{unit}]" if unit else '', 'type': kind}
        coord = df.attrs.get('coord', '') if kind == 'vector' else ''
        plot_df = _subsampled(key, df, subsample_pts)
        fig = auto_legend(plot_time_series(plot_df, meta, title=_interval_title(probe, key, coord, df.index)), width=1100)
        _show(fig, f"ts_{key}")
        st.caption(f"{_dataset_line(key, df, info)}{f', {coord}' if coord else ''}, {len(plot_df):,} points drawn")


# ============================================================================
# Interval summary
# ============================================================================

def render_summary_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from scipy import stats as sst
    from physics import data_quality, correlation_time
    st.markdown("### Interval Summary")
    valid = _valid(datasets)
    st.markdown("#### Data coverage")
    rows = []
    for k, df in valid.items():
        q = data_quality(df.index.values)
        nan = float(np.mean(~np.isfinite(df.to_numpy(dtype=np.float64)))) if df.size else 0.0
        rows.append({'Dataset': k, 'Samples': f"{len(df):,}",
                     'Cadence': f"{q['dt']:.4g} s" if q['dt'] >= 0.01 else f"{1 / q['dt']:.4g} /s",
                     'Duration': _duration_text(df.index[0], df.index[-1]) or f"{q['duration']:.3g} s",
                     'Coverage': f"{100 * q['coverage']:.1f} %", 'Gaps': q['gaps'],
                     'Longest gap': f"{q.get('longest_gap', 0):.3g} s", 'Missing values': f"{100 * nan:.2f} %"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("A gap is a step longer than 1.5 times the median cadence. Coverage is the fraction of the "
               "interval with data.")

    vectors = {k: df for k, df in _lines(valid).items() if len(_components(df)) == 3 and k != 'Position'}
    if vectors:
        st.markdown("#### Fluctuations of vector fields")
        rows = []
        for k, df in vectors.items():
            v = df[_components(df)].to_numpy(dtype=np.float64)
            v = v[np.all(np.isfinite(v), axis=1)]
            if len(v) < 10:
                continue
            dt = _cadence(df)
            mean = v.mean(axis=0)
            b0 = float(np.linalg.norm(mean))
            cov = np.cov(v.T)
            db = float(np.sqrt(np.trace(cov)))
            eig, vecs = np.linalg.eigh(cov)
            ang = float(np.degrees(np.arccos(min(1.0, abs(vecs[:, 0] @ mean) / (b0 or 1)))))
            tau_c = correlation_time(v, dt)
            half = len(v) // 2
            drift = float(np.linalg.norm(v[:half].mean(axis=0) - v[half:].mean(axis=0)) / db) if db else float('nan')
            unit = _unit_of(k, df)
            rows.append({'Dataset': k, 'Mean |⟨V⟩|': f"{b0:.4g} {unit}", 'δ RMS': f"{db:.4g} {unit}",
                         'δ / |⟨V⟩|': f"{db / b0:.3g}" if b0 else "n/a",
                         'Variance ratios λ₁/λ₂, λ₂/λ₃': f"{eig[2] / eig[1]:.2g}, {eig[1] / eig[0]:.2g}",
                         'Min. variance vs mean': f"{ang:.0f}°",
                         'τ_c': f"{tau_c:.3g} s" if np.isfinite(tau_c) else "> interval",
                         'T / τ_c': f"{len(v) * dt / tau_c:.0f}" if np.isfinite(tau_c) else "< 1",
                         'Mean drift / δ': f"{drift:.2f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("δ RMS = √(trace of the covariance). Variance ratios come from the covariance eigenvalues "
                   "λ₁ ≥ λ₂ ≥ λ₃ (minimum variance analysis); the angle is between the minimum-variance direction "
                   "and the mean. τ_c: correlation time (autocorrelation 1/e). T/τ_c counts independent samples. "
                   "Mean drift / δ compares the means of the two halves; above about 0.5 the interval is not "
                   "stationary.")

    if 'Position' in valid:
        pos = valid['Position'].median()
        st.caption(f"Median position: X = {pos['X']:.1f}, Y = {pos['Y']:.1f}, Z = {pos['Z']:.1f} R_E "
                   f"({valid['Position'].attrs.get('coord', '')}), R = {pos['R']:.1f} R_E")

    st.markdown("#### Variables")
    rows = []
    for k, df in _lines(valid).items():
        dt = _cadence(df)
        for c in df.columns:
            x = df[c].to_numpy(dtype=np.float64)
            f = x[np.isfinite(x)]
            if len(f) < 4:
                continue
            rows.append({'Dataset': k, 'Variable': f"|{df.attrs.get('label', '')}|" if str(c).lower() in _MAGNITUDES
                         else str(c), 'Unit': _unit_of(k, df), 'Mean': f"{f.mean():.4g}", 'σ': f"{f.std(ddof=1):.4g}",
                         'Min': f"{f.min():.4g}", 'Max': f"{f.max():.4g}", 'Skewness': f"{sst.skew(f):.2f}",
                         'Flatness': f"{sst.kurtosis(f, fisher=False):.2f}",
                         'τ_c [s]': f"{correlation_time(x, dt):.3g}"})
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download Summary (CSV)", table.to_csv(index=False), "themis_interval_summary.csv",
                           "text/csv", on_click="ignore")


# ============================================================================
# Plasma parameters
# ============================================================================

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
                raise ValueError("moments missing in this interval")
        except Exception as e:
            errors.append(f"{rate_label('esa', rate)}: {e}")
            continue
        return dict(b=b, n_i=dens['Ion'], n_e=dens['Electron'], t_i=temp['Ion'], t_e=temp['Electron'], v=v,
                    v_vec=np.nanmean(vi[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), axis=0),
                    b_vec=np.nanmean(fgm[['Bx', 'By', 'Bz']].to_numpy(dtype=float), axis=0),
                    source=f"FGM spin fit and ESA {rate_label('esa', rate).split(',')[0].lower()} moments")
    raise ValueError("no ESA moments for this interval (" + "; ".join(errors) + ")")


_SCALE_MARKS = [('Ion gyrofrequency f_ci', 'f<sub>ci</sub>'), ('Taylor frequency of ρ_i', 'ρ<sub>i</sub>'),
                ('Taylor frequency of d_i', 'd<sub>i</sub>'), ('Lower hybrid frequency f_LH', 'f<sub>LH</sub>'),
                ('Taylor frequency of d_e', 'd<sub>e</sub>'), ('Taylor frequency of ρ_e', 'ρ<sub>e</sub>')]


def _plasma_params(info, compute: bool = False):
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


def _compute_plasma_button(info, key: str, label: str = "Compute Plasma Parameters"):
    if st.button(label, key=key):
        try:
            with st.spinner("Loading FGM and ESA moments"):
                _plasma_params(info, compute=True)
            st.rerun()
        except Exception as e:
            st.error(str(e))


def render_plasma_page(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    st.markdown("### Plasma Parameters")
    probe = info.get('probe', '').upper()
    res = _plasma_params(info)
    if res is None:
        st.caption(f"Uses |B| from FGM and ion and electron moments from ESA on TH{probe}, as medians over the "
                   "loaded interval. ESA reduced moments are used, full-distribution moments when reduced ones are "
                   "missing. They are downloaded if not loaded already.")
        _compute_plasma_button(info, "pp_compute")
        return
    inp, params = res
    names = list(params)
    groups = [("Plasma", names[:10]), ("Frequencies", names[10:15]), ("Lengths", names[15:19]),
              ("Taylor-shifted frequencies", names[19:])]

    def _table(title, chunk):
        st.markdown(f"**{title}**")
        st.dataframe(pd.DataFrame({'Parameter': chunk, 'Value': [f"{params[n][0]:.4g}" for n in chunk],
                                   'Unit': [params[n][1] for n in chunk]}),
                     hide_index=True, width="stretch", height=35 * (len(chunk) + 1) + 3)
    c1, c2 = st.columns(2)
    with c1:
        _table(*groups[0])
        _table(*groups[2])
    with c2:
        _table(*groups[1])
        _table(*groups[3])
    st.caption(f"TH{probe}, {inp['source']}, medians over the interval. Proton-electron plasma; ESA moments "
               "assume protons. T is the ESA average temperature, v_th = √(2kT/m), ρ = v_th/Ω_c, d = c/ω_p. The "
               "Taylor-shifted frequency f = |V_i| / 2πL puts a length L on the spacecraft-frame frequency axis; it "
               "holds when |V_i| ≫ V_A and fails in slow flows. Mark these frequencies on the PSD and wavelet pages.")
    mach = params['Alfvén Mach number V/V_A'][0]
    if mach < 2:
        st.warning(f"The flow is slow compared with the Alfvén speed (V/V_A = {mach:.2g}). Taylor's hypothesis is "
                   "unreliable here: read the Taylor-shifted frequencies as rough guides only.")


# ============================================================================
# Power spectral density
# ============================================================================

def _psd_of(df, col):
    t = df.index.values.astype('datetime64[ns]')
    total = None
    for c in (_components(df) if col == "Trace" else [col]):
        r = cached_psd(df[c].values, t, 0.0)
        total = r if total is None else type(r)(total.frequencies, total.power + r.power,
                                               total.sampling_frequency, total.nperseg)
    return total


def _parse_freqs(text: str):
    return sorted(float(p.strip()) for p in text.replace(';', ',').split(',') if p.strip())


_RANGE_RULES = (
    "Ranges are named from where they sit, not from their slope: energy-containing below 1/2πτ_c (τ_c, the "
    "correlation time), inertial up to the ion break at the Taylor-shifted frequency of the larger of ρ_i and d_i "
    "(Chen et al. 2014), sub-ion up to the electron break at the Taylor-shifted frequency of ρ_e, sub-electron "
    "above (Alexandrova et al. 2009, 2012; Sahraoui et al. 2010, 2013; Kiyani et al. 2015). A range with no clear "
    "majority on one side of a break is a transition. A range starting above 0.4 of the Nyquist frequency is "
    "instrument roll-off. Typical α are for the magnetic field.")


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _corr_freq_cached(values: np.ndarray, dt: float):
    from physics import correlation_time
    tau = correlation_time(values, dt)
    return 1.0 / (2 * np.pi * tau) if np.isfinite(tau) and tau > 0 else None


def _corr_freq(df, col):
    x = df[_components(df) if col == "Trace" else [col]].to_numpy(dtype=np.float64)
    step = len(x) // 200_000 if len(x) > 400_000 else 1
    x = x[::step]
    dt = float(np.median(np.diff(df.index.values[::step]).astype('timedelta64[ns]').astype(np.int64))) / 1e9
    return _corr_freq_cached(x, dt) if dt > 0 else None


def render_psd_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from physics import spectral_breaks, fit_range, name_range, find_target_alpha_range, RANGE_TYPICAL
    from plots import psd_ranges_plot, PSD_CONFIG
    st.markdown("### Power Spectral Density (PSD)")
    valid = _valid(datasets)
    keys = sorted(valid, key=lambda k: (valid[k].attrs.get('label') not in ('B', 'E'), k == 'Position'))
    c1, c2 = st.columns(2)
    key = c1.selectbox("Dataset", keys, key="psd_dataset") if len(keys) > 1 else keys[0]
    df = valid[key]
    comps = _components(df)
    var_opts = (["Trace"] if len(comps) >= 2 else []) + list(df.columns)
    if st.session_state.get("psd_col") not in var_opts:
        st.session_state["psd_col"] = var_opts[0]
    col = c2.selectbox("Variable", var_opts, key="psd_col",
                       format_func=lambda v: "Trace (sum of components)" if v == "Trace" else _col_name(v))
    try:
        with _timed("PSD", st.session_state.get("perf_telemetry", False)):
            psd = _psd_of(df, col)
    except Exception as e:
        st.error(f"PSD computation failed: {e}")
        return
    f, p = psd.frequencies, psd.power
    ok = (f > 0) & np.isfinite(p) & (p > 0)
    f, p = f[ok], p[ok]
    if len(f) < 10:
        st.error("Too few frequencies for a spectrum. Load a longer interval or a higher data rate.")
        return
    f_lo_data, f_hi_data = float(f[0]), float(f[-1])

    plasma = _plasma_params(info)
    ion_f = electron_f = None
    if plasma:
        prm = plasma[1]
        ion_f = min(prm['Taylor frequency of ρ_i'][0], prm['Taylor frequency of d_i'][0])
        electron_f = prm['Taylor frequency of ρ_e'][0]
        if not (electron_f and np.isfinite(electron_f)):
            electron_f = prm['Taylor frequency of d_e'][0]
    f_corr = _corr_freq(df, col)

    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    mode = c1.segmented_control("Spectral ranges", ["Automatic", "Manual", "Target Index", "None"],
                                default="Automatic", key="psd_fit_mode") or "None"
    refs = c2.checkbox("Reference slopes", key="psd_refs", help="−5/3 and −8/3 guide lines")
    mark = c3.checkbox("Mark plasma scales", value=True, key="pp_mark")

    ranges = []
    if mode == "Automatic":
        a1, a2, a3 = st.columns(3)
        k = a1.number_input("Up to N ranges", 1, 5, 4, key="psd_nranges",
                            help="The best number up to N is chosen by the Bayesian information criterion")
        lo_txt = a2.text_input("Fit from [Hz]", "", key="psd_auto_lo", placeholder=f"{f_lo_data:.3g}")
        hi_txt = a3.text_input("Fit to [Hz]", "", key="psd_auto_hi", placeholder=f"{f_hi_data:.3g}",
                               help="Leave out the highest frequencies when the instrument noise floor shows")
        try:
            ranges = spectral_breaks(f, p, max_ranges=int(k), f_lo=float(lo_txt) if lo_txt.strip() else None,
                                     f_hi=float(hi_txt) if hi_txt.strip() else None)
        except ValueError as e:
            st.error(f"Fit range: {e}")
    elif mode == "Manual":
        auto = spectral_breaks(f, p, max_ranges=3)
        default = ", ".join(f"{b:.3g}" for b in [auto[0][0]] + [r[1] for r in auto]) if auto else ""
        txt = st.text_input("Range boundaries [Hz]", default, key="psd_bounds",
                            help="Comma-separated frequencies; each pair of neighbours is one range.")
        try:
            b = [x for x in _parse_freqs(txt) if f_lo_data <= x <= f_hi_data]
            if len(b) < 2:
                st.error(f"Give at least two frequencies between {f_lo_data:.3g} and {f_hi_data:.3g} Hz")
            ranges = list(zip(b[:-1], b[1:]))
        except ValueError:
            st.error("Boundaries must be numbers separated by commas")
    elif mode == "Target Index":
        alpha_t = st.number_input("Target spectral index α", -6.0, 0.0, -5 / 3, 0.1, format="%.2f",
                                  key="psd_target_alpha", help="Finds the widest range whose local slope stays near this value")
        try:
            lo, hi, _ = find_target_alpha_range(f, p, alpha_t)
            ranges = [(float(lo), float(hi))]
        except Exception as e:
            st.error(f"No range found: {e}")

    fits = []
    for lo, hi in ranges:
        try:
            a, err, amp = fit_range(f, p, lo, hi)
        except ValueError:
            continue
        fits.append(dict(lo=lo, hi=hi, alpha=a, err=err, amp=amp))
    for i, fit in enumerate(fits):
        fit['name'] = name_range(fit['alpha'], fit['lo'], fit['hi'], i, len(fits), f_corr, ion_f, electron_f,
                                 fits[i - 1]['alpha'] if i else None, psd.sampling_frequency / 2) \
            if mode != "Target Index" else "Fit"

    scales = []
    if mark and plasma:
        scales = [(lbl, plasma[1][name][0]) for name, lbl in _SCALE_MARKS]
    if mark and f_corr and f_corr > f_lo_data:
        scales = [('1/2πτ<sub>c</sub>', f_corr)] + scales
    if mark and plasma and plasma[1]['Alfvén Mach number V/V_A'][0] < 2:
        st.caption(f"V/V_A = {plasma[1]['Alfvén Mach number V/V_A'][0]:.2g}: Taylor's hypothesis is unreliable, so "
                   "the ρ and d markers are rough guides only.")
    elif mark and not plasma:
        st.caption("Plasma scales are not computed yet for this interval.")
        _compute_plasma_button(info, "pp_compute_psd", "Compute Plasma Parameters (downloads ESA moments)")

    probe = _probe_of(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
    title = _interval_title(probe, f"{df.attrs.get('instrument', key)} {_var_label(df, col)}", coord, df.index)
    _show(psd_ranges_plot(f, p, _psd_unit(_unit_of(key, df)), fits, scales=scales, title=title, show_refs=refs),
          "psd", PSD_CONFIG)

    if fits:
        st.dataframe(pd.DataFrame([{'Range': x['name'], 'From [Hz]': f"{x['lo']:.3g}", 'To [Hz]': f"{x['hi']:.3g}",
                                    'Width [decades]': f"{np.log10(x['hi'] / x['lo']):.2f}",
                                    'Spectral index α': f"{x['alpha']:.2f} ± {x['err']:.2f}",
                                    'Typical α': RANGE_TYPICAL.get(x['name'], '')} for x in fits]),
                     hide_index=True, width="stretch")
        if len(fits) > 1:
            breaks = [x['lo'] for x in fits[1:]]
            txt = ", ".join(f"{b:.3g} Hz" for b in breaks)
            if plasma:
                prm = plasma[1]
                refs_f = {'ρ_i': prm['Taylor frequency of ρ_i'][0], 'd_i': prm['Taylor frequency of d_i'][0],
                          'd_e': prm['Taylor frequency of d_e'][0], 'ρ_e': prm['Taylor frequency of ρ_e'][0],
                          'f_ci': prm['Ion gyrofrequency f_ci'][0]}
                txt = "; ".join(f"{b:.3g} Hz ≈ {b / fv:.2g} × f({n_})" for b in breaks
                                for n_, fv in [min(refs_f.items(), key=lambda kv: abs(np.log10(b / kv[1])))])
            st.caption(f"Spectral breaks: {txt}")
        st.caption("Ranges are fitted on the spectrum averaged in 20 log-spaced bins per decade, so every decade "
                   "weighs the same; ± is the standard error of the slope.")
        if mode != "Target Index":
            st.caption(_RANGE_RULES + ("" if ion_f else " Compute the plasma parameters to name the ranges: without "
                                       "the ion and electron scales they are only numbered."))
    n = int(np.isfinite(df[comps[0] if col == "Trace" else col].values).sum())
    n_seg = max(1, int((n - psd.nperseg) / (psd.nperseg / 2)) + 1) if n > psd.nperseg else 1
    st.markdown(f"<div class='psd-details'><b>Spectrum details.</b> {_dataset_line(key, df, info)}"
                f"{f', {coord}' if coord else ''}<br>Welch (1967) method: Hann window, {psd.nperseg:,}-sample "
                f"segments overlapping by half, about {n_seg:,} segments averaged, sampling "
                f"{psd.sampling_frequency:.4g} Hz, resolution Δf = {psd.sampling_frequency / psd.nperseg:.3g} Hz, "
                f"{f_lo_data:.3g} to {f_hi_data:.3g} Hz</div>", unsafe_allow_html=True)
    if df.attrs.get('label') == 'B' and len(comps) == 3:
        _render_anisotropy(df, comps, info, plasma, psd, scales, probe, coord)


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _anisotropy(values: np.ndarray):
    from physics import variance_anisotropy
    return variance_anisotropy(values)


def _render_anisotropy(df, comps, info, plasma, psd, scales, probe, coord):
    import plotly.graph_objects as go
    from physics import angle_deg, field_aligned, log_bin_spectrum
    from plots import lab_style, auto_legend, PSD_CONFIG
    st.markdown("#### Anisotropy")
    values = np.ascontiguousarray(df[comps].to_numpy(dtype=np.float64))
    a = _anisotropy(values)
    theta, note = None, ""
    if plasma and plasma[0].get('v_vec') is not None and np.all(np.isfinite(plasma[0]['v_vec'])):
        b_mean = a['e_par'] if coord == 'GSE' else plasma[0]['b_vec']
        theta = angle_deg(b_mean, plasma[0]['v_vec'])
        if theta >= 60:
            note = ("The flow is close to perpendicular to the field, so the spacecraft samples mostly k⊥: the "
                    "spectral index is that of the perpendicular spectrum, near −5/3 in the inertial range.")
        elif theta <= 30:
            note = ("The flow is close to parallel to the field, so the spacecraft samples mostly k∥, where critical "
                    "balance predicts a steeper spectrum near −2 (Horbury et al. 2008; Podesta 2009).")
        else:
            note = ("At intermediate θ_BV the spacecraft samples a mixture of k⊥ and k∥ (Horbury et al. 2008; "
                    "Chen et al. 2011).")
    rows = [("Variance anisotropy σ²<sub>⊥</sub>/σ²<sub>∥</sub>", f"{a['A']:.3g}"),
            ("Compressibility σ²(|B|)/Σσ²(B<sub>i</sub>)", f"{a['C']:.3g}"),
            ("δB/B₀", f"{a['dB_B0']:.3g}"), ("|⟨B⟩|", f"{a['B0']:.3g} nT"),
            ("θ<sub>BV</sub> (mean field to mean ion flow)", f"{theta:.0f}°" if theta is not None
             else "<span class='word'>needs the plasma parameters</span>")]
    c1, c2 = st.columns([2, 3])
    c1.markdown(_table_html(rows), unsafe_allow_html=True)
    c2.caption("Fluctuations about the interval mean field ⟨B⟩. σ²⊥/σ²∥ is 2 for isotropic fluctuations and ≫ 2 "
               "for transverse, Alfvénic ones. The compressibility is near 0 for incompressible, Alfvénic "
               "fluctuations and rises with compressive content. " + note)
    if not st.toggle("Anisotropy spectrum", key="psd_aniso", help="Power across and along ⟨B⟩ against frequency"):
        return
    e_par, e1, e2 = field_aligned(values)
    t = df.index.values.astype('datetime64[ns]')
    p_par = cached_psd(values @ e_par, t, 0.0)
    p_perp = cached_psd(values @ e1, t, 0.0).power + cached_psd(values @ e2, t, 0.0).power
    f = p_par.frequencies
    ok = (f > 0) & (p_par.power > 0) & (p_perp > 0)
    lf, lpar = log_bin_spectrum(f[ok], p_par.power[ok])
    _, lperp = log_bin_spectrum(f[ok], p_perp[ok])
    fb = 10 ** lf
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fb, y=10 ** (lperp - lpar), mode='lines', name="P<sub>⊥</sub>/P<sub>∥</sub>",
                             line=dict(color='black', width=2)))
    fig.add_trace(go.Scatter(x=fb, y=10 ** lpar / (10 ** lpar + 10 ** lperp), mode='lines',
                             name="P<sub>∥</sub>/(P<sub>∥</sub> + P<sub>⊥</sub>)", line=dict(color='#d62728', width=1.6)))
    fig.add_hline(y=2, line=dict(color='#888', dash='dash', width=1))
    for lbl, fv in scales:
        if fb[0] <= fv <= fb[-1]:
            fig.add_vline(x=fv, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(fv), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=420, xtitle="Frequency [Hz]", ytitle="Ratio", logx=True, logy=True,
              title=_interval_title(probe, "Anisotropy of B", coord, df.index))
    fig.update_yaxes(dtick=None)
    _show(auto_legend(fig, width=900), "anisotropy", PSD_CONFIG)
    st.caption("P⊥/P∥ above 2: transverse fluctuations dominate at that frequency. One global mean field is used, "
               "so low frequencies mix in the rotation of the field itself.")


# ============================================================================
# Wavelet spectrogram
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _wavelet(values: np.ndarray, dt: float, f_lo: float, f_hi: float, n_freq: int):
    from physics import morlet_cwt_power, cone_of_influence
    freqs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_freq)
    return freqs, morlet_cwt_power(values, dt, freqs), cone_of_influence(len(values), dt)


def render_wavelet_analysis(datasets: dict, info: dict, subsample_pts: int):
    import warnings
    import pandas as pd
    from plots import wavelet_figure, COMPONENT_COLORS
    st.markdown("### Wavelet Spectrogram")
    lines = {k: v for k, v in _lines(datasets).items() if k != 'Position'}
    if not lines:
        st.info("Wavelet spectrograms need a time series (B, E, V).")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    c1, c2, c3 = st.columns([2, 2, 1])
    key = c1.selectbox("Dataset", keys, key="wav_dataset") if len(keys) > 1 else keys[0]
    df = lines[key]
    comps = _components(df)
    opts = (["Trace"] if len(comps) >= 2 else []) + list(df.columns)
    if st.session_state.get("wav_col") not in opts:
        st.session_state["wav_col"] = opts[0]
    col = c2.selectbox("Variable", opts, key="wav_col",
                       format_func=lambda v: "Trace (sum of components)" if v == "Trace" else _col_name(v))
    n_freq = c3.number_input("Frequencies", 30, 160, 80, 10, key="wav_nf")
    cols = comps if col == "Trace" else [col]
    _, grid, dt0 = _on_grid(df, cols)
    t_ns = df.index.values.astype('datetime64[ns]').astype('int64')
    factor = int(np.ceil(len(grid) / (1 << 16)))
    if factor > 1:
        n_keep = len(grid) // factor * factor
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            values = np.nanmean(grid[:n_keep].reshape(-1, factor, len(cols)), axis=1)
    else:
        values = grid
    times = pd.to_datetime(t_ns[0] + (np.arange(len(values)) * factor + (factor - 1) / 2) * dt0 * 1e9)
    dt = dt0 * factor
    duration = len(values) * dt
    f_nyq = 0.5 / dt
    o1, o2, o3, o4 = st.columns(4)
    f_lo = o1.number_input("Lowest frequency [Hz]", value=float(f"{max(2 / duration, 4 / duration):.3g}"),
                           min_value=float(f"{1 / duration:.3g}"), format="%.4g", key=f"wav_flo_{key}")
    f_hi = o2.number_input("Highest frequency [Hz]", value=float(f"{f_nyq * 0.8:.3g}"), max_value=float(f_nyq),
                           format="%.4g", key=f"wav_fhi_{key}")
    normalize = o3.checkbox("Relative to mean", key="wav_norm",
                            help="Divide each frequency by its time average, so short wave bursts stand out")
    mark = o4.checkbox("Mark f_ci, f_LH, f_ce", value=True, key="wav_mark")
    if f_hi <= f_lo:
        st.error("The highest frequency must be above the lowest")
        return
    try:
        with st.spinner("Computing the wavelet transform"):
            freqs, power, coi = _wavelet(np.ascontiguousarray(values, dtype=np.float64), float(dt), float(f_lo),
                                         float(f_hi), int(n_freq))
    except Exception as e:
        st.error(f"Wavelet transform failed: {e}")
        return
    gap = ~np.all(np.isfinite(values), axis=1)
    if gap.any():
        power = power.copy()
        power[:, gap] = np.nan
    hlines = []
    plasma = _plasma_params(info)
    if mark and plasma:
        prm = plasma[1]
        hlines = [('f<sub>ci</sub>', prm['Ion gyrofrequency f_ci'][0]),
                  ('f<sub>LH</sub>', prm['Lower hybrid frequency f_LH'][0]),
                  ('f<sub>ce</sub>/2', prm['Electron gyrofrequency f_ce'][0] / 2),
                  ('f<sub>ce</sub>', prm['Electron gyrofrequency f_ce'][0])]
    elif mark:
        st.caption("Frequencies f_ci, f_LH and f_ce need the plasma parameters of this interval.")
        _compute_plasma_button(info, "pp_compute_wav")
    plot_df = _subsampled(key, df, min(subsample_pts, 20_000))
    series_cols = [c for c in df.columns if c in cols or str(c).lower() in _MAGNITUDES]
    series = [(f"|{df.attrs.get('label', '')}|" if str(c).lower() in _MAGNITUDES else str(c), plot_df[c],
               '#000000' if str(c).lower() in _MAGNITUDES else COMPONENT_COLORS[i % 3])
              for i, c in enumerate(series_cols)]
    probe = _probe_of(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
    fig = wavelet_figure(times, freqs, power, coi, series=series,
                         series_label=f"{df.attrs.get('label', key)} {coord}".strip(), unit=df.attrs.get('unit', ''),
                         psd_units=_psd_unit(_unit_of(key, df)), hlines=hlines, normalize=normalize,
                         title=_interval_title(probe, f"{df.attrs.get('instrument', key)} {_var_label(df, col)}",
                                               coord, df.index))
    _show(fig, "wavelet")
    st.caption(f"Morlet wavelet (ω₀ = 6, Torrence and Compo 1998), {len(freqs)} log-spaced frequencies. Power is "
               "scaled to a one-sided PSD (2Δt|W|²), comparable with the Welch spectrum. Pale area: cone of "
               "influence; data gaps are left blank. "
               + (f"Data averaged in blocks of {factor} samples to {1 / dt:.4g} samples/s before the transform. "
                  if factor > 1 else "") + _dataset_line(key, df, info))


# ============================================================================
# PDF and moments
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _ext_stats(values: np.ndarray, dt: float):
    from physics import extended_statistics
    return extended_statistics(values, dt)


def _turbulence_intensity(df, col, s: dict) -> list:
    """Ti = 100 σ/|⟨x⟩| (Fuchs et al. 2022) for the variable, and for the vector when there is one."""
    mean, std = s['mean'], s['std']
    rows = [(f"Turbulence intensity Ti of {_col_name(col)}",
             f"{100 * std / abs(mean):.3g} %" if mean and abs(mean) > 0.2 * std else "undefined: mean close to zero")]
    comps = _components(df)
    if df.attrs.get('kind') == 'vector' and len(comps) >= 3:
        v = df[comps[:3]].to_numpy(dtype=np.float64)
        v = v[np.all(np.isfinite(v), axis=1)]
        if len(v) > 3:
            b0 = float(np.linalg.norm(v.mean(axis=0)))
            db = float(np.sqrt(np.sum(v.var(axis=0, ddof=1))))
            rows.append((f"Ti of the vector {comps[0][:-1] or 'X'} (all components)",
                         f"{100 * db / b0:.3g} %" if b0 > 0.2 * db else "undefined: mean field close to zero"))
    return rows


def _stats_html(s: dict, unit: str, extra=None) -> str:
    u = f" {unit}" if unit else ""
    g = lambda v: f"{v:.4g}"
    groups = [("Location", [("Mean", g(s['mean']) + u), ("Median", g(s['median']) + u)]),
              ("Spread", [("Standard deviation σ", g(s['std']) + u), ("RMS", g(s['rms']) + u),
                          ("Interquartile range", g(s['iqr']) + u), ("Robust σ (1.4826 MAD)", g(s['mad']) + u)])]
    if extra:
        groups.append(("Turbulence intensity", extra))
    groups += [
        ("Shape", [("Skewness", f"{s['skewness']:.3f} ± {s['skew_err']:.2f}"),
                   ("Flatness (kurtosis)", f"{s['flatness']:.3f} ± {s['flat_err']:.2f}"),
                   ("Excess kurtosis", f"{s['flatness'] - 3:.3f}")]),
        ("Range", [("Minimum", g(s['min']) + u), ("1st / 99th percentile", f"{g(s['p1'])} / {g(s['p99'])}"),
                   ("5th / 95th percentile", f"{g(s['p5'])} / {g(s['p95'])}"), ("Maximum", g(s['max']) + u)]),
        ("Sampling", [("Samples", f"{s['n']:,}"), ("Missing (NaN)", f"{s['n_nan']:,}"),
                      ("Correlation time τ_c", f"{s['tau_c']:.3g} s" if np.isfinite(s['tau_c']) else "longer than the interval"),
                      ("Independent samples T/τ_c", f"{s['n_eff']:.0f}" if np.isfinite(s['n_eff']) else "< 1"),
                      ("Standard error of the mean", g(s['sem']) + u if np.isfinite(s['sem']) else "n/a")]),
    ]
    body = "".join(f"<tr class='grp'><td colspan='2'>{title}</td></tr>"
                   + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows) for title, rows in groups)
    return f"<table class='lab-stats'>{body}</table>"


def render_pdf_analysis(datasets: dict, info: dict, subsample_pts: int):
    import plotly.graph_objects as go
    from physics import compute_pdf_robust, kde_binned
    from plots import lab_style, auto_legend
    st.markdown("### PDF and Moments")
    lines = _lines(datasets) or _valid(datasets)
    keys = list(lines)
    c1, c2, c3 = st.columns([2, 1, 1])
    key = c1.selectbox("Dataset", keys, key="pdf_dataset") if len(keys) > 1 else keys[0]
    df = lines[key]
    if st.session_state.get("pdf_col") not in list(df.columns):
        st.session_state["pdf_col"] = df.columns[0]
    col = c2.selectbox("Variable", list(df.columns), key="pdf_col", format_func=_col_name)
    quantity = c3.selectbox("Quantity", ["Values", "Increments"], key="pdf_quantity",
                            help="Increments δx(τ) = x(t + τ) − x(t); their PDFs grow heavy tails at small τ in "
                                 "intermittent turbulence.")
    dt = _cadence(df)
    unit = _unit_of(key, df)
    if quantity == "Increments":
        raw = _on_grid(df, [col])[1][:, 0]
        lag = st.slider("Lag τ (samples)", 1, max(2, min(len(raw) // 10, 5000)), 1, key="pdf_lag")
        st.caption(f"τ = {lag * dt:.4g} s")
        x = raw[lag:] - raw[:-lag]
        name = f"δ{_col_name(col)}(τ)"
    else:
        x = df[col].to_numpy(dtype=np.float64)
        name = _col_name(col)
    finite = x[np.isfinite(x)]
    if len(finite) < 10:
        st.error("Too few valid samples")
        return
    left, right = st.columns([2, 1])
    with left:
        with st.container(border=True):
            r1, r2, r3, r4 = st.columns([1.4, 1, 1, 1])
            plot_type = r1.radio("Plot", ["Histogram", "Kernel Density", "Both"], key="pdf_type")
            bins = r2.slider("Bins", 20, 300, 80, key="pdf_bins")
            logy = r3.checkbox("Log Y", value=True, key="pdf_logy")
            standard = r3.checkbox("Standardize", key="pdf_std", help="Plot (x − mean)/σ, so shapes can be compared")
            gauss = r4.checkbox("Gaussian", value=True, key="pdf_gauss", help="Gaussian with the same mean and σ")
            kernel, bw = 'gaussian', 1.0
            if plot_type != "Histogram":
                kernel = r4.selectbox("Kernel", ['gaussian', 'epanechnikov', 'tophat', 'linear', 'cosine',
                                                 'exponential'], key="pdf_kernel", format_func=str.capitalize)
                bw = r2.select_slider("Bandwidth ×", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], value=1.0, key="pdf_bw",
                                      help="Multiplies Silverman's rule-of-thumb bandwidth")
        mu, sd = float(np.mean(finite)), float(np.std(finite))
        xs = (finite - mu) / sd if standard and sd > 0 else finite
        fig = go.Figure()
        if plot_type in ("Histogram", "Both"):
            h = compute_pdf_robust(xs, bins)
            fig.add_trace(go.Bar(x=h.bin_centers, y=np.where(h.density > 0, h.density, np.nan), name='Histogram',
                                 marker_color='#1f77b4', opacity=0.55 if plot_type == "Both" else 0.85,
                                 width=(h.bin_centers[1] - h.bin_centers[0]) if len(h.bin_centers) > 1 else None))
        if plot_type != "Histogram":
            gx, gy, hw = kde_binned(xs, kernel, bw)
            fig.add_trace(go.Scatter(x=gx, y=np.where(gy > 0, gy, np.nan), mode='lines',
                                     name=f"Kernel density ({kernel}, h = {hw:.3g})", line=dict(color='#d62728', width=2.2)))
        if gauss:
            m0, s0 = (0.0, 1.0) if standard else (mu, sd)
            gx = np.linspace(xs.min(), xs.max(), 400)
            fig.add_trace(go.Scatter(x=gx, y=np.exp(-0.5 * ((gx - m0) / s0) ** 2) / (s0 * np.sqrt(2 * np.pi)),
                                     mode='lines', name='Gaussian', line=dict(color='black', width=1.5, dash='dash')))
        lab_style(fig, height=520, xtitle=f"({name} − mean) / σ" if standard else name + (f" [{unit}]" if unit else ""),
                  ytitle="Probability density", logy=logy)
        if logy:
            h_floor = 1.0 / (len(xs) * (np.ptp(xs) / bins or 1.0))
            top = max(np.nanmax(np.asarray(t.y, dtype=float)) for t in fig.data if t.y is not None)
            fig.update_yaxes(dtick=None, range=[np.log10(h_floor / 2), np.log10(top * 2)])
        fig.update_layout(bargap=0, hovermode='x unified')
        _show(auto_legend(fig, width=760), "pdf")
    with right:
        with st.container(border=True):
            st.markdown("##### Statistical summary")
            try:
                s = _ext_stats(np.ascontiguousarray(x), dt)
                extra = _turbulence_intensity(df, col, s) if quantity == "Values" else None
                st.markdown(_stats_html(s, unit, extra), unsafe_allow_html=True)
                st.caption("Gaussian: skewness 0, flatness 3. Uncertainties of skewness and flatness are √(6/N) and "
                           "√(24/N) with N = T/τ_c, the number of independent samples. τ_c is where the "
                           "autocorrelation falls to 1/e."
                           + (" Turbulence intensity Ti = 100 σ/|⟨x⟩| (Fuchs et al. 2022, Phys. Fluids 34, 101801)."
                              if extra else ""))
            except Exception as e:
                st.error(f"Statistics: {e}")


# ============================================================================
# Structure functions and scale-dependent kurtosis
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _sf(values: np.ndarray, max_lag: int, n_lags: int):
    from physics import structure_functions, log_lags
    lags = log_lags(len(values), max_lag, n_lags)
    return lags, structure_functions(values, lags)


def render_sf_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import scaling_exponents
    from plots import lab_style, auto_legend, RANGE_COLORS
    st.markdown("### Structure Functions and Scale-Dependent Kurtosis")
    lines = {k: v for k, v in _lines(datasets).items() if k != 'Position'}
    if not lines:
        st.info("Needs a time series dataset")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    c1, c2, c3 = st.columns([2, 1, 1])
    key = c1.selectbox("Dataset", keys, key="sf_dataset") if len(keys) > 1 else keys[0]
    df = lines[key]
    comps = _components(df)
    opts = (["Vector"] if len(comps) >= 2 else []) + list(df.columns)
    if st.session_state.get("sf_col") not in opts:
        st.session_state["sf_col"] = opts[0]
    col = c2.selectbox("Variable", opts, key="sf_col",
                       format_func=lambda v: "Vector (all components)" if v == "Vector" else _col_name(v))
    dt = _cadence(df)
    n = len(df)
    max_s = c3.number_input("Largest lag [s]", min_value=float(f"{10 * dt:.3g}"), max_value=float(f"{n * dt / 2:.4g}"),
                            value=float(f"{n * dt / 5:.3g}"), format="%.4g", key=f"sf_max_{key}")
    cols = comps if col == "Vector" else [col]
    values = np.ascontiguousarray(_on_grid(df, cols)[1])
    with st.spinner("Computing increments at every lag"):
        lags, sf = _sf(values, max(2, int(max_s / dt)), 40)
    tau = lags * dt
    unit = _unit_of(key, df)
    orders = [1, 2, 3, 4, 5, 6]
    p_max = max(1, int(np.floor(np.log10(n))) - 1)
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for i, p in enumerate(orders):
            fig.add_trace(go.Scatter(x=tau, y=sf[f'S{p}'], mode='lines+markers', name=f"S<sub>{p}</sub>",
                                     line=dict(color=RANGE_COLORS[i % 5] if p != 6 else '#000', width=1.6),
                                     marker=dict(size=4), opacity=1 if p <= p_max else 0.45))
        unit_p = (unit if unit.isalpha() else f"({unit})") + "<sup>p</sup>"
        lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle=f"S<sub>p</sub>(τ) [{unit_p}]" if unit else "S<sub>p</sub>(τ)",
                  logx=True, logy=True, title="Structure functions")
        _show(auto_legend(fig, width=600), "sf")
    with right:
        fig = go.Figure()
        if col == "Vector" and sf['K_comp'].shape[1] > 1:
            for j, c in enumerate(cols):
                fig.add_trace(go.Scatter(x=tau, y=sf['K_comp'][:, j], mode='lines', name=str(c),
                                         line=dict(color=RANGE_COLORS[[3, 1, 2][j % 3]], width=1), opacity=0.6))
        fig.add_trace(go.Scatter(x=tau, y=sf['K'], mode='lines+markers', name='K (mean)' if col == "Vector" else 'K',
                                 line=dict(color='black', width=2.2), marker=dict(size=5)))
        fig.add_hline(y=3, line=dict(color='#888', dash='dash'), annotation_text="Gaussian",
                      annotation_position="bottom right")
        lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Kurtosis K(τ)", logx=True, logy=True,
                  title="Scale-dependent kurtosis")
        fig.update_yaxes(dtick=None)
        _show(auto_legend(fig, width=600), "kurtosis")

    st.markdown("#### Scaling exponents ζ<sub>p</sub>", unsafe_allow_html=True)
    lo_d, hi_d = float(np.log10(tau[0])), float(np.log10(tau[-1]))
    f1, f2 = st.columns([3, 1])
    rng = f1.slider("Fit range log₁₀ τ [s]", lo_d, hi_d, (lo_d + 0.2 * (hi_d - lo_d), lo_d + 0.7 * (hi_d - lo_d)),
                    step=0.05, key=f"sf_rng_{key}_{col}")
    ess = f2.checkbox("Extended self-similarity", key="sf_ess",
                      help="Fit S_p against S_3 instead of τ (Benzi et al. 1993); widens the usable range")
    zeta = scaling_exponents(tau, sf, orders, (10 ** rng[0], 10 ** rng[1]), ess=ess)
    pz = np.array(orders, dtype=float)
    zs = np.array([zeta[p][0] for p in orders])
    es = np.array([zeta[p][1] for p in orders])
    if not ess and np.isfinite(zeta[3][0]) and zeta[3][0] != 0:
        zs_n, es_n = zs / zeta[3][0], es / abs(zeta[3][0])
    else:
        zs_n, es_n = zs, es
    g1, g2 = st.columns([3, 2])
    with g1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pz, y=zs_n, mode='markers+lines', name='Measured',
                                 error_y=dict(type='data', array=es_n, visible=True),
                                 line=dict(color='#d62728', width=2), marker=dict(size=8)))
        pp = np.linspace(0, 6.5, 50)
        fig.add_trace(go.Scatter(x=pp, y=pp / 3, mode='lines', name='K41: p/3', line=dict(color='#888', dash='dash')))
        fig.add_trace(go.Scatter(x=pp, y=pp / 9 + 2 * (1 - (2 / 3) ** (pp / 3)), mode='lines', name='She–Lévêque',
                                 line=dict(color='#1f77b4', dash='dot')))
        lab_style(fig, height=380, xtitle="Order p", ytitle="ζ<sub>p</sub> / ζ<sub>3</sub>")
        fig.update_xaxes(range=[0, 6.5])
        _show(auto_legend(fig, width=700), "zeta")
    with g2:
        st.dataframe(pd.DataFrame({'p': orders, 'ζ_p (fit)': [f"{z:.3f} ± {e:.3f}" for z, e in zip(zs, es)],
                                   'ζ_p / ζ_3': [f"{z:.3f}" for z in zs_n], 'K41 p/3': [f"{p / 3:.3f}" for p in orders]}),
                     hide_index=True, width="stretch", height=35 * 7 + 3)
    st.caption(f"S_p(τ) = ⟨|δx(τ)|^p⟩ with δx the {'vector increment magnitude' if col == 'Vector' else 'increment'}, "
               f"on a uniform {dt:.3g} s grid that skips data gaps. K(τ) = ⟨δx_i⁴⟩/⟨δx_i²⟩², per component"
               f"{' and averaged' if col == 'Vector' else ''}; Gaussian 3, growth towards small τ is the signature "
               "of intermittency. ζ_p are normalised by ζ_3 to compare with K41 (p/3) and She and Lévêque (1994). "
               f"With {n:,} samples, orders above about p = {p_max} are not converged (Dudok de Wit 2004) and "
               "drawn faded.")


# ============================================================================
# Energy cascade rate (Politano–Pouquet third-order law)
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600)
def _cascade_inputs(probe: str, trange: tuple):
    """ESA ion moments with the FGM field averaged over each ESA sample (all GSE)."""
    errors = []
    for rate in ('r', 'f'):
        try:
            m = load_product('esa', rate, probe, trange, 'gse', 'i')
            v, n, t = m['Ion velocity'], m['Ion density'], m['Ion temperature']
        except Exception as e:
            errors.append(f"ESA {rate}: {e}")
            continue
        v = v[np.all(np.isfinite(v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float)), axis=1)]
        if len(v) < 50:
            errors.append(f"ESA {rate}: only {len(v)} valid velocity samples")
            continue
        tf = v.index.values.astype('datetime64[ns]').astype('int64')
        edges = np.concatenate([[tf[0] - (tf[1] - tf[0]) / 2], (tf[1:] + tf[:-1]) / 2, [tf[-1] + (tf[-1] - tf[-2]) / 2]])
        best = None
        for fg_rate in ('fgl', 'fgs'):
            try:
                fgm = load_product('fgm', fg_rate, probe, trange, 'gse')['FGM']
            except Exception:
                continue
            tb = fgm.index.values.astype('datetime64[ns]').astype('int64')
            slot = np.searchsorted(edges, tb) - 1
            bvals = fgm[['Bx', 'By', 'Bz']].to_numpy(dtype=float)
            ok = (slot >= 0) & (slot < len(tf)) & np.all(np.isfinite(bvals), axis=1)
            cnt = np.bincount(slot[ok], minlength=len(tf)).astype(float)
            b = np.column_stack([np.bincount(slot[ok], weights=bvals[ok, j], minlength=len(tf)) for j in range(3)])
            with np.errstate(invalid='ignore', divide='ignore'):
                b /= cnt[:, None]
            cover = float(np.mean(cnt > 0))
            if best is None or cover > best[1] + 0.05:
                best = (b, cover, fg_rate)
            if cover > 0.9:
                break
        if best is None or best[1] < 0.5:
            errors.append("no FGM data for most ESA samples")
            continue
        dens = n['N'].reindex(v.index, method='nearest').to_numpy(dtype=float)
        return dict(t=tf, v=v[['Vx', 'Vy', 'Vz']].to_numpy(dtype=float), b=best[0], n=dens,
                    t_i=float(np.nanmedian(t['T'])),
                    source=f"ESA {rate_label('esa', rate).split(',')[0].lower()} ion moments and FGM "
                           f"{rate_label('fgm', best[2]).split(',')[0].lower()}, field averaged over each ESA sample")
    raise ValueError("no ESA ion moments for this interval (" + "; ".join(errors) + ")")


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _cascade(v: np.ndarray, b_a: np.ndarray, dt: float, max_lag: int):
    from physics import cascade_rate, log_lags
    lags = log_lags(len(v), max_lag, 30)
    return lags, cascade_rate(v, b_a, lags, dt)


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _sci(x: float, digits: int = 3) -> str:
    if not np.isfinite(x):
        return "–"
    if x == 0 or 1e-2 <= abs(x) < 1e4:
        return f"{x:.{digits}g}"
    m, e = f"{x:.{digits - 1}e}".split('e')
    return f"{m} × 10{str(int(e)).translate(_SUP)}"


def render_cascade_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import alfven_units, correlation_time, angle_deg, _E, _MP
    from plots import lab_style, auto_legend
    st.markdown("### Energy Cascade Rate")
    probe, trange = info.get('probe', ''), info.get('trange')
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('cascade_inputs', {})
    if key not in store:
        st.markdown(f"<p class='lede'>The third-order law of Politano and Pouquet (1998) gives the rate at which energy "
                    f"flows through the inertial range. It needs the ion velocity and density with the magnetic field, "
                    f"so this loads the ESA ion moments and FGM data of TH{probe.upper()} for the loaded interval. "
                    f"ESA moments come every spin (3 s), so the rate reaches down to lags of a few spins.</p>",
                    unsafe_allow_html=True)
        if st.button("Compute Cascade Rate", type="primary", key="cascade_go"):
            try:
                with st.spinner("Loading ESA ion moments and FGM"):
                    store[key] = _cascade_inputs(probe, tuple(trange))
                st.rerun()
            except Exception as e:
                st.error(str(e))
        return
    inp = store[key]
    df = pd.DataFrame(np.column_stack([inp['v'], inp['b'], inp['n']]), index=pd.to_datetime(inp['t']),
                      columns=['vx', 'vy', 'vz', 'bx', 'by', 'bz', 'n'])
    _, grid, dt = _on_grid(df, list(df.columns))
    v, bnt, dens = grid[:, :3], grid[:, 3:6], grid[:, 6]
    n0 = float(np.nanmean(dens))
    b_a = alfven_units(bnt, n0)
    nsamp = int(np.isfinite(v[:, 0]).sum())
    dur = nsamp * dt
    c1, c2 = st.columns([1, 2])
    max_s = c1.number_input("Largest lag [s]", min_value=float(f"{10 * dt:.3g}"), max_value=float(f"{len(v) * dt / 2:.4g}"),
                            value=float(f"{len(v) * dt / 4:.3g}"), format="%.4g", key=f"cas_max_{key}")
    lags, res = _cascade(np.ascontiguousarray(v), np.ascontiguousarray(b_a), dt, max(2, int(max_s / dt)))
    tau = lags * dt
    speed = res['speed']
    b0 = float(np.linalg.norm(np.nanmean(bnt, axis=0)))
    d_i = 227.7 / np.sqrt(n0)
    rho_i = np.sqrt(2 * inp['t_i'] * _E / _MP) / (_E * b0 * 1e-9 / _MP) / 1e3
    tau_i = max(d_i, rho_i) / speed
    tau_c = correlation_time(bnt, dt)
    ok_rng = np.isfinite(tau_c) and tau_c > tau_i
    lo_d, hi_d = float(np.log10(tau[0])), float(np.log10(tau[-1]))
    dflt = (float(np.clip(np.log10(tau_i), lo_d, hi_d)), float(np.clip(np.log10(tau_c), lo_d, hi_d))) if ok_rng \
        else (lo_d + 0.3 * (hi_d - lo_d), lo_d + 0.7 * (hi_d - lo_d))
    if dflt[1] - dflt[0] < 0.1:
        dflt = (lo_d + 0.3 * (hi_d - lo_d), lo_d + 0.7 * (hi_d - lo_d))
    rng = c2.slider("Average over log₁₀ τ [s]", lo_d, hi_d, dflt, step=0.05, key=f"cas_rng_{key}",
                    help="Defaults to the inertial range, from the ion scale to the correlation time")
    sel = (tau >= 10 ** rng[0]) & (tau <= 10 ** rng[1]) & np.isfinite(res['eps'])

    fig = go.Figure()
    if ok_rng:
        fig.add_vrect(x0=tau_i, x1=tau_c, fillcolor="rgba(53,102,214,0.07)", line_width=0, layer='below')
    for name, k, color, width in (("ε<sup>+</sup>", 'eps_p', '#d62728', 1.2), ("ε<sup>−</sup>", 'eps_m', '#1f77b4', 1.2),
                                  ("ε", 'eps', 'black', 2.0)):
        y = res[k]
        fig.add_trace(go.Scatter(x=tau, y=np.abs(y), mode='lines', name=name, line=dict(color=color, width=width),
                                 opacity=1 if k == 'eps' else 0.7))
        pos = y > 0
        fig.add_trace(go.Scatter(x=tau[pos], y=y[pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5),
                                 error_y=dict(type='data', array=res['err'][pos], visible=True, thickness=1, color='#999')
                                 if k == 'eps' else None))
        fig.add_trace(go.Scatter(x=tau[~pos], y=-y[~pos], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=color, size=7 if k == 'eps' else 5, symbol='circle-open',
                                             line=dict(width=1.2))))
    for t_, lbl in ((tau_i, "ion scale"), (tau_c, "τ<sub>c</sub>")):
        if np.isfinite(t_) and tau[0] <= t_ <= tau[-1]:
            fig.add_vline(x=t_, line=dict(color='#888', dash='dot', width=1))
            fig.add_annotation(x=np.log10(t_), y=1, xref='x', yref='paper', text=lbl, showarrow=False,
                               yanchor='bottom', font=dict(size=12, color='#555'))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="|ε| [J kg<sup>−1</sup> s<sup>−1</sup>]", logx=True,
              logy=True, title=f"TH{probe.upper()} energy cascade rate")
    _show(auto_legend(fig, width=900), "cascade")
    eps_sel = res['eps'][sel]
    rho = n0 * 1e6 * _MP
    left, right = st.columns(2, gap="large")
    with left:
        if len(eps_sel):
            m, sd = float(np.mean(eps_sel)), float(np.std(eps_sel))
            rows = [("ε, mean over the range", f"({_sci(m)}) ± {_sci(sd, 2)} J kg⁻¹ s⁻¹"),
                    ("ε⁺, ε⁻", f"{_sci(float(np.mean(res['eps_p'][sel])))}, {_sci(float(np.mean(res['eps_m'][sel])))} J kg⁻¹ s⁻¹"),
                    ("ρε", f"{_sci(m * rho)} W m⁻³"),
                    ("Lags with ε > 0", f"{float(np.mean(eps_sel > 0)) * 100:.0f} % of {int(sel.sum())}")]
        else:
            rows = [("ε", "no lags in the chosen range")]
        n_corr = dur / tau_c if np.isfinite(tau_c) else float('nan')
        rows += [("Mean flow U", f"{speed:.0f} km/s"),
                 ("θ<sub>BV</sub>", f"{angle_deg(np.nanmean(bnt, axis=0), np.nanmean(v, axis=0)):.0f}°"),
                 ("n, |B₀|", f"{n0:.3g} cm⁻³, {b0:.3g} nT"),
                 ("Ion scale, τ<sub>c</sub>", f"{tau_i:.3g} s, {tau_c:.3g} s" if np.isfinite(tau_c) else f"{tau_i:.3g} s, –"),
                 ("Correlation times in the interval", f"{n_corr:.0f}" if np.isfinite(n_corr) else "–"),
                 ("Samples", f"{nsamp:,} at {dt:.3g} s")]
        st.markdown(_table_html(rows), unsafe_allow_html=True)
    right.caption(
        f"{inp['source']}, {_period(df)}. Elsasser fields z± = v ± b with b = B/√(μ₀ρ) at the mean density, Taylor's "
        "hypothesis along the mean flow U: ε± = 3⟨(δz∓·Û)|δz±|²⟩/(4Uτ), ε = (ε⁺ + ε⁻)/2 (Politano and Pouquet "
        "1998; Sorriso-Valvo et al. 2007). Filled markers: ε > 0, a direct cascade; open markers: ε < 0. The shaded "
        "band runs from the Taylor-shifted ion scale (larger of ρ_i and d_i) to the correlation time of B. The law "
        "assumes homogeneous, isotropic, incompressible turbulence; typical values are 10²–10⁴ J kg⁻¹ s⁻¹ in the "
        "solar wind at 1 au and 10⁵–10⁸ in the magnetosheath.")
    if np.isfinite(n_corr) and n_corr < 10:
        st.warning(f"The interval spans only about {n_corr:.0f} correlation times. Third-order moments converge slowly: "
                   "treat ε as an order of magnitude.")
    if speed < 100:
        st.warning(f"The mean flow is slow ({speed:.0f} km/s), so Taylor's hypothesis is doubtful here.")


# ============================================================================
# Partial variance of increments
# ============================================================================

def render_pvi_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import pvi_series, pvi_events, structure_functions
    from plots import lab_style
    st.markdown("### Partial Variance of Increments (PVI)")
    st.markdown(r"""
For a vector field $\mathbf{B}$ sampled at times $t$, with lag $\tau$ (Greco et al. 2008, 2018):

$$\mathrm{PVI}(t,\tau) = \frac{|\Delta\mathbf{B}(t,\tau)|}{\sqrt{\langle|\Delta\mathbf{B}(t,\tau)|^2\rangle}}, \qquad \Delta\mathbf{B}(t,\tau) = \mathbf{B}(t+\tau) - \mathbf{B}(t)$$

The angle brackets average over the whole interval or over a moving window. PVI > 3 marks non-Gaussian structures, PVI > 6 is typical of current sheets and reconnection sites
(Servidio et al. 2011). Each value is placed at the centre of its increment.
""")
    vec = {k: v for k, v in _lines(datasets).items() if len(_components(v)) == 3 and k != 'Position'}
    if not vec:
        st.info("PVI needs a vector dataset (three components)")
        return
    keys = sorted(vec, key=lambda k: (vec[k].attrs.get('label') != 'B', k))
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    key = c1.selectbox("Dataset", keys, key="pvi_dataset") if len(keys) > 1 else keys[0]
    df = vec[key]
    dt = _cadence(df)
    comps = _components(df)
    max_lag = max(2, min(len(df) // 10, int(round(10.0 / dt)) if dt > 0 else 100))
    lag = c2.number_input("Lag τ (samples)", 1, max_lag, 1, key="pvi_lag")
    threshold = c3.number_input("Threshold θ", 0.5, 20.0, 3.0, 0.5, key="pvi_theta")
    avg = c4.selectbox("Average over", ["Whole Interval", "Moving Window"], key="pvi_avg")
    window = None
    if avg == "Moving Window":
        win_s = st.number_input("Window [s]", min_value=float(f"{50 * dt:.3g}"),
                                value=float(f"{max(50 * dt, len(df) * dt / 10):.3g}"), format="%.4g", key="pvi_win",
                                help="Should span many correlation times (Greco et al. 2018)")
        window = int(win_s / dt)
    grid_t, vals, dt = _on_grid(df, comps)
    pvi, rms = pvi_series(vals, int(lag), window)
    if not len(pvi):
        st.error("Not enough data for this lag")
        return
    t_mid = grid_t[:-lag] + pd.Timedelta(seconds=lag * dt / 2)
    events, n_events = pvi_events(pvi, t_mid.values, threshold, dt)
    unit = _unit_of(key, df)
    label = df.attrs.get('label', 'B')
    plot = _subsample_df(pd.DataFrame({'pvi': pvi}, index=t_mid), subsample_pts)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=plot.index, y=plot['pvi'].to_numpy(), mode='lines', name='PVI',
                               line=dict(color='black', width=1.1), hovertemplate='PVI %{y:.2f}<extra></extra>'))
    for th, c in ((threshold, '#d62728'),) + (((6.0, '#ff7f0e'),) if threshold < 6 else ()):
        fig.add_hline(y=th, line=dict(color=c, dash='dash', width=1.2), annotation_text=f"{th:g}",
                      annotation_position="top left", annotation_font=dict(color=c))
    lab_style(fig, height=430, xtitle="Epoch [UTC]", ytitle=f"PVI ({label}, τ = {lag * dt:.3g} s)",
              title=_interval_title(_probe_of(df, info), f"PVI of {key}", df.attrs.get('coord', ''), df.index))
    fig.update_layout(showlegend=False, hovermode='x')
    _show(fig, "pvi")
    flat = structure_functions(vals, np.array([int(lag)]), orders=(2,))['K'][0]
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(_table_html([
        ("Maximum PVI", f"{np.nanmax(pvi):.2f}"), (f"Events above θ = {threshold:g}", f"{n_events:,}"),
        (f"Time above θ = {threshold:g}", f"{100 * np.mean(pvi > threshold):.2f} %"),
        ("Increment flatness K(τ)", f"{flat:.2f}"), ("RMS increment", f"{rms:.3g} {unit}"),
        ("Lag τ", f"{lag} sample{'s' if lag != 1 else ''}, {lag * dt:.4g} s")]), unsafe_allow_html=True)
    c2.caption("An event is a run of consecutive samples above the threshold. For Gaussian vector increments PVI² "
               "follows χ²₃/3, so PVI > 3 would occur in only about 0.0006 % of samples. K(τ) = ⟨ΔB_i⁴⟩/⟨ΔB_i²⟩², "
               f"averaged over the components, is 3 for Gaussian increments. {_dataset_line(key, df, info)}")
    if events:
        st.markdown("#### Strongest events")
        st.dataframe(pd.DataFrame({
            'Peak time (UTC)': pd.to_datetime([e['time'] for e in events]).strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3],
            'Peak PVI': [f"{e['peak']:.2f}" for e in events],
            'Duration above θ [s]': [f"{e['duration']:.3g}" for e in events]}),
            hide_index=True, width="stretch", height=min(36 * (len(events) + 1) + 4, 330))


# ============================================================================
# Pages and entry point
# ============================================================================

PAGE_TITLES = {
    'render_time_series_analysis': "Time Series",
    'render_summary_analysis': "Interval Summary",
    'render_plasma_page': "Plasma Parameters",
    'render_psd_analysis': "Power Spectral Density (PSD)",
    'render_wavelet_analysis': "Wavelet Spectrogram",
    'render_pdf_analysis': "PDF and Moments",
    'render_sf_analysis': "Structure Functions",
    'render_cascade_analysis': "Energy Cascade Rate",
    'render_pvi_analysis': "Partial Variance of Increments (PVI)",
}

# Form choices to keep while another page is shown (Streamlit drops the state of undrawn widgets)
_FORM_KEYS = {"probe", "coord", "instruments", "esa_species", "start_date", "end_date", "start_time", "end_time",
              "plot_res", "perf_telemetry"}


def _analysis_page(fn):
    def run():
        data = st.session_state.get('data') or {}
        if not st.session_state.get('data_loaded') or not data:
            st.markdown(f"### {PAGE_TITLES[fn.__name__]}")
            st.info("No data loaded yet. Choose a probe, instruments and an interval first.")
            if st.button("Go to Load Data", type="primary"):
                _go('load')
            return
        fn(data, st.session_state.get('download_info', {}), st.session_state.get('subsample_pts', 50_000))
    run.__name__ = f"page_{fn.__name__}"
    return run


def main():
    apply_custom_css()
    for k, v in (('data', None), ('data_loaded', False), ('download_info', {})):
        st.session_state.setdefault(k, v)
    for k in list(st.session_state.keys()):
        if k in _FORM_KEYS or k.startswith("rate_"):
            st.session_state[k] = st.session_state[k]

    def page(key, fn, path):
        PAGES[key] = st.Page(_analysis_page(fn), title=PAGE_TITLES[fn.__name__], url_path=path)
        return PAGES[key]
    PAGES['load'] = st.Page(render_data_loader, title="Load Data", url_path="load", default=True)
    nav = st.navigation({
        "Data": [PAGES['load']],
        "Inspect": [page('ts', render_time_series_analysis, 'time-series'),
                    page('summary', render_summary_analysis, 'summary')],
        "Plasma": [page('plasma', render_plasma_page, 'plasma')],
        "Spectra": [page('psd', render_psd_analysis, 'psd'), page('wavelet', render_wavelet_analysis, 'wavelet')],
        "Statistics": [page('pdf', render_pdf_analysis, 'pdf'), page('sf', render_sf_analysis, 'structure-functions'),
                       page('cascade', render_cascade_analysis, 'cascade-rate'), page('pvi', render_pvi_analysis, 'pvi')],
    }, position="sidebar", expanded=True)
    _open_link()
    _sync_link()
    # Logo for the top-left corner while the sidebar is collapsed (hidden otherwise, see styles.py)
    if st.button("THEMIS Turbulence Laboratory, home", key="main_logo"):
        _go('load')
    if err := st.session_state.pop('link_error', None):
        st.error(err)
    render_sidebar()
    nav.run()


if __name__ == "__main__":
    main()
