"""
THEMIS Turbulence Lab
=====================
Turbulence diagnostics for THEMIS and ARTEMIS data in the browser. Data are
loaded with PySPEDAS; the analysis follows the MMS Turbulence Lab.
"""

import re
import time
from contextlib import contextmanager
from dataclasses import replace

import streamlit as st

# MUST be the first Streamlit command
st.set_page_config(page_title="THEMIS Turbulence Lab", page_icon="assets/favicon.png", layout="wide",
                   initial_sidebar_state="expanded")

import numpy as np

import figure_settings
from palettes import DEFAULT_PALETTE, PALETTE_HELP, PALETTE_NAMES, swatch_html
from styles import apply_custom_css
from physics import compute_psd_welch
from themis_data import INSTRUMENTS, PROBES, SPECIES, COORDS, MISSION_START, rate_label, spec_label, \
    expected_samples

APP_NAME = "THEMIS Turbulence Lab"
MAX_SAMPLES = 8_000_000      # per product: keeps a free Streamlit Cloud instance within memory
MAX_TOTAL_SAMPLES = 16_000_000   # all products of a request together
MAX_ITEMS = 24               # products in one request
MAX_DAYS = 31                # daily files per product (10 to 60 MB each), so a wrong year is caught before the download


DRAWN_POINTS = 100_000       # points per time-series plot; every time bin keeps its minimum and maximum


# ============================================================================
# Utilities
# ============================================================================

def _craft(probe: str, full: bool = False, when=None) -> str:
    """'b' -> 'THEMIS B', in full 'THEMIS B (ARTEMIS P1)'. The ARTEMIS name starts in 2010, when the two probes
    left for the Moon; when is a time of the data."""
    probe = str(probe or '').lower()
    if probe not in PROBES:
        return ''
    artemis = full and 'ARTEMIS' in PROBES[probe] and (when is None or str(when) >= '2010')
    return PROBES[probe] if artemis else f"THEMIS {probe.upper()}"


def _probe_choice(when):
    """Names for a list of probes, with their place in the mission: 'THEMIS B (P1)' before 2010."""
    return lambda p_: PROBES[p_] if str(when) >= '2010' else PROBES[p_].replace('ARTEMIS ', '')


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


# A page can show several plots one under another. The page function runs once per plot with its own
# number, which goes into every widget key. This module runs afresh for every session and rerun, so the
# globals are not shared between users.
_PLOT = 0
_POSITION = 0       # place of the plot on the page, from the top
_STAGE = None       # where the plots of the current page put their figures and details, see _Stage


def _suffix() -> str:
    return f"~{_PLOT}" if _PLOT else ""


def _k(name: str) -> str:
    """Key of a widget of the current plot. Its value is kept while other pages are shown."""
    S = st.session_state
    S.setdefault('_page_keys', set()).add(name + _suffix())
    if _STAGE is not None:
        S.setdefault('_names_of', {}).setdefault(_STAGE.page, set()).add(name)
    return name + _suffix()


class _Stage:
    """Collects the figures of all plots of a page and draws them as one figure per kind."""

    def __init__(self, page: str, body, details: dict, under: dict):
        self.page, self.body, self.details, self.under = page, body, details, under
        self.slots, self.figures = {}, {}

    def slot(self, key: str, column):
        """Place of a figure on the page; column = (i, n) puts figures side by side."""
        if key not in self.slots:
            if column is None:
                self.slots[key] = self.body.container()
            else:
                i, n = column
                if 'columns' not in self.slots:
                    self.slots['columns'] = self.body.columns(n, gap="small")
                self.slots[key] = self.slots['columns'][i].container()
        return self.slots[key]

    def draw(self, scroll_to=None):
        """Draw everything; scroll_to is the place of the plot the user asked to see."""
        from plots import align_plans, combine_figures, layout_plan
        plans = {k: layout_plan([p_['fig'] for p_ in plots], [p_['label'] for p_ in plots])
                 for k, plots in self.figures.items()}
        align_plans([plans[k] for k, plots in self.figures.items() if plots[0]['column'] is not None])
        for key, plots in self.figures.items():
            with self.slots[key]:
                frames = [p_['frame'] for p_ in plots]
                axis, starts, duration = 'shared', None, 0.0
                if len(plots) > 1 and all(f is not None for f in frames):
                    axis = _time_axis_choice(frames, f"axis_{key}")
                    spans = [_panel_time(f) for f in frames]
                    starts, duration = [sp['start'] for sp in spans], max(sp['duration'] for sp in spans)
                fig = combine_figures([p_['fig'] for p_ in plots], [p_['label'] for p_ in plots],
                                      [p_['scope'] for p_ in plots], axis, starts, duration, plans[key])
                drawn = figure_settings.show(fig, key)
                if scroll_to is not None:
                    S = st.session_state
                    S['_jumps'] = S.get('_jumps', 0) + 1
                    figure_settings.scroll_to(*drawn, scroll_to, S['_jumps'])
                    scroll_to = None


def _show(fig, key: str, scope: str = '', frame=None, column=None, label: str = '', alone: bool = False):
    """Draw a figure with the box to change it. On pages with several plots, figures with the same key are drawn
    as one. frame: the dataset behind a time axis; scope: what the figure shows; alone: draw it right here."""
    from plots import combine_figures
    if _STAGE is None or alone:
        figure_settings.show(combine_figures([fig], [label], [scope]), key + _suffix())
        return
    _STAGE.slot(key, column)
    _STAGE.figures.setdefault(key, []).append(dict(fig=fig, scope=scope, frame=frame, column=column,
                                                   label=label or scope.replace('/', ', ')))


def _details():
    """Where the tables and notes of the current plot go, below or beside the figure."""
    return _STAGE.details[_PLOT]


def _notes(text: str, title: str = "Method and Notes"):
    """Longer explanations, one click away."""
    page = _STAGE.page if _STAGE else "single"
    with st.expander(title, type="compact", key=f"quiet_{title}_{page}{_suffix()}"):
        st.caption(text)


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
def cached_psd(data, times):
    return compute_psd_welch(data, times)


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


# A request is {'items': [item, ...]} with item = {inst, rate, species, probe, coord, trange}: every
# product has its own probe, coordinates and time range. An uploaded file is {'items': [], 'file': name}.

def _item(inst: str, rate: str, species: str, probe: str, coord: str, trange) -> dict:
    if coord not in INSTRUMENTS[inst].coords:
        coord = 'gse'
    return {'inst': inst, 'rate': rate, 'species': species, 'probe': probe, 'coord': coord, 'trange': list(trange)}


def _when(trange) -> str:
    t0, t1 = trange
    return f"{t0[:16]} – {t1[11:16] if t0[:10] == t1[:10] else t1[:16]}"


def _item_label(it: dict, when: bool = True) -> str:
    return (f"{_craft(it['probe'])}, {spec_label(it)}, {it['coord'].upper()}"
            + (f", {_when(it['trange'])}" if when else ""))


def _common(items: list, field: str):
    """The value all items share, else None."""
    return items[0][field] if items and all(it[field] == items[0][field] for it in items) else None


def _share_params() -> dict:
    """Request as address parameters. One probe, frame and interval for all products give the short
    form (probe, t0, t1, c, p=fgm.fgl); otherwise each p holds all of its own."""
    req = st.session_state.get('request')
    if not st.session_state.get('data_loaded') or not req or req.get('file') or not req.get('items'):
        return {}
    items = req['items']
    iso = lambda t: t.replace(' ', 'T')
    probe, trange = _common(items, 'probe'), _common(items, 'trange')
    # STATE has no DSL and is stored as GSE, so the frames are compared without it
    coord = _common([it for it in items if it['inst'] != 'state'] or items, 'coord')
    if probe and trange and coord and all(_item(**dict(it, coord=coord)) == it for it in items):
        return {'probe': probe, 't0': iso(trange[0]), 't1': iso(trange[1]), 'c': coord,
                'p': [".".join(x for x in (it['inst'], it['rate'], it['species']) if x) for it in items]}
    return {'p': [".".join((it['inst'], it['rate'], it['species'], it['probe'], it['coord'], iso(it['trange'][0]),
                            iso(it['trange'][1]))) for it in items]}


def _request_from_link():
    """The request in the address, or None. Raises ValueError for a malformed link."""
    from datetime import datetime
    qp = st.query_params
    codes = qp.get_all('p')
    short = {'probe', 't0', 't1'} <= set(qp.keys())
    if not codes or not (short or all(c.count('.') == 6 for c in codes)):
        return None
    items = []
    for code in codes[:MAX_ITEMS]:
        parts = code.split('.')
        if len(parts) == 7:
            inst, rate, species, probe, coord, a, b = parts
        elif short:
            inst, rate, species = (parts + ['', ''])[:3]
            probe, coord, a, b = qp.get('probe'), qp.get('c') or 'gse', qp.get('t0'), qp.get('t1')
        else:
            raise ValueError(f"cannot read the product '{code}'")
        if probe not in PROBES:
            raise ValueError(f"unknown probe '{probe}'")
        if coord not in COORDS:
            raise ValueError(f"unknown coordinate system '{coord}'")
        if inst not in INSTRUMENTS or rate not in INSTRUMENTS[inst].rates:
            raise ValueError(f"unknown product '{code}'")
        species = species or ('i' if INSTRUMENTS[inst].species else '')
        if species not in (('i', 'e', 'ie') if INSTRUMENTS[inst].species else ('',)):
            raise ValueError(f"unknown species in '{code}'")
        try:
            t0, t1 = (datetime.strptime(t, _LINK_FMT) for t in (a, b))
        except (TypeError, ValueError):
            raise ValueError(f"cannot read the times '{a}' and '{b}'") from None
        if not t0 < t1:
            raise ValueError("the interval ends before it starts")
        if t0.date() < MISSION_START or t1.date() > datetime.now().date():
            raise ValueError(f"the interval must lie between {MISSION_START} and today")
        items.append(_item(inst, rate, species, probe, coord, (t0.strftime(_FMT), t1.strftime(_FMT))))
    return {'items': items}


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
    """(products, probe, time) strings; probe and time are empty when the products differ in them."""
    if req.get('file'):
        return req['file'], '', ''
    items = st.session_state.get('loaded_items') or req['items']
    probe, trange, coord = (_common(items, f) for f in ('probe', 'trange', 'coord'))
    if probe and trange:
        products = " + ".join(spec_label(it) + ("" if coord else f", {it['coord'].upper()}") for it in items)
        return products, _craft(probe, True, trange[0]), _when(trange)
    return f"{len(items)} products", ", ".join(_craft(p) for p in sorted({it['probe'] for it in items})), ''


def _samples(it: dict) -> float:
    import pandas as pd
    return expected_samples(it, (pd.Timestamp(it['trange'][1]) - pd.Timestamp(it['trange'][0])).total_seconds())


def _too_large(it: dict) -> str:
    """Why a product is not loaded because of its size, or ''."""
    import pandas as pd
    days = (pd.Timestamp(it['trange'][1]) - pd.Timestamp(it['trange'][0])).total_seconds() / 86400
    if days > MAX_DAYS:
        return (f"{_item_label(it)}: {days:.0f} days is more than the {MAX_DAYS} days this app loads at once. "
                "Check the dates or choose a shorter interval.")
    if _samples(it) > MAX_SAMPLES:
        return (f"{_item_label(it)}: about {_samples(it):,.0f} samples, more than the {MAX_SAMPLES:,} this app "
                "handles. Choose a shorter interval or a lower rate.")
    return ""


def _request_problems(items: list) -> list:
    problems = [msg for it in items if (msg := _too_large(it))]
    if not problems and (total := sum(_samples(it) for it in items)) > MAX_TOTAL_SAMPLES:
        problems.append(f"The products together have about {total:,.0f} samples, more than the {MAX_TOTAL_SAMPLES:,} "
                        "this app holds at once. Remove some or shorten their intervals.")
    if len(items) > MAX_ITEMS:
        problems.append(f"{len(items)} products are more than the {MAX_ITEMS} this app loads at once")
    return problems


def _dataset_names(results: list) -> list:
    """Name of every loaded quantity as [{quantity: name}, ...]. Whatever differs between the
    products is written behind it: 'FGM (THEMIS B)', 'Ion density (THEMIS C, 2015-01-20)'."""
    items = [it for it, _ in results]
    tranges = list(dict.fromkeys(tuple(it['trange']) for it in items))
    days = [t[0][:10] for t in tranges]
    if len(set(days)) == len(days):
        when = {t: t[0][:10] for t in tranges}
    elif len(set(days)) == 1 and all(t[1][:10] == days[0] for t in tranges):
        when = {t: f"{t[0][11:16]}–{t[1][11:16]}" for t in tranges}
    else:
        when = {t: _when(t) for t in tranges}
    out, used = [], set()
    for it, loaded in results:
        names = {}
        for k in loaded:
            same = [i for i, l in results if k in l]
            tags = []
            if not _common(items, 'probe'):
                tags.append(_craft(it['probe']))
            if not _common(same, 'rate'):
                tags.append(rate_label(it['inst'], it['rate']).split(',')[0].lower())
            if not _common(same, 'coord') and loaded[k].attrs.get('kind') == 'vector':
                tags.append(it['coord'].upper())
            if len(tranges) > 1:
                tags.append(when[tuple(it['trange'])])
            name = f"{k} ({', '.join(tags)})" if tags else k
            if name not in used:         # the same quantity again, from an overlapping choice of species
                used.add(name)
                names[k] = name
        out.append(names)
    return out


def _run_load(req: dict, keep_settings: bool = False) -> list:
    """Load every product of a request into the session. Returns the errors."""
    results, errors = [], []
    items = req['items']
    if problems := _request_problems(items):
        return problems
    bar = st.progress(0.0, text="Loading") if len(items) > 1 else None
    with _timed("Download", st.session_state.get("perf_telemetry", False)):
        for n, it in enumerate(items):
            if bar:
                bar.progress(n / len(items), text=f"Loading {_item_label(it)}")
            label = _item_label(it, when=not _common(items, 'trange'))
            try:
                loaded = load_product(it['inst'], it['rate'], it['probe'], tuple(it['trange']), it['coord'],
                                      it['species'] or 'i')
            except Exception as e:
                errors.append(f"{label}: {e}")
                continue
            for k in [k for k, df in loaded.items() if not np.isfinite(df.to_numpy(dtype=np.float64)).any()]:
                errors.append(f"{label}: {k.lower()} has no valid values in this interval")
                loaded = {name: df for name, df in loaded.items() if name != k}
            if loaded:
                results.append((it, loaded))
    if bar:
        bar.empty()
    if not results:
        return errors or ["no data"]
    datasets = {}
    for (it, loaded), names in zip(results, _dataset_names(results)):
        for k, name in names.items():
            loaded[k].attrs['trange'] = tuple(it['trange'])
            datasets[name] = loaded[k]
    S = st.session_state
    S.data, S.data_loaded, S.subsample_cache = datasets, True, {}
    S.load_warnings, S.loaded_items = errors, [it for it, _ in results]
    S.download_info = {'contexts': list(dict.fromkeys((it['probe'], tuple(it['trange'])) for it, _ in results))}
    S.request = {'items': [dict(it) for it in items]}
    _forget_page_settings(time_only=keep_settings)
    return errors


def _forget_page_settings(time_only: bool = False):
    """New data: drop the limits on time axes, and unless the same products were only moved in time
    also the choices made on the analysis pages, whose defaults follow the data."""
    figure_settings.clear(time_only)
    if not time_only:
        for k in st.session_state.pop('_page_keys', set()):
            st.session_state.pop(k, None)
        for k in [k for k in st.session_state.keys() if str(k).startswith('plots_')]:
            del st.session_state[k]


def _shift_request(direction: int):
    """Load the same products for the window just before (-1) or after (+1), each by its own length."""
    from datetime import datetime
    req = st.session_state.get('request')
    if not req or not req.get('items'):
        return
    items = []
    for it in req['items']:
        t0, t1 = (datetime.strptime(t, _FMT) for t in it['trange'])
        d = (t1 - t0) * direction
        items.append(dict(it, trange=[(t0 + d).strftime(_FMT), (t1 + d).strftime(_FMT)]))
    new = {'items': items}
    errors = _run_load(new, keep_settings=True)
    if st.session_state.get('request') != new:
        st.session_state['sidebar_error'] = "; ".join(errors)
    else:
        _set_form(new)


def _set_form(req: dict):
    """Put a request back into the data form: its last product in the form, and when there are several
    all of them in the load list."""
    if req.get('items'):
        _fill_form(req['items'][-1])
        st.session_state["load_list"] = [dict(it) for it in req['items']] if len(req['items']) > 1 else []


def _fill_form(it: dict):
    from datetime import datetime
    S = st.session_state
    a, b = (datetime.strptime(t, _FMT) for t in it['trange'])
    S["start_date"], S["start_time"], S["end_date"], S["end_time"] = a.date(), a.time(), b.date(), b.time()
    S["probes"], S["coord"], S["inst_key"] = [it['probe']], it['coord'], it['inst']
    S[f"rate_{it['inst']}"] = it['rate']
    if INSTRUMENTS[it['inst']].species:
        S["esa_species"] = it['species']


# ============================================================================
# Mission info
# ============================================================================

@st.dialog("THEMIS and ARTEMIS", width="large")
def view_mission_modal():
    """THEMIS mission details. Styles live in styles.py, diagrams in mission_svg.py."""
    from mission_svg import orbit_svg, artemis_svg

    st.markdown("""
    <p class="mission-lede">
        NASA's THEMIS mission (Time History of Events and Macroscale Interactions during Substorms) was built to
        find <strong>where and when substorms start</strong> in the magnetotail. Five identical probes, launched
        on 17 February 2007, lined up along the tail so that the order in which they saw a disturbance tells where
        it began. Since 2011 two of them orbit the Moon as ARTEMIS.
    </p>
    """, unsafe_allow_html=True)

    figures = [
        ("5", "", "Identical probes, launched 2007"),
        ("60", "R<sub>E</sub>", "ARTEMIS at the Moon, since 2011"),
        ("3", "s", "Spin period; ESA moments every spin"),
        ("8192", "/s", "Wave burst, SCM and EFI"),
    ]
    for col, (value, unit, label) in zip(st.columns(4), figures):
        unit_html = f'<span class="unit">{unit}</span>' if unit else ""
        col.markdown(
            f'<div class="mission-figure"><div class="value">{value}{unit_html}</div>'
            f'<div class="label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(f"""
    <div class="mission-diagrams">
        <figure class="mission-section">
            <h4>Orbits, 2007 to 2010</h4>
            {orbit_svg()}
            <figcaption>Apogees of about 30, 19 and 12 R<sub>E</sub> with periods of 4, 2 and 1 days, so the five
            probes line up along the tail every four days. Inner probes A, D and E still fly near-Earth orbits.
            Not to scale across the boundaries.</figcaption>
        </figure>
        <figure class="mission-section">
            <h4>ARTEMIS</h4>
            {artemis_svg()}
            <figcaption>Probes B and C were moved to lunar orbit in 2010 and 2011. Over each month they cross the
            solar wind, the magnetosheath and the distant tail, and two-point data resolve the lunar wake.
            Distances not to scale.</figcaption>
        </figure>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h4>Instruments in This App</h4>
        <table class="mission-table">
            <thead><tr><th>Instrument</th><th>Measures</th><th>Survey</th><th>Fast survey, burst</th></tr></thead>
            <tbody>
                <tr><td>FGM</td><td>DC magnetic field</td><td>spin fit (3 to 4 s), 4 /s</td><td>128 /s</td></tr>
                <tr><td>SCM</td><td>AC magnetic field, waves</td><td></td><td>8 /s, 128 /s, 8192 /s</td></tr>
                <tr><td>EFI</td><td>Electric field</td><td>spin fit (3 to 4 s)</td><td>8 /s, 128 /s, 8192 /s</td></tr>
                <tr><td>ESA</td><td>Ion and electron moments and energy spectra, eV to about 30 keV</td><td>reduced, every spin</td><td>full and burst distributions</td></tr>
                <tr><td>STATE</td><td>Position</td><td>1 min</td><td></td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mission-section">
        <h4>Science Objectives</h4>
        <ul class="grid-2">
            <li><strong>Substorm onset</strong> Whether a substorm starts with reconnection in the mid tail or with current disruption near Earth</li>
            <li><strong>Particle acceleration</strong> How storms and substorms energise radiation belt and ring current particles</li>
            <li><strong>Dayside coupling</strong> How the solar wind, the foreshock and the magnetosheath drive the magnetopause</li>
            <li><strong>Moon and solar wind</strong> With ARTEMIS: the lunar wake, the distant tail and solar wind turbulence</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # Each entry is a peer-reviewed THEMIS or ARTEMIS result; links resolve via DOI.
    st.markdown("""
    <div class="mission-section" style="margin-top:16px">
        <h4>Selected THEMIS Results</h4>
        <ul class="grid-2">
            <li><strong>Tail reconnection triggers substorms</strong> The probe sequence shows reconnection in the mid tail before auroral intensification.
                <a href="https://doi.org/10.1126/science.1160495" target="_blank">Angelopoulos et al. 2008, Science</a></li>
            <li><strong>Dipolarization fronts</strong> A sharp earthward-moving front of enhanced B<sub>z</sub> seen in turn by the aligned probes.
                <a href="https://doi.org/10.1029/2009GL038980" target="_blank">Runov et al. 2009, GRL</a></li>
            <li><strong>Driver of pulsating aurora</strong> Chorus waves at the equator match pulsating auroral patches seen from the ground.
                <a href="https://doi.org/10.1126/science.1193186" target="_blank">Nishimura et al. 2010, Science</a></li>
            <li><strong>Magnetosheath jets</strong> A statistical study of anti-sunward high-speed jets in the subsolar magnetosheath.
                <a href="https://doi.org/10.5194/angeo-31-1877-2013" target="_blank">Plaschke et al. 2013, Ann. Geophys.</a></li>
            <li><strong>Plasma sheet turbulence</strong> Dipolarization and turbulence during a substorm in THEMIS data and global MHD simulations.
                <a href="https://doi.org/10.1002/2013JA019322" target="_blank">El-Alaoui et al. 2013, JGR</a></li>
            <li><strong>Lunar wake</strong> First ARTEMIS results: counter-streaming plasma populations refilling the wake behind the Moon.
                <a href="https://doi.org/10.1007/s11214-010-9738-8" target="_blank">Halekas et al. 2011, Space Sci. Rev.</a></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Close", width="stretch"):
        st.rerun()


# ============================================================================
# Data form
# ============================================================================

APP_LEDE = (
    "Load field and plasma data from NASA's THEMIS mission and its two ARTEMIS probes in lunar orbit, "
    "then study an interval in one place: plasma parameters, power and wavelet spectra with spectral "
    "ranges classified by plasma scale, PDFs, turbulence intensity, structure functions, scale-dependent "
    "kurtosis, phase coherence, the energy cascade rate and PVI. Products can differ in probe, coordinates and time "
    "range, and any plots can be put one under another. Data are read with PySPEDAS from the THEMIS data server "
    "at UC Berkeley."
)

INSTRUMENT_DESC = {
    'fgm': "DC magnetic field vector. Spin fit every 3 to 4 s and low rate 4 samples/s through each orbit, "
           "high rate 128 samples/s in burst intervals.",
    'scm': "AC magnetic field waveforms in nT. Fast survey 8 samples/s in each orbit's science zone, particle "
           "burst 128 and wave burst 8192 samples/s in short triggered intervals.",
    'efi': "Electric field vector, with the spin-axis component from E·B = 0. Spin fit every 3 to 4 s, fast survey "
           "8 samples/s, burst 128 and 8192 samples/s.",
    'esa': "Ion and electron moments (density, velocity, temperature) and omnidirectional energy spectra, "
           "one per spin (3 s, about 4 s on ARTEMIS).",
    'state': "Probe position from the definitive orbit, one per minute.",
}

RATE_HELP = {
    'fgm': "Spin fit: one per spin (3 to 4 s), the whole orbit. Low rate: 4 samples/s, most of each orbit. High rate: 128 samples/s, "
           "burst intervals only.",
    'scm': "Fast survey: 8 samples/s. Particle burst: 128 samples/s. Wave burst: 8192 samples/s, a few seconds "
           "at a time.",
    'efi': "Spin fit: one per spin (3 to 4 s). Fast survey: 8 samples/s. Particle burst: 128 samples/s. Wave burst: 8192 samples/s.",
    'esa': "Reduced: moments from reduced distributions, every spin, the whole orbit. Full: full distributions, "
           "every spin in fast survey, less often otherwise. Burst: every spin in burst intervals only.",
}

# Starting points where FGM and ESA, ion velocity included, have data (checked)
EXAMPLE_EVENTS = [
    ("Substorm onset in the near-Earth tail, THEMIS D, 26 February 2008 (Angelopoulos et al. 2008)", 'd',
     "2008-02-26 04:00:00", "2008-02-26 05:00:00"),
    ("Solar wind upstream of the Moon, ARTEMIS P2 (THEMIS C), 20 January 2015", 'c',
     "2015-01-20 04:00:00", "2015-01-20 06:00:00"),
]


def _use_example():
    """Fill in the probe and the time range of an example; the chosen products stay as they are."""
    from datetime import datetime
    choice = st.session_state.get("example_event")
    for name, probe, t0, t1 in EXAMPLE_EVENTS:
        if name == choice:
            a, b = datetime.strptime(t0, _FMT), datetime.strptime(t1, _FMT)
            st.session_state["probes"] = [probe]
            st.session_state["start_date"], st.session_state["start_time"] = a.date(), a.time()
            st.session_state["end_date"], st.session_state["end_time"] = b.date(), b.time()
    st.session_state["example_event"] = None


def _sync_end_date():
    """A window within one day moves with its start date. A longer one keeps the end date the
    user chose, unless that would fall before the start."""
    start, end = st.session_state["start_date"], st.session_state["end_date"]
    if end < start or end == st.session_state.get("_last_start_date"):
        st.session_state["end_date"] = start


def _step(number: int, title: str):
    st.markdown(f"<div class='form-step'><span class='form-step-n'>{number}</span>{title}</div>",
                unsafe_allow_html=True)


def _time_range_inputs(prefix: str = ""):
    """Start/end date and time inputs; returns (start, end) datetimes."""
    from datetime import date, datetime
    today = date.today()
    t1, t2, t3, t4 = st.columns(4)
    t1.date_input("Start Date", key=f"{prefix}start_date", min_value=MISSION_START, max_value=today,
                  format="YYYY-MM-DD", on_change=_sync_end_date if not prefix else None)
    t2.time_input("Start Time (UTC)", key=f"{prefix}start_time", step=60)
    t3.date_input("End Date", key=f"{prefix}end_date", min_value=MISSION_START, max_value=today, format="YYYY-MM-DD")
    t4.time_input("End Time (UTC)", key=f"{prefix}end_time", step=60)
    if not prefix:
        st.session_state["_last_start_date"] = st.session_state["start_date"]
    return (datetime.combine(st.session_state[f"{prefix}start_date"], st.session_state[f"{prefix}start_time"]),
            datetime.combine(st.session_state[f"{prefix}end_date"], st.session_state[f"{prefix}end_time"]))


def _add_items(items: list):
    listed = st.session_state.setdefault("load_list", [])
    listed.extend(it for it in items if it not in listed)


def _remove_item(i: int):
    listed = st.session_state.get("load_list", [])
    if 0 <= i < len(listed):
        listed.pop(i)


@st.cache_data(show_spinner=False, ttl=6 * 3600, max_entries=64)
def _coverage(inst: str, probe: str, day: str) -> dict:
    from themis_data import day_coverage
    cov = day_coverage(inst, probe, day)
    if not cov:      # raised, not returned, so that a failed download is not cached as "no data"
        raise LookupError(f"No {INSTRUMENTS[inst].short} data found for {_craft(probe)} on {day}, or the data "
                          "server did not answer")
    return cov


def _pick_burst_interval(table_key: str):
    """Table row picked: put that interval into the time range and switch to its data rate."""
    from datetime import timedelta
    sel = st.session_state.get(table_key)
    rows = sel.selection.rows if sel else []
    table = st.session_state.get("_burst_rows")
    if not rows or table is None:
        return
    t0, t1, rate = table[rows[0]]
    t0 = t0.to_pydatetime().replace(second=0, microsecond=0)
    t1 = t1.to_pydatetime()
    if t1.second or t1.microsecond:
        t1 = t1.replace(second=0, microsecond=0) + timedelta(minutes=1)
    st.session_state["start_date"], st.session_state["start_time"] = t0.date(), t0.time()
    st.session_state["end_date"], st.session_state["end_time"] = t1.date(), t1.time()
    st.session_state[f"rate_{st.session_state.get('inst_key')}"] = rate


_LANE_COLORS = {'burst': '#2ca02c', 'fast': '#1f77b4', 'survey': '#7f7f7f'}


def _rate_kind(inst: str, rate: str) -> str:
    from themis_data import BURST_RATES
    if rate in BURST_RATES.get(inst, ()):
        return 'burst'
    return 'survey' if rate in ('fgs', 'efs', 'r') else 'fast'


def _render_availability(start, end, probes: list, inst_key: str):
    """When each data rate of the instrument has data on the start date, read from that day's
    file, with every fast-survey and burst stretch listed so one can be picked."""
    from functools import partial
    import pandas as pd
    import plotly.graph_objects as go
    from plots import FONT, PLOTLY_CONFIG
    from themis_data import cached_days
    inst = INSTRUMENTS[inst_key]
    if inst_key == 'state':
        return
    day = start.strftime("%Y-%m-%d")
    day0 = pd.Timestamp(day)
    day1 = day0 + pd.Timedelta(days=1)
    with st.expander(f"{inst.short} Data Availability on {day}", expanded=True):
        probe = probes[0]
        if len(probes) > 1:
            probe = st.segmented_control("Probe", probes, default=probes[0], format_func=_craft,
                                         key="avail_probe_" + "".join(probes)) or probes[0]
        _, n_cached = cached_days(inst_key, probe, day0, day0)
        want = st.session_state.setdefault("_coverage_wanted", set())
        if not n_cached and (inst_key, probe, day) not in want:
            st.caption(f"See when {_craft(probe)} {inst.short} has data on {day}, at every data rate, and pick an "
                       f"interval from the list. This reads the day's {inst.short} file (10 to 60 MB), which the "
                       "load then reuses.")
            if st.button(f"Show Availability on {day}", key=f"cov_{inst_key}_{probe}_{day}"):
                want.add((inst_key, probe, day))
                st.rerun()
            return
        # A failed read is remembered for this session only, and only until the user tries again
        failed = st.session_state.setdefault("_coverage_failed", {})
        cov = None
        if (inst_key, probe, day) not in failed:
            with st.spinner(f"Reading the {inst.short} file of {day}"):
                try:
                    cov = _coverage(inst_key, probe, day)
                except Exception as e:
                    failed[(inst_key, probe, day)] = str(e)
        if not cov:
            st.caption(f"{failed[(inst_key, probe, day)]}. Try another day or probe, or try again.")
            if st.button("Try Again", key=f"cov_again_{inst_key}_{probe}_{day}"):
                failed.pop((inst_key, probe, day), None)
                st.rerun()
            return
        fig = go.Figure()
        lanes = []
        for r in inst.rates:
            if r not in cov:
                continue
            name = f"{inst.short} {rate_label(inst_key, r).split(',')[0].lower()}"
            lanes.append(name)
            rows = pd.DataFrame(cov[r], columns=['start', 'end'])
            s0, s1 = rows['start'].clip(lower=day0), rows['end'].clip(upper=day1)
            fig.add_trace(go.Bar(
                y=[name] * len(rows), x=(s1 - s0).dt.total_seconds().clip(lower=20) * 1000, base=s0,
                orientation='h', marker_color=_LANE_COLORS[_rate_kind(inst_key, r)], showlegend=False, width=0.6,
                customdata=list(zip(rows['start'].dt.strftime('%H:%M:%S'), rows['end'].dt.strftime('%H:%M:%S'))),
                hovertemplate="%{customdata[0]} – %{customdata[1]}<extra>" + name + "</extra>"))
        fig.add_vrect(x0=start, x1=end, fillcolor='rgba(70,100,220,0.12)', line_width=0)
        fig.update_layout(
            height=60 + 34 * len(lanes), margin=dict(l=170, r=20, t=10, b=30), barmode='overlay',
            plot_bgcolor='white', paper_bgcolor='white', font=FONT,
            xaxis=dict(type='date', range=[day0, day1], showline=True, linecolor='black', mirror=True,
                       tickfont=dict(color='black'), showgrid=True, gridcolor='#E5E5E5'),
            yaxis=dict(categoryorder='array', categoryarray=lanes[::-1], showline=True, linecolor='black',
                       mirror=True, tickfont=dict(color='black')))
        st.plotly_chart(fig, width="stretch", config={**PLOTLY_CONFIG, 'displayModeBar': False})
        st.caption("Bars show when each data rate has data: gray survey, blue fast survey, green burst. "
                   "Shaded: the chosen window.")
        picks = [(a, b, r) for r in inst.rates if r in cov and _rate_kind(inst_key, r) != 'survey'
                 for a, b in cov[r]]
        if not picks:
            st.caption("Only survey data on this day: any window within the gray bars has data.")
            return
        picks.sort(key=lambda x: (x[0], x[2]))
        table = pd.DataFrame({
            'Start': [a.strftime('%H:%M:%S') for a, _, _ in picks],
            'End': [b.strftime('%H:%M:%S') for _, b, _ in picks],
            'Length': [_duration_text(a, b) or "under 1 s" for a, b, _ in picks],
            'Data Rate': [rate_label(inst_key, r) for _, _, r in picks],
        })
        st.session_state["_burst_rows"] = picks
        table_key = f"burst_table_{inst_key}_{probe}_{day}"
        st.dataframe(table, hide_index=True, width="stretch", key=table_key,
                     on_select=partial(_pick_burst_interval, table_key),
                     selection_mode="single-row", height=min(35 * (len(table) + 1) + 3, 320))
        st.caption("Pick a row to fill in that interval and its data rate")


def render_themis_form():
    """Three steps for one choice of data. Choices go into the load list, each with its own probes,
    product, coordinates and time range."""
    from themis_data import cached_days
    # --- 1. Instrument ---------------------------------------------------------
    _step(1, "Instrument and Probes")
    c_inst, c_probe = st.columns(2)
    inst_key = c_inst.selectbox("Instrument", list(INSTRUMENTS), key="inst_key",
                                format_func=lambda k: f"{INSTRUMENTS[k].name} ({INSTRUMENTS[k].short})")
    probes = c_probe.multiselect("Probes", list(PROBES), key="probes",
                                 format_func=_probe_choice(st.session_state["start_date"]),
                                 placeholder="Choose one or more",
                                 help="Choose several to compare them. A, D and E fly near-Earth orbits (apogee about "
                                      "12 R_E). B and C orbit the Moon as ARTEMIS since 2011; before that they had "
                                      "apogees of 30 and 19 R_E.")
    probes = [p for p in PROBES if p in probes]
    inst = INSTRUMENTS[inst_key]
    st.caption(INSTRUMENT_DESC[inst_key])

    # --- 2. Product ------------------------------------------------------------
    _step(2, "Data Product")
    rates = list(inst.rates)
    if st.session_state.get(f"rate_{inst_key}") not in rates:
        st.session_state[f"rate_{inst_key}"] = 'fgl' if inst_key == 'fgm' else rates[0]
    cols = st.columns(3 if inst.species else 2)
    rate = cols[0].selectbox("Data Rate", rates, key=f"rate_{inst_key}", format_func=lambda r: rate_label(inst_key, r),
                             help=RATE_HELP.get(inst_key))
    species, col_i = '', 1
    if inst.species:
        species = cols[1].selectbox("Species", ['i', 'e', 'ie'], key="esa_species",
                                    format_func=lambda s: " and ".join(SPECIES[x] for x in s))
        col_i = 2
    coord = cols[col_i].selectbox("Coordinates", list(COORDS), key="coord", format_func=COORDS.get,
                                  help="GSE: X to the Sun, Z to ecliptic north. GSM: X to the Sun, Z along the dipole. "
                                       "DSL: despun spacecraft frame, Z along the spin axis. Position has no DSL and "
                                       "is loaded in GSE instead.")
    level = 'l1' if inst_key == 'state' else 'l2'
    st.caption(f"Files `th{(probes or ['?'])[0]}_{level}_{inst_key}_YYYYMMDD`, level {level.upper()}, one per day and "
               "probe, read with PySPEDAS from themis.ssl.berkeley.edu")

    # --- 3. Time range ---------------------------------------------------------
    _step(3, "Time Range")
    st.selectbox("Example Events", [e[0] for e in EXAMPLE_EVENTS], index=None, key="example_event",
                 placeholder="Start from an example event (optional): fills in the probe and the time range",
                 on_change=_use_example, label_visibility="collapsed")
    start, end = _time_range_inputs()
    trange = (start.strftime(_FMT), end.strftime(_FMT))
    current = [_item(inst_key, rate, species, p, coord, trange) for p in probes] if end > start else []
    if end <= start:
        st.error("The end must be after the start")
    else:
        note = f"Duration {_duration_text(start, end)}"
        if _rate_kind(inst_key, rate) == 'burst':
            note += ", burst data exist only in short intervals, see the availability below"
        st.caption(note)
    if not probes:
        st.warning("Choose at least one probe")
    elif end > start:
        _render_availability(start, end, probes, inst_key)

    # --- 4. Load list ----------------------------------------------------------
    _step(4, "Load List")
    listed = st.session_state.setdefault("load_list", [])
    fresh = [it for it in current if it not in listed]
    many = f"{len(fresh)} Products" if len(fresh) > 1 else "This Product"
    st.button("Already in the Load List" if current and not fresh else f"Add {many} to the Load List",
              on_click=_add_items, args=(fresh,), disabled=not fresh, icon=":material/playlist_add:", width="stretch")
    if not listed:
        st.caption("To plot several kinds of data together, add the choice above to the list, change any of it (probe, "
                   "instrument, coordinates, dates or times), and add again. Every entry keeps its own settings.")
    for i, it in enumerate(listed):
        c_lbl, c_rm = st.columns([6, 1], vertical_alignment="center")
        c_lbl.markdown(f"<div class='load-item'>{i + 1}. {_item_label(it)}</div>", unsafe_allow_html=True)
        c_rm.button("Remove", key=f"rm_item_{i}", on_click=_remove_item, args=(i,), type="tertiary")
    if listed and fresh:
        include = st.checkbox("Also load the choice in steps 1 to 3, which is not in the list", value=True,
                              key="include_current", help="\n\n".join(_item_label(it) for it in fresh))
    else:
        include = True
    items = listed + (fresh if include else [])
    problems = _request_problems(items)
    if items and not problems:
        files = {}
        for it in items:
            for day in _days(it['trange']):
                files[(it['inst'], it['probe'], day)] = cached_days(it['inst'], it['probe'], day, day)[1]
        missing = sum(not have for have in files.values())
        st.caption(f"{len(files)} day file{'s' if len(files) != 1 else ''}, "
                   + ("all in the local cache" if not missing else "to download" if missing == len(files) else
                      f"{missing} to download"))
    for p in problems:
        st.warning(p)

    label = f"Load {len(items)} Products" if len(items) > 1 else \
        f"Load {INSTRUMENTS[items[0]['inst']].short} Data" if items else "Load Data"
    if st.button(label, type="primary", width="stretch", disabled=not items or bool(problems)):
        new = {'items': [dict(it) for it in items]}
        with st.spinner("Loading THEMIS data with PySPEDAS"):
            errors = _run_load(new)
        if st.session_state.get('request') == new:
            if len(items) > 1:
                st.session_state["load_list"] = [dict(it) for it in items]
            _go('ts')
        else:
            st.error("Nothing could be loaded. " + "; ".join(errors))
    st.markdown("<div class='form-note'>Data stay in this session until you export them</div>",
                unsafe_allow_html=True)


def _days(trange) -> list:
    """Calendar days an interval touches."""
    import pandas as pd
    a, b = pd.Timestamp(trange[0]), pd.Timestamp(trange[1]) - pd.Timedelta(microseconds=1)
    return [f"{d:%Y-%m-%d}" for d in pd.date_range(a.normalize(), b, freq='D')]


_PROBE_COLORS = {'a': '#d62728', 'b': '#e6a100', 'c': '#2ca02c', 'd': '#1f77b4', 'e': '#9467bd'}


def _orbit_tracks(probes: tuple, trange: tuple, coord: str) -> dict:
    """{probe: positions, or the reason they are missing}. Only load_product caches, so a
    failed download is tried again."""
    out = {}
    for p in probes:
        try:
            out[p] = load_product('state', 'pos', p, trange, coord)['Position']
        except Exception as e:
            out[p] = str(e)
    return out


def render_orbit_form():
    """Orbit projections of the probes from the STATE position."""
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend
    from physics import shue_magnetopause, fairfield_bow_shock
    from datetime import date, time as dtime
    _step(1, "Projection")
    c1, c2 = st.columns(2)
    plane = c1.selectbox("Projection Plane", ['XY', 'XZ', 'YZ'], key="orb_plane")
    coord = c2.selectbox("Coordinates", ['GSE', 'GSM'], key="orb_coord")
    probes = st.multiselect("Probes", list(PROBES), key="orb_probes",
                            format_func=_probe_choice(st.session_state.get("orb_start_date", '2008')))
    _step(2, "Time Range")
    for k, v in (("orb_start_date", date(2008, 2, 24)), ("orb_start_time", dtime(0, 0)),
                 ("orb_end_date", date(2008, 2, 28)), ("orb_end_time", dtime(0, 0))):
        st.session_state.setdefault(k, v)
    start, end = _time_range_inputs("orb_")
    days = (end - start).total_seconds() / 86400
    st.caption("In the tail seasons of 2008 and 2009 the probes had orbits of 1, 2 and 4 days; the ARTEMIS probes "
               "take about a month to circle the Earth with the Moon. Up to 31 days.")
    if days <= 0:
        st.error("The end must be after the start")
    elif days > 31:
        st.warning(f"The interval is {days:.0f} days long. Choose at most 31 days.")
    if not probes:
        st.caption("Pick at least one probe")
    go_ = st.button("Plot Orbits", type="primary", width="stretch", disabled=not (0 < days <= 31) or not probes)
    if go_:
        st.session_state["orb_request"] = (tuple(probes), (start.strftime(_FMT), end.strftime(_FMT)), coord.lower())
    req = st.session_state.get("orb_request")
    if not req:
        return
    probes_, trange, crd = req
    with st.spinner("Loading STATE positions"):
        tracks = _orbit_tracks(probes_, trange, crd)
    ax = {'X': 0, 'Y': 1, 'Z': 2}
    h, v = ax[plane[0]], ax[plane[1]]
    fig = go.Figure()
    if plane in ('XY', 'XZ'):       # nominal boundaries, P_dyn 2 nPa and B_z 0
        th = np.linspace(-np.radians(150), np.radians(150), 400)
        r_mp = shue_magnetopause(np.abs(th), 2.0, 0.0)
        fig.add_trace(go.Scatter(x=r_mp * np.cos(th), y=r_mp * np.sin(th), mode='lines', name='Magnetopause, nominal',
                                 line=dict(color='#8a8a8a', width=1.2, dash='dash'), hoverinfo='skip'))
        r_bs = fairfield_bow_shock(th)
        fig.add_trace(go.Scatter(x=r_bs * np.cos(th), y=r_bs * np.sin(th), mode='lines', name='Bow shock, nominal',
                                 line=dict(color='#b0b0b0', width=1.2, dash='dot'), hoverinfo='skip'))
    errors = []
    span = 15.0
    for p, df in tracks.items():
        if isinstance(df, str):
            errors.append(f"{PROBES[p]}: {df}")
            continue
        xyz = df[['X', 'Y', 'Z']].to_numpy()
        span = max(span, float(np.nanmax(np.abs(xyz[:, [h, v]]))) + 3)
        fig.add_trace(go.Scatter(x=xyz[:, h], y=xyz[:, v], mode='lines', name=_craft(p),
                                 line=dict(color=_PROBE_COLORS[p], width=1.8),
                                 customdata=df.index.strftime('%Y-%m-%d %H:%M'),
                                 hovertemplate="%{customdata}<br>%{x:.1f}, %{y:.1f} R<sub>E</sub><extra>" + _craft(p)
                                               + "</extra>"))
        fig.add_trace(go.Scatter(x=[xyz[-1, h]], y=[xyz[-1, v]], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(color=_PROBE_COLORS[p], size=8)))
    earth = _earth_image()
    if earth:
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2, xanchor='center',
                             yanchor='middle', sizing='stretch', layer='above')
    t0, t1 = trange
    lab_style(fig, height=640, xtitle=f"{plane[0]} {crd.upper()} [R<sub>E</sub>]",
              ytitle=f"{plane[1]} {crd.upper()} [R<sub>E</sub>]", title=f"THEMIS orbits | {t0[:16]} – {t1[:16]}")
    xr = [span, -span] if h == 0 else [-span, span]
    fig.update_xaxes(range=xr, scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-span, span], constrain='domain')
    _show(auto_legend(fig, width=900), "orbits", scope=f"{plane}/{crd}")
    for e in errors:
        st.warning(f"Not loaded: {e}")
    st.caption("STATE positions, 1 min. Dots mark the end of each track. X points to the Sun, which is on the left "
               "in the XY and XZ planes. Boundaries: Shue et al. (1998) magnetopause and Fairfield (1971) bow shock "
               "for average solar wind (P_dyn 2 nPa, B_z 0).")


@st.cache_data(show_spinner=False, max_entries=4)
def _read_upload(raw: bytes) -> dict:
    from themis_data import read_cdf
    return read_cdf(raw)


def render_upload_form():
    """Upload a CDF file: its scalar and vector variables become datasets."""
    _step(1, "Upload a CDF File")
    up = st.file_uploader("CDF File", type=['cdf'], label_visibility="collapsed",
                          help="A CDF file from THEMIS or another space physics mission, up to 200 MB.")
    if up is None:
        st.caption("Variables with one value or a 3- or 4-component vector per time are read, each on its own time "
                   "axis. Plasma parameters, the cascade rate and the solar wind need data loaded from the server.")
        return
    try:
        with st.spinner("Reading the file"):
            found = _read_upload(up.getvalue())
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        return
    _step(2, "Variables")
    names = list(found)
    picked = st.multiselect("Variables", names, key=f"up_vars_{up.file_id}", placeholder="Choose the variables to open",
                            format_func=lambda n: f"{n}  ({'vector' if found[n].attrs.get('kind') == 'vector' else 'scalar'}"
                                                  f", {len(found[n]):,} samples)")
    st.caption(f"{len(names)} time series in {up.name}")
    if st.button("Open in the Lab", type="primary", width="stretch", disabled=not picked):
        st.session_state.data = {n: found[n] for n in picked}
        st.session_state.data_loaded = True
        st.session_state.subsample_cache = {}
        st.session_state.load_warnings = []
        st.session_state.loaded_items = []
        st.session_state.download_info = {'contexts': [], 'file': up.name}
        st.session_state.request = {'file': up.name, 'items': []}
        _forget_page_settings()
        _go('ts')


@st.cache_resource(show_spinner=False)
def _last_updated() -> str:
    """Date of the deployed version: the last commit, else the newest source file."""
    import os
    import subprocess
    from datetime import date
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(['git', 'log', '-1', '--format=%cs'], cwd=here, capture_output=True, text=True,
                             timeout=5).stdout.strip()
        d = date.fromisoformat(out)
    except Exception:
        d = date.fromtimestamp(max(os.path.getmtime(os.path.join(here, f)) for f in os.listdir(here)
                                   if f.endswith('.py')))
    return d.strftime('%B %d, %Y')


def render_data_loader():
    from datetime import date, time as dtime
    st.markdown(f"## {APP_NAME}")
    st.markdown(f"<p class='lede'>{APP_LEDE}</p>", unsafe_allow_html=True)

    req = st.session_state.get('request')
    if st.session_state.get('data_loaded') and req:
        products, sc, when = _request_summary(req)
        c1, c2 = st.columns([5, 2], vertical_alignment="center")
        c1.markdown(f"<div class='loaded-banner'><span>Loaded</span> {', '.join(x for x in (products, sc, when) if x)}"
                    "</div>", unsafe_allow_html=True)
        if c2.button("Back to Analysis", width="stretch"):
            _go('ts')

    defaults = {"probes": ['d'], "coord": 'gse', "inst_key": 'fgm', "rate_fgm": 'fgl', "esa_species": 'ie',
                "start_date": date(2008, 2, 26), "end_date": date(2008, 2, 26),
                "start_time": dtime(4, 0), "end_time": dtime(5, 0), "orb_probes": list(PROBES)}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    mode = st.segmented_control(
        "Start With", ["Load THEMIS Data", "Plot Orbits", "Upload CDF File"],
        default="Load THEMIS Data", key="start_mode", label_visibility="collapsed",
    ) or "Load THEMIS Data"
    if mode == "Load THEMIS Data":
        render_themis_form()
    elif mode == "Plot Orbits":
        render_orbit_form()
    else:
        render_upload_form()

    st.markdown(
        f"""
        <div class="ack">
            We acknowledge NASA contract NAS5-02099 and V. Angelopoulos for use of data from the THEMIS mission,
            C. W. Carlson and J. P. McFadden for ESA data, K. H. Glassmeier, U. Auster and W. Baumjohann for FGM
            data, J. W. Bonnell and F. S. Mozer for EFI data, and A. Roux and O. Le Contel for SCM data.
            <a href="https://doi.org/10.1007/s11214-008-9336-1" target="_blank">Angelopoulos 2008, Space Sci. Rev.</a>
            <p class="author">Built by <a href="https://dwojcik1.github.io" target="_blank">Dariusz A. Wójcik</a>,
            Last updated: {_last_updated()}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_citation()


APP_URL = "https://themis-turbulence-lab.streamlit.app"
SOURCE_URL = "https://github.com/dwojcik1/themis-turbulence-lab"
APP_DOI = ""        # the DOI of all versions from Zenodo, once there is one, for example 10.5281/zenodo.1234567


def _render_citation():
    """How to cite the app, folded at the bottom of the first page."""
    year = _last_updated()[-4:]
    link = f"https://doi.org/{APP_DOI}" if APP_DOI else APP_URL
    field = f"  doi     = {{{APP_DOI}}},\n" if APP_DOI else ""
    _, middle, _ = st.columns([1, 4, 1])
    with middle.expander("How to Cite This App", icon=":material/format_quote:", type="compact", key="quiet_cite"):
        st.caption("Reference")
        st.code(f"Wójcik, D. A. ({year}). {APP_NAME} [Computer software]. {link}", language=None, wrap_lines=True)
        st.caption("Sentence for the acknowledgements, methods or data availability section")
        st.code(f"Figures and analysis were made with the {APP_NAME} (Wójcik, {year}; {link}), which reads THEMIS data "
                "through PySPEDAS.", language=None, wrap_lines=True)
        st.caption("BibTeX")
        st.code(f"@software{{wojcik_themis_turbulence_lab,\n  author  = {{W{{\\'o}}jcik, Dariusz A.}},\n"
                f"  title   = {{{APP_NAME}}},\n  year    = {{{year}}},\n{field}  url     = {{{APP_URL}}},\n"
                f"  note    = {{Source code: {SOURCE_URL}}}\n}}", language="bibtex", wrap_lines=True)
        st.caption("Please also cite the instrument papers of the data you use, "
                   "[Angelopoulos (2008)](https://doi.org/10.1007/s11214-008-9336-1) for the mission and "
                   "[PySPEDAS](https://github.com/spedas/pyspedas).")


# ============================================================================
# Sidebar
# ============================================================================

def _sb_label(text: str, first: bool = False):
    st.markdown(f"<div class='sb-label{' first' if first else ''}'>{text}</div>", unsafe_allow_html=True)


def _render_export(data: dict):
    from export import FORMATS, WHOLE, to_bytes
    keys = [k for k, v in data.items() if hasattr(v, 'to_csv')]
    fmt = st.selectbox("Format", list(FORMATS), key="export_format",
                       help="CDF is the format of the space physics archives, read by PySPEDAS, SPEDAS and Autoplot. netCDF "
                            "is common in models and in Python, MATLAB and IDL.")
    ext, mime = FORMATS[fmt]
    names = keys + (["All Loaded Data"] if ext in WHOLE and len(keys) > 1 else [])
    if st.session_state.get("export_dataset") not in names:
        st.session_state.pop("export_dataset", None)
    name = names[0] if len(names) == 1 else st.selectbox("Dataset", names, key="export_dataset")
    chosen = {k: data[k] for k in keys} if name == "All Loaded Data" else {name: data[name]}
    stem = "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")
    probe = _common([dict(probe=v.attrs.get('probe', '')) for v in chosen.values()], 'probe')
    st.download_button(f"Download {ext.upper()}", data=lambda: to_bytes(chosen, ext),
                       file_name=f"{'th' + probe if probe else 'themis'}_{stem}.{ext}", mime=mime, width="stretch",
                       on_click="ignore")


def _render_color_choice():
    """One palette for the spectrograms and lines of every figure."""
    if st.session_state.get("palette") not in PALETTE_NAMES:
        st.session_state["palette"] = DEFAULT_PALETTE
    name = st.selectbox("Color Palette", PALETTE_NAMES, key="palette", help=PALETTE_HELP)
    st.markdown(swatch_html(name), unsafe_allow_html=True)


def render_sidebar():
    import pandas as pd
    with st.sidebar:
        # Logo at the top of the sidebar (placed by CSS in the header row); opens the home page
        if st.button("THEMIS Turbulence Laboratory, home", key="sb_logo"):
            _go('load')
        data = st.session_state.get('data') or {}
        loaded = st.session_state.get('data_loaded', False) and data
        req = st.session_state.get('request')
        if loaded and req:
            _sb_label("Loaded Data", first=True)
            if req.get('file'):
                st.markdown(f"<div class='sb-card'><b>{req['file']}</b><br>{len(data)} variable"
                            f"{'s' if len(data) != 1 else ''}</div>", unsafe_allow_html=True)
            else:
                products, sc, when = _request_summary(req)
                contexts = st.session_state.get('download_info', {}).get('contexts') or []
                if len(contexts) == 1:
                    probe, trange = contexts[0]
                    reg = region_label({'probe': probe, 'trange': trange})
                    body = (f"<b>{products}</b><br>{sc}, {_duration_text(*[pd.Timestamp(t) for t in trange])}"
                            f"<br><span class='mono'>{when}</span>" + (f"<br>{reg}" if reg else ""))
                else:
                    items = st.session_state.get('loaded_items') or []
                    rows = "".join(f"<div class='sb-item'>{_item_label(it, when=False)}<br><span class='mono'>"
                                   f"{_when(it['trange'])}</span></div>" for it in items[:8])
                    more = f"<div class='sb-item'>and {len(items) - 8} more</div>" if len(items) > 8 else ""
                    body = f"<b>{products}</b>{rows}{more}"
                st.markdown(f"<div class='sb-card'>{body}</div>", unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                if c1.button("← Earlier", width="stretch", help="Same products, each for the window just before its own"):
                    with st.spinner("Loading"):
                        _shift_request(-1)
                    st.rerun()
                if c2.button("Later →", width="stretch", help="Same products, each for the window just after its own"):
                    with st.spinner("Loading"):
                        _shift_request(+1)
                    st.rerun()
            if missing := st.session_state.get('load_warnings'):
                st.caption("Not loaded: " + "; ".join(missing))
            if err := st.session_state.pop('sidebar_error', None):
                st.caption(f"Could not load that window: {err}")
            if st.button("New Request", width="stretch", help="Back to the data form, filled in with this request"):
                _go('load')

            _sb_label("Colors")
            _render_color_choice()

        _sb_label("Tools", first=not (loaded and req))
        c1, c2 = st.columns(2)
        if loaded:
            with c1.popover("Export", width="stretch"):
                _render_export(data)
            if _share_params():
                with c2.popover("Share Link", width="stretch"):
                    st.caption("This link reopens the same probe, products, interval and page. "
                               "The address bar holds it too.")
                    st.code(_share_link(), language=None, wrap_lines=True)
            c1, c2 = st.columns(2)
        if c1.button("Mission Info", width="stretch", help="About the THEMIS and ARTEMIS missions"):
            view_mission_modal()
        st.checkbox("Show Timing", key="perf_telemetry", help="Show how long downloads and computations take")
        st.markdown("<div class='sidebar-author'>Built by "
                    "<a href='https://dwojcik1.github.io' target='_blank'>Dariusz A. Wójcik</a></div>",
                    unsafe_allow_html=True)


# ============================================================================
# Shared helpers for the analysis pages
# ============================================================================

_MAGNITUDES = ('bt', 'et', 'vt', 't')


def _is_magnitude(df, col) -> bool:
    """The magnitude column of a vector (a scalar temperature is also called T)."""
    return df.attrs.get('kind') == 'vector' and str(col).lower() in _MAGNITUDES


def _is_position(df) -> bool:
    return df.attrs.get('instrument') == 'STATE'


def _pick_dataset(col, keys: list, name: str) -> str:
    """Dataset of the current plot. The second plot starts with the second dataset, and so on."""
    if len(keys) == 1:
        return keys[0]
    if st.session_state.get(_k(name)) not in keys:
        st.session_state.pop(_k(name), None)
    return col.selectbox("Dataset", keys, index=_POSITION % len(keys), key=_k(name), width=200)


def _info_of(df, info: dict) -> dict:
    """Probe and interval of one dataset (none for an uploaded file)."""
    return {'probe': df.attrs.get('probe', ''), 'trange': df.attrs.get('trange'), 'file': info.get('file')}


def _context_label(context: tuple) -> str:
    return f"{_craft(context[0], True, context[1][0])}, {_when(context[1])}"


def _pick_context(place, info: dict, name: str):
    """{'probe', 'trange'} for pages that work on a probe and interval instead of a dataset."""
    contexts = info.get('contexts') or []
    context = contexts[0]
    if len(contexts) > 1:
        if st.session_state.get(_k(name)) not in contexts:
            st.session_state.pop(_k(name), None)
        context = place.selectbox("Probe and Interval", contexts, index=_POSITION % len(contexts), key=_k(name),
                                  format_func=_context_label, width=430)
    return {'probe': context[0], 'trange': list(context[1])}


def _options(place):
    """Settings that are changed less often, behind one button."""
    return place.popover("Options", icon=":material/tune:", key=f"options_{_STAGE.page}{_suffix()}")


def _head(title: str):
    """Title of a page. Returns the place for a button at the right end of its line."""
    head = st.container(horizontal=True, vertical_alignment="center", key="plot_head")
    head.markdown(f"### {title}", width="stretch")
    return head.container(width="content")


def _pick_variable(place, df, key: str, options: list, n_datasets: int) -> str:
    """Variable of the current plot: the choice of the first plot, or with a single dataset the next variable.
    Buttons for a few variables, a list for the energy channels of a spectrogram."""
    S = st.session_state
    if S.get(_k(key)) not in options:
        S[_k(key)] = options[_POSITION % len(options)] if n_datasets == 1 else \
            S[key] if S.get(key) in options else options[0]
    if len(options) == 1:
        return options[0]
    if len(options) > 7:
        return place.selectbox("Variable", options, key=_k(key), width=220)
    return place.segmented_control("Variable", options, key=_k(key), required=True,
                                   format_func=lambda c: _button_name(df, c))


def _probe_of(df, info) -> str:
    return str(getattr(df, 'attrs', {}).get('probe') or info.get('probe', '?')).upper()


def _interval_title(probe, label, coord, index) -> str:
    a, b = index[0], index[-1]
    sc = _craft(probe, True, a)
    if a.date() == b.date():
        parts = (sc, label, coord, a.strftime('%d %B %Y'), f"{a:%H:%M:%S} – {b:%H:%M:%S}")
    else:
        parts = (sc, label, coord, f"{a:%d %b %Y %H:%M} – {b:%d %b %Y %H:%M}")
    return " | ".join(p for p in parts if p)


def _span(df, tr=None) -> list:
    """First and last time for a title: the requested interval where the data fill it to within 1 % or 10 s."""
    import pandas as pd
    a, b = df.index[0], df.index[-1]
    if tr := tr or df.attrs.get('trange'):
        a0, b0 = (pd.Timestamp(t) for t in tr)
        near = max(pd.Timedelta(seconds=10), (b0 - a0) / 100)
        a, b = a0 if abs(a - a0) <= near else a, b0 if abs(b - b0) <= near else b
    return [a, b]


def _psd_unit(unit: str) -> str:
    if not unit:
        return "a.u."
    return f"{unit}²/Hz" if unit.isalpha() else f"({unit})²/Hz"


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
    if df.attrs.get('tables', 1) > 1:
        cadence += (f", {df.attrs['tables']} energy tables in this interval, interpolated onto the most common one")
    if instr == 'CDF':
        return f"{key} from {info.get('file', 'the uploaded file')}, {cadence}, {len(df):,} samples"
    return f"{_craft(probe)}, {instr} {rate_txt}, level {df.attrs.get('level', 'L2')}, {cadence}, {len(df):,} samples"


def _valid(datasets: dict) -> dict:
    import pandas as pd
    return {k: v for k, v in datasets.items() if isinstance(v, pd.DataFrame) and not v.empty}


def _lines(datasets: dict) -> dict:
    return {k: v for k, v in _valid(datasets).items() if v.attrs.get('kind') != 'spectrogram'}


def _components(df) -> list:
    return [c for c in df.columns if str(c).lower() not in ('bt', 'vt', 'et', 'r', 'n', 't_par', 't_perp', 't')
            and df.attrs.get('kind') == 'vector'][:3]


_MATH = {'bt': '|B|', 'et': '|E|', 'vt': '|V|'}


def _col_name(col) -> str:
    return _MATH.get(str(col).lower(), str(col))


def _symbol(df, col) -> str:
    """Name of a column in a legend, with real subscripts."""
    from plots import symbol
    return symbol(col, str(df.attrs.get('label') or ''), df.attrs.get('kind', 'scalar'))


def _var_label(df, col) -> str:
    return f"trace of {df.attrs.get('label') or 'the vector'}" if col in ("Trace", "Vector") else _symbol(df, col)


def _button_name(df, col) -> str:
    """Name of a variable on a selector button, set as math: B<sub>x</sub> -> $B_{x}$."""
    if col == "Trace":
        return "Trace (sum of components)"
    if col == "Vector":
        return "Vector (all components)"
    name = _symbol(df, col)
    if '<sub>' not in name:
        return f"${name}$" if name.startswith('|') else name.replace('_', '\\_')
    name = name.replace('∥', '\\parallel').replace('⊥', '\\perp')
    return "$" + re.sub(r'<sub>(.*?)</sub>', r'_{\1}', name) + "$"


def _variable_order(df, extra: str = '') -> list:
    """Magnitude first, then the components, then the sum over the components."""
    cols = list(df.columns)
    first = [c for c in cols if _is_magnitude(df, c)]
    return first + [c for c in cols if c not in first] + ([extra] if extra and len(_components(df)) >= 2 else [])


def _bar(name: str = "main"):
    """A row of controls that wraps on narrow screens. styles.py gives all controls in it one height."""
    return st.container(horizontal=True, gap="medium", vertical_alignment="bottom", key=f"bar_{name}{_suffix()}")


def _number(place, label: str, key: str, lo: float, hi: float, default: float, unit: str = '', width: int = 130,
            help: str = None) -> float:
    """Number box that shows its limits while it is in use. A box the user has not changed follows its default."""
    S = st.session_state
    lo, hi = float(f"{lo:.3g}"), float(f"{hi:.4g}")
    first = min(max(float(f"{default:.3g}"), lo), hi)
    if S.get(key) is not None and S[key] == S.get(f"_first_{key}"):
        S[key] = first
    S[f"_first_{key}"] = first
    _clamp_state(key, lo, hi)
    text = f"{lo:.3g} to {hi:.4g}{f' {unit}' if unit else ''}"
    box = figure_settings.with_limits(place, text, f"plain {key}", width)
    return box.number_input(f"{label} [{unit}]" if unit else label, min_value=lo, max_value=hi, value=first,
                            format="%.4g", key=key, help=help)


def _clamp_state(key: str, lo: float, hi: float):
    """Keep a value typed earlier inside the limits of the data now loaded."""
    if key in st.session_state and st.session_state[key] is not None:
        st.session_state[key] = min(max(st.session_state[key], lo), hi)


def _lag_range(place, label: str, key: str, tau, first: tuple, help: str = None) -> tuple:
    """Two boxes for a range of lags in seconds."""
    lo = _number(place, f"{label} from", _k(f"{key}_lo"), tau[0], tau[-1], first[0], "s", 150)
    hi = _number(place, "to", _k(f"{key}_hi"), tau[0], tau[-1], first[1], "s", 130, help=help)
    if lo < hi:
        return lo, hi
    st.error(f"{label}: the first lag must be below the second. All lags are used until then.")
    return float(tau[0]), float(tau[-1])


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

def _panel_time(df) -> dict:
    """Start and duration of a panel, for an axis of time since the start."""
    import pandas as pd
    tr = df.attrs.get('trange')
    a, b = (pd.Timestamp(t) for t in tr) if tr else (df.index[0], df.index[-1])
    return {'start': a.to_datetime64(), 'duration': (b - a).total_seconds()}


def _two_lines(key: str) -> str:
    """Dataset name for an axis title; when long, what stands in parentheses goes on its own line."""
    return key.replace(' (', '<br>(', 1) if len(key) > 14 else key


def _panel_title(key: str, coord: str, unit: str) -> str:
    name = _two_lines(key)
    return f"{name}{f' {coord}' if coord else ''}" + (f"<br>[{_html_symbol(unit)}]" if unit else "")


def _time_axis_choice(frames: list, name: str) -> str:
    """How panels of different intervals share the page: 'shared', 'elapsed' or 'separate'."""
    spans = [_panel_time(df) for df in frames]
    starts = [np.datetime64(sp['start'], 'ns').astype(np.int64) / 1e9 for sp in spans]
    ends = [a + sp['duration'] for a, sp in zip(starts, spans)]
    if len(spans) < 2 or (max(starts) - min(starts) < 1 and max(ends) - min(ends) < 1):
        return 'shared'
    options = {"One UTC Axis": 'shared', "Time from Start": 'elapsed', "Separate Axes": 'separate'}
    # Intervals far apart would leave thin strips on one axis
    apart = max(ends) - min(starts) > 3 * max(sp['duration'] for sp in spans)
    pick = st.segmented_control("Time Axis", list(options), default="Separate Axes" if apart else "One UTC Axis",
                                key=_k(name), help="The loaded intervals differ. One UTC Axis: every panel shows the "
                                "same time span. Time from Start: panels are lined up at the start of each interval. "
                                "Separate Axes: every panel has its own time axis.")
    return options.get(pick, 'separate' if apart else 'shared')


def _stack_title(frames: list) -> str:
    """Probes and, when all panels show the same one, the interval."""
    probes = sorted({str(df.attrs.get('probe') or '').upper() for df in frames} - {''})
    tranges = {tuple(df.attrs.get('trange') or ()) for df in frames}
    who = _craft(probes[0], True, frames[0].index[0]) if len(probes) == 1 else ", ".join(_craft(p_) for p_ in probes)
    if len(tranges) > 1:
        return who
    return " | ".join(x for x in (who, _interval_title('', '', '', _span(max(frames, key=len)))) if x)


def _line_panel(key, df, subsample_pts):
    from plots import curves
    plot_df = _subsampled(key, df, subsample_pts)
    traces = [(name, plot_df.index, plot_df[c].to_numpy(), color) for name, c, color in curves(df)]
    return {'kind': 'lines', 'traces': traces, **_panel_time(df),
            'ytitle': _panel_title(key, df.attrs.get('coord', ''), df.attrs.get('unit', '')),
            'log': key.split(' (')[0].endswith(('density', 'temperature'))}


def _spectrogram_panel(key, df):
    return {'kind': 'spectrogram', 'df': df, 'unit': df.attrs.get('unit', ''), **_panel_time(df),
            'energy_unit': df.attrs.get('energy_unit', 'eV'), 'label': df.attrs.get('label', 'Flux'),
            'ytitle': f"{_two_lines(key)}<br>E [{df.attrs.get('energy_unit', 'eV')}]"}


def render_time_series_analysis(datasets: dict, info: dict, subsample_pts: int):
    from plots import curves, plot_time_series, plot_stack, plot_spectrogram
    _head(PAGE_TITLES['render_time_series_analysis'])
    for warning in st.session_state.get('load_warnings') or []:
        st.warning(f"Not loaded: {warning}")
    valid = _valid(datasets)
    layout = "One Figure"
    if len(valid) > 1:
        names = list(valid)
        S = st.session_state
        if _k("ts_panels") in S:         # forget datasets that are no longer loaded
            S[_k("ts_panels")] = [k for k in S[_k("ts_panels")] if k in names] or names
        bar = _bar()
        chosen = bar.multiselect("Panels", names, default=names, key=_k("ts_panels"),
                                 help="Drawn one under another in the order of this list. To move a panel to the end, "
                                      "remove it and choose it again.")
        if not chosen:
            st.caption("Choose at least one panel")
            return
        valid = {k: valid[k] for k in chosen}
        layout = bar.segmented_control("Layout", ["One Figure", "Separate"], default="One Figure",
                                       key=_k("ts_layout"), required=True)
    if len(valid) > 1 and layout == "One Figure":
        budget = max(2000, subsample_pts // max(1, len(valid)))
        panels = [(_spectrogram_panel(k, df) if df.attrs.get('kind') == 'spectrogram'
                   else _line_panel(k, df, budget)) for k, df in valid.items()]
        axis = _time_axis_choice(list(valid.values()), "ts_axis")
        fig = plot_stack(panels, title=_stack_title(list(valid.values())), time_axis=axis,
                         panel_height=300 if len(panels) == 1 else 170)
        _show(fig, "stack", scope='/'.join(valid))
        st.caption(("Each panel has its own time axis. " if axis == 'separate' else
                    "All panels share the time axis: zoom one and the others follow. ")
                   + "Click a legend item to show or hide it; double-click to reset.")
        _notes("  \n".join(f"{k}: {_dataset_line(k, df, info)}" for k, df in valid.items()), "About These Data")
        return
    for key, df in valid.items():
        probe = _probe_of(df, info)
        if df.attrs.get('kind') == 'spectrogram':
            _show(plot_spectrogram(df, _interval_title(probe, key, '', _span(df))), f"spec_{key}")
            st.caption(f"{len(df):,} spectra × {df.shape[1]} energy channels, color is log₁₀ energy flux "
                       f"[{df.attrs.get('unit', '')}]. The PSD page treats each channel as a variable.")
            continue
        coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
        plot_df = _subsampled(key, df, subsample_pts)
        ytitle = _panel_title(key, coord, df.attrs.get('unit', ''))
        _show(plot_time_series(plot_df, curves(df), ytitle, _interval_title(probe, key, coord, _span(df))), f"ts_{key}")
        st.caption(f"{_dataset_line(key, df, info)}{f', {coord}' if coord else ''}, {len(plot_df):,} points drawn")


# ============================================================================
# Interval summary
# ============================================================================

def render_summary_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from scipy import stats as sst
    from physics import data_quality, correlation_time
    menu = _head(PAGE_TITLES['render_summary_analysis'])
    tables = {}
    valid = _valid(datasets)
    st.markdown("#### Data Coverage")
    rows = []
    for k, df in valid.items():
        q = data_quality(df.index.values)
        nan = float(np.mean(~np.isfinite(df.to_numpy(dtype=np.float64)))) if df.size else 0.0
        rows.append({'Dataset': k, 'Samples': f"{len(df):,}",
                     'Cadence': f"{q['dt']:.4g} s" if q['dt'] >= 0.01 else f"{1 / q['dt']:.4g} /s",
                     'Duration': _duration_text(df.index[0], df.index[-1]) or f"{q['duration']:.3g} s",
                     'Coverage': f"{100 * q['coverage']:.1f} %", 'Gaps': q['gaps'],
                     'Longest gap': f"{q.get('longest_gap', 0):.3g} s", 'Missing values': f"{100 * nan:.2f} %"})
    tables["Data Coverage"] = pd.DataFrame(rows)
    st.dataframe(tables["Data Coverage"], hide_index=True, width="stretch")
    st.caption("A gap is a step longer than 1.5 times the median cadence. Coverage is the fraction of the "
               "interval with data.")

    vectors = {k: df for k, df in _lines(valid).items() if len(_components(df)) == 3 and not _is_position(df)}
    if vectors:
        st.markdown("#### Fluctuations of Vector Fields")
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
            unit = df.attrs.get('unit', '')
            rows.append({'Dataset': k, 'Mean |⟨x⟩|': f"{b0:.4g} {unit}", 'δ RMS': f"{db:.4g} {unit}",
                         'δ / |⟨x⟩|': f"{db / b0:.3g}" if b0 else "n/a",
                         'Variance ratios λ₁/λ₂, λ₂/λ₃': f"{eig[2] / eig[1]:.2g}, {eig[1] / eig[0]:.2g}",
                         'Min. variance vs mean': f"{ang:.0f}°",
                         'τ_c': f"{tau_c:.3g} s" if np.isfinite(tau_c) else "> interval",
                         'T / τ_c': f"{len(v) * dt / tau_c:.0f}" if np.isfinite(tau_c) else "< 1",
                         'Mean drift / δ': f"{drift:.2f}"})
        tables["Fluctuations of Vector Fields"] = pd.DataFrame(rows)
        st.dataframe(tables["Fluctuations of Vector Fields"], hide_index=True, width="stretch")
        st.caption("x is the vector of each dataset. δ RMS = √(trace of the covariance). Variance ratios come from the covariance eigenvalues "
                   "λ₁ ≥ λ₂ ≥ λ₃ (minimum variance analysis); the angle is between the minimum-variance direction "
                   "and the mean. τ_c: correlation time (autocorrelation 1/e). T/τ_c counts independent samples. "
                   "Mean drift / δ compares the means of the two halves; above about 0.5 the interval is not "
                   "stationary.")

    for k in [k for k in valid if _is_position(valid[k])]:
        pos = valid[k].median()
        st.caption(f"Median {k.lower() if k == 'Position' else k}: X = {pos['X']:.1f}, Y = {pos['Y']:.1f}, Z = {pos['Z']:.1f} R_E "
                   f"({valid[k].attrs.get('coord', '')}), R = {pos['R']:.1f} R_E")

    st.markdown("#### Variables")
    rows = []
    for k, df in _lines(valid).items():
        dt = _cadence(df)
        for c in df.columns:
            x = df[c].to_numpy(dtype=np.float64)
            f = x[np.isfinite(x)]
            if len(f) < 4:
                continue
            rows.append({'Dataset': k, 'Variable': f"|{df.attrs.get('label', '')}|" if _is_magnitude(df, c)
                         else str(c), 'Unit': df.attrs.get('unit', ''), 'Mean': f"{f.mean():.4g}", 'σ': f"{f.std(ddof=1):.4g}",
                         'Min': f"{f.min():.4g}", 'Max': f"{f.max():.4g}", 'Skewness': f"{sst.skew(f):.2f}",
                         'Flatness': f"{sst.kurtosis(f, fisher=False):.2f}",
                         'τ_c [s]': f"{correlation_time(x, dt):.3g}"})
    if rows:
        tables["Variables"] = pd.DataFrame(rows)
        st.dataframe(tables["Variables"], hide_index=True, width="stretch")
    _download_tables(menu, tables)


def _download_tables(place, tables: dict):
    """One button with a list: each table as CSV, or all of them in one file with a section for each."""
    from export import tables_csv
    products, craft, when = _request_summary(st.session_state.get('request') or {'file': ''})
    about = ", ".join(x for x in (products, craft, when) if x)
    with place.popover("Download", icon=":material/download:", key="summary_download"):
        with st.container(key="download_list", gap=None):
            for name, table in tables.items():
                st.download_button(name, table.to_csv(index=False), f"themis_{name.lower().replace(' ', '_')}.csv",
                                   "text/csv", on_click="ignore", width="stretch", type="tertiary", key=f"dl_{name}")
        st.download_button("All Tables Together", tables_csv(tables, about), "themis_interval_tables.csv", "text/csv",
                           on_click="ignore", width="stretch", key="dl_all")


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


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _plasma_series(probe: str, trange: tuple):
    """Every plasma parameter against time, at the times of the ESA ion moments, from FGM averaged over
    each ESA sample. Returns (frame, units, source); VAx, VAy, VAz are the Alfvén velocity in GSE."""
    import pandas as pd
    from physics import plasma_parameters, alfven_units
    errors, m = [], None
    for rate in ('r', 'f'):
        try:
            m = load_product('esa', rate, probe, trange, 'gse', 'ie')
        except Exception as e:
            errors.append(f"{rate_label('esa', rate)}: {e}")
            continue
        if np.isfinite(m['Ion density']['N']).sum() > 1:
            break
        errors.append(f"{rate_label('esa', rate)}: no valid ion density")
        m = None
    if m is None:
        raise ValueError("no ESA moments for this interval (" + "; ".join(errors) + ")")
    n_i = m['Ion density']['N']
    index = n_i.index
    gap = 1.5 * pd.Series(index).diff().median()
    at = lambda x: x[~x.index.duplicated()].reindex(index, method='nearest', tolerance=gap)
    b, fgm_rate = None, ''
    for fgm_rate in ('fgl', 'fgs'):
        try:
            fgm = load_product('fgm', fgm_rate, probe, trange, 'gse')['FGM']
        except Exception as e:
            errors.append(f"FGM {fgm_rate}: {e}")
            continue
        b = _mean_over(index, fgm[['Bx', 'By', 'Bz', 'Bt']])
        if np.isfinite(b[:, 3]).mean() > 0.9:
            break
    if b is None:
        raise ValueError("no FGM data for this interval (" + "; ".join(errors) + ")")
    pos = lambda x: np.where(np.asarray(x, dtype=float) > 0, np.asarray(x, dtype=float), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        params = plasma_parameters(pos(b[:, 3]), pos(n_i), pos(at(m['Electron density']['N'])),
                                   pos(at(m['Ion temperature']['T'])), pos(at(m['Electron temperature']['T'])),
                                   pos(at(m['Ion velocity']['Vt'])))
        va = np.column_stack([alfven_units(b[:, j], 1.0) / np.sqrt(pos(n_i)) for j in range(3)])
    frame = pd.DataFrame({k: v for k, (v, _) in params.items()}, index=index)
    frame[['VAx', 'VAy', 'VAz']] = va
    source = (f"ESA {rate_label('esa', rate).split(',')[0].lower()} moments and FGM "
              f"{rate_label('fgm', fgm_rate).split(',')[0].lower()}, the field averaged over each ESA sample")
    return frame, {k: u for k, (_, u) in params.items()}, source


def _mean_over(index, df) -> np.ndarray:
    """Means of a faster series over the samples of a slower one (edges half-way between them)."""
    t = index.values.astype('datetime64[ns]').astype('int64')
    edges = np.concatenate([[t[0] - (t[1] - t[0]) / 2], (t[1:] + t[:-1]) / 2, [t[-1] + (t[-1] - t[-2]) / 2]])
    slot = np.searchsorted(edges, df.index.values.astype('datetime64[ns]').astype('int64')) - 1
    v = df.to_numpy(dtype=float)
    ok = (slot >= 0) & (slot < len(t)) & np.all(np.isfinite(v), axis=1)
    count = np.bincount(slot[ok], minlength=len(t)).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.column_stack([np.bincount(slot[ok], weights=v[ok, j], minlength=len(t))
                                for j in range(v.shape[1])]) / count[:, None]


_V_A = 'Alfvén speed V_A'


def _html_symbol(name: str) -> str:
    """'Alfvén speed V_A' as 'Alfvén speed V<sub>A</sub>'."""
    return re.sub(r'_(\w+)', r'<sub>\1</sub>', name)


def _plasma_panel(frame, unit: str, name: str, median: float = None, points: int = 20_000) -> dict:
    """Panel of one plasma parameter against time, with the interval median dashed. The Alfvén speed comes
    with the components of the Alfvén velocity."""
    import textwrap
    from plots import COMPONENT_COLORS
    cols = [name] + (['VAx', 'VAy', 'VAz'] if name == _V_A else [])
    sub = _subsample_df(frame[cols], points)
    label = "|V<sub>A</sub>|" if len(cols) > 1 else _html_symbol(name)
    traces = [(label, sub.index, sub[name].to_numpy(), '#000000')]
    traces += [(f"V<sub>A{c[-1]}</sub>", sub.index, sub[c].to_numpy(), COMPONENT_COLORS[i])
               for i, c in enumerate(cols[1:])]
    title = "Alfvén velocity V_A GSE" if len(cols) > 1 else name
    return {'kind': 'lines', 'traces': traces, 'start': frame.index[0].to_datetime64(),
            'median': float(median) if median is not None and np.isfinite(median) else None,
            'duration': (frame.index[-1] - frame.index[0]).total_seconds(),
            'ytitle': _html_symbol("<br>".join(textwrap.wrap(title, 18))) + (f"<br>[{unit}]" if unit else "")}


def _toggle_parameter(key: str, name: str):
    chosen = st.session_state.setdefault(key, [])
    if name in chosen:
        chosen.remove(name)
    else:
        chosen.append(name)
        st.toast(f"{name} is plotted below, in the order of the tables", icon=":material/arrow_downward:")


def _render_plasma_series(info, params: dict, chosen: list, medians: bool):
    """The parameters clicked in the tables against time."""
    from plots import plot_stack
    probe, trange = info['probe'], tuple(info['trange'])
    try:
        with st.spinner("Computing the parameters at every ESA sample"):
            frame, units, source = _plasma_series(probe, trange)
    except Exception as e:
        st.error(str(e))
        return
    empty = [n for n in chosen if not np.isfinite(frame[n]).any()]
    for n in empty:
        st.warning(f"{n}: no valid values in this interval")
    shown = [n for n in chosen if n not in empty]
    if not shown:
        return
    panels = [_plasma_panel(frame, units[n], n, params[n][0] if medians else None) for n in shown]
    axis = frame.iloc[:, :0]
    axis.attrs.update(probe=probe, trange=trange)
    _show(plot_stack(panels, title=_interval_title(probe.upper(), "Plasma Parameters", '', _span(frame, trange)),
                     panel_height=280 if len(shown) == 1 else 170), "plasma_parameters",
          scope=f"{probe}/{trange[0]}/{'/'.join(shown)}", frame=axis)
    with _details():
        cols = shown + (['VAx', 'VAy', 'VAz'] if _V_A in shown else [])
        table = frame[cols].rename(columns={n: f"{n} [{units[n]}]" if units.get(n) else n for n in shown}
                                   | {f"VA{c}": f"VA{c} GSE [km/s]" for c in 'xyz'})
        st.download_button("Download These Parameters (CSV)", table.to_csv(index_label='time'),
                           f"th{probe}_plasma_parameters.csv", "text/csv", on_click="ignore", key=f"pp_csv{_suffix()}")
        st.caption(f"{_craft(probe)}, {source}, {len(frame):,} times. Dashed: the median from the table.")


def _known_plasma(info):
    """Plasma parameters of the interval, computed right away when their files are on this server already."""
    from themis_data import cached_days
    if (done := _plasma_params(info)) or not info.get('probe') or not info.get('trange'):
        return done
    key = (info['probe'], tuple(info['trange']))
    failed = st.session_state.setdefault('plasma_failed', set())
    days = _days(info['trange'])
    if key in failed or any(len(days) != cached_days(i, key[0], days[0], days[-1])[1] for i in ('esa', 'fgm')):
        return None
    try:
        with st.spinner("Computing the plasma parameters"):
            return _plasma_params(info, compute=True)
    except Exception:
        failed.add(key)
        return None


def _compute_plasma_button(info, key: str, label: str = "Compute Plasma Parameters"):
    if st.button(label, key=key + _suffix()):
        try:
            with st.spinner("Loading FGM and ESA moments"):
                _plasma_params(info, compute=True)
            st.rerun()
        except Exception as e:
            st.error(str(e))


def render_plasma_page(datasets: dict, info: dict, subsample_pts: int):
    if _server_only(info):
        return
    info = _pick_context(st, info, "pp_context")
    probe = info['probe'].upper()
    res = _known_plasma(info)
    if res is None:
        st.caption(f"Uses |B| from FGM and ion and electron moments from ESA on {_craft(probe)}, as medians over the "
                   "loaded interval. ESA reduced moments are used, full-distribution moments when reduced ones are "
                   "missing. They are downloaded if not loaded already. Once computed, every parameter can also be "
                   "plotted against time.")
        _compute_plasma_button(info, "pp_compute")
        return
    inp, params = res
    names = list(params)
    groups = [("Plasma", names[:10]), ("Frequencies", names[10:15]), ("Lengths", names[15:19]),
              ("Taylor-Shifted Frequencies", names[19:])]
    pick_key = f"pp_chosen{_suffix()}"
    chosen = st.session_state.setdefault(pick_key, [])
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.caption("Click a parameter to plot it against time.")
    medians = c2.checkbox("Show Medians", value=True, key=_k("pp_medians"), help="Dashed line at the value of the table")

    def _table(title, chunk, slot):
        st.markdown(f"**{title}**")
        with st.container(key=f"pp_rows_{slot}{_suffix()}"):
            for n in chunk:
                c_name, c_value = st.columns([5, 2], vertical_alignment="center", gap="small")
                on = n in chosen
                c_name.button(n, key=f"pp_btn_{n}{_suffix()}", type="primary" if on else "tertiary",
                              icon=":material/check:" if on else ":material/show_chart:", on_click=_toggle_parameter,
                              args=(pick_key, n), help=f"{'Remove' if on else 'Show'} the plot of {n} against time")
                c_value.markdown(f"<div class='pp-value'>{params[n][0]:.4g} <span>{params[n][1]}</span></div>",
                                 unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        _table(*groups[0], 0)
        _table(*groups[2], 2)
    with c2:
        _table(*groups[1], 1)
        _table(*groups[3], 3)
    if chosen:         # in the order of the tables, whatever the order of the clicks
        _render_plasma_series(info, params, [n for n in names if n in chosen], medians)
    mach = params['Alfvén Mach number V/V_A'][0]
    if mach < 2:
        st.warning(f"The flow is slow compared with the Alfvén speed (V/V_A = {mach:.2g}). Taylor's hypothesis is "
                   "unreliable here: read the Taylor-shifted frequencies as rough guides only.")
    with _details():
        _notes(f"{_craft(probe)}, {inp['source']}, medians over the interval. Proton-electron plasma; ESA moments "
               "assume protons. T is the ESA average temperature, v_th = √(2kT/m), ρ = v_th/Ω_c, d = c/ω_p. The "
               "Taylor-shifted frequency f = |V_i| / 2πL puts a length L on the spacecraft-frame frequency axis; it "
               "holds when |V_i| ≫ V_A and fails in slow flows. Mark these frequencies on the PSD and wavelet pages. "
               "In the plots each value comes from the density, temperature, flow speed and field at that time, so the "
               "value of the table, computed from the medians of the interval, can differ slightly from the median of "
               "the curve. The Alfvén velocity V_A = B/√(μ₀ρ) is a vector along the magnetic field.")


# ============================================================================
# Power spectral density
# ============================================================================

def _psd_of(df, col):
    t = df.index.values.astype('datetime64[ns]')
    total = None
    for c in (_components(df) if col == "Trace" else [col]):
        r = cached_psd(df[c].values, t)
        total = r if total is None else replace(total, power=total.power + r.power)
    return total


_RANGE_RULES = (
    "Ranges are named from where they sit, not from their slope. Energy-containing scales lie below 1/2πτ_c (τ_c, the "
    "correlation time) and MHD scales between it and the ion break. In a flow faster than 2 V_A the break is "
    "expected at the Taylor-shifted frequency of the larger of ρ_i and d_i (Chen et al. 2014). In slower flows, as in "
    "the magnetotail, Taylor's hypothesis fails and the break is seen near the proton gyrofrequency f_ci (Kozak et "
    "al. 2018). Above it are the sub-ion scales (Alexandrova et al. 2009) and, beyond the Taylor-shifted ρ_e, "
    "the electron scales, which only burst data reach. A short range around the ion break is the ion transition "
    "(Sahraoui et al. 2010). The name MHD scales is used instead of inertial range because a −5/3 range is often "
    "missing in the magnetosheath (Huang et al. 2017; Rakhmanova et al. 2024).")

# Slopes to look for: name -> index
_SLOPES = {"−1, energy-containing": -1.0, "−3/2, Iroshnikov–Kraichnan": -1.5, "−5/3, Kolmogorov": -5 / 3,
           "−2, along the field": -2.0, "−7/3, kinetic Alfvén waves": -7 / 3,
           "−8/3, intermittent kinetic Alfvén waves": -8 / 3, "Other": None}


@st.cache_data(show_spinner=False, ttl=3600, max_entries=64)
def _clean_spectrum(f: np.ndarray, p: np.ndarray):
    from physics import without_lines
    return without_lines(f, p)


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


def _manual_ranges(place, f, p, lo: float, hi: float, name: str) -> list:
    """Ranges typed by the user: a column with two boxes for each. They start with the automatic ranges."""
    from physics import spectral_breaks
    limits = float(f[0]), float(f[-1])
    found = spectral_breaks(f, p, max_ranges=3, f_lo=lo, f_hi=hi)
    n = place.selectbox("Number of Ranges", [1, 2, 3, 4, 5], index=max(0, len(found) - 1), key=_k(f"psd_n_{name}"), width=160)
    start = spectral_breaks(f, p, max_ranges=int(n), min_slope_change=0.0, f_lo=lo, f_hi=hi)
    if len(start) != n:              # not that many ranges in this spectrum: equal parts
        edges = np.geomspace(lo, hi, n + 1)
        start = list(zip(edges[:-1], edges[1:]))
    row, out = _bar("ranges"), []
    for i, (a, b) in enumerate(start):
        column = row.container(width=170)
        a = _number(column, f"Range {i + 1} from", _k(f"psd_{n}_{i}a_{name}"), *limits, a, "Hz", 170)
        b = _number(column, f"Range {i + 1} to", _k(f"psd_{n}_{i}b_{name}"), *limits, b, "Hz", 170)
        if a < b:
            out.append((a, b))
        else:
            st.error(f"Range {i + 1}: the first frequency must be below the second")
    return sorted(out)


def render_psd_analysis(datasets: dict, info: dict, subsample_pts: int):
    from physics import spectral_breaks, fit_range, fit_limits, noise_spectrum, name_range, find_target_alpha_range, \
        ion_break_frequency
    from plots import psd_ranges_plot
    valid = _valid(datasets)
    keys = sorted(valid, key=lambda k: (valid[k].attrs.get('label') not in ('B', 'E'), _is_position(valid[k])))
    bar = _bar()
    key = _pick_dataset(bar, keys, "psd_dataset")
    df = valid[key]
    info = _info_of(df, info)
    col = _pick_variable(bar, df, "psd_col", _variable_order(df, "Trace"), len(keys))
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
    instrument = df.attrs.get('instrument', '')
    parts = len(_components(df)) if col == "Trace" else 1
    noise = noise_spectrum(instrument, f, parts)
    # Fits leave out interference lines such as the spin tone
    ff, pp = _clean_spectrum(f, p)
    lo0, hi0, why = fit_limits(ff, pp, psd.sampling_frequency / 2, noise_spectrum(instrument, ff, parts),
                               instrument == 'SCM')

    plasma = _known_plasma(info)
    ion_f = electron_f = mach = None
    if plasma:
        val = lambda name: float(plasma[1][name][0])
        mach = val('Alfvén Mach number V/V_A')
        ion_f = ion_break_frequency(val('Ion gyrofrequency f_ci'), val('Taylor frequency of ρ_i'),
                                    val('Taylor frequency of d_i'), mach)[0]
        if mach >= 2:                  # Taylor's hypothesis holds
            electron_f = val('Taylor frequency of ρ_e')
            electron_f = electron_f if np.isfinite(electron_f) and electron_f > 0 else val('Taylor frequency of d_e')
    f_corr = _corr_freq(df, col)

    name = f"{key}_{col}"
    row = _bar("fit")
    mode = row.segmented_control("Spectral Ranges", ["Automatic", "Manual", "Find a Slope", "None"],
                                 default="Automatic", key=_k("psd_fit_mode"), required=True)
    ranges, target = [], None
    if mode == "Automatic":
        k = row.selectbox("Up to N Ranges", [1, 2, 3, 4, 5], index=2, key=_k("psd_nranges"), width=160,
                          help="The number that describes the spectrum best is chosen, up to N. Neighboring ranges "
                               "differ by at least 0.4 in slope.")
        lo = _number(row, "Fit from", _k(f"psd_lo_{name}"), f[0], f[-1], lo0, "Hz", 120)
        hi = _number(row, "Fit to", _k(f"psd_hi_{name}"), f[0], f[-1], hi0, "Hz", 120,
                     help=f"Starts at {why}. Above it the slope is not that of the plasma.")
        if lo < hi:
            ranges = spectral_breaks(ff, pp, max_ranges=int(k), f_lo=lo, f_hi=hi)
            if not ranges:
                st.error("No spectrum between these frequencies")
        else:
            st.error("Fit from must be below Fit to")
    elif mode == "Manual":
        ranges = _manual_ranges(row, ff, pp, lo0, hi0, name)
    elif mode == "Find a Slope":
        target = row.selectbox("Slope α", list(_SLOPES), index=2, key=_k("psd_slope"), width=270)
        alpha_t = _SLOPES[target]
        if alpha_t is None:
            alpha_t = row.number_input("α", -8.0, 2.0, -5 / 3, 0.1, format="%.2f", key=_k("psd_target_alpha"), width=120)
        within = row.number_input("Within ±", 0.05, 0.5, 0.1, 0.05, format="%.2f", key=_k("psd_target_tol"), width=120,
                                  help="Finds the widest part of the spectrum, at least 0.3 decades, whose fitted "
                                       "index is this close to α")
        inside = (ff >= lo0) & (ff <= hi0)
        try:
            a, b, _ = find_target_alpha_range(ff[inside], pp[inside], alpha_t, within)
            ranges = [(float(a), float(b))]
        except Exception as e:
            st.info(str(e)[:1].upper() + str(e)[1:])
    with _options(row):
        mark = st.checkbox("Plasma Scales and Noise", value=True, key=_k("pp_mark"),
                           help="Frequencies of the plasma scales and the noise level of the instrument")
        refs = st.checkbox("Reference Slopes", key=_k("psd_refs"), help="−5/3 and −8/3 guide lines")

    fits = []
    for lo, hi in ranges:
        try:
            a, err, amp = fit_range(ff, pp, lo, hi)
        except ValueError as e:
            st.warning(f"Not fitted, {lo:.3g} to {hi:.3g} Hz: {e}")
            continue
        fits.append(dict(lo=lo, hi=hi, alpha=a, err=err, amp=amp))
    magnetic = df.attrs.get('unit') == 'nT'
    for i, fit in enumerate(fits):
        fit['name'] = f"Slope near {target.split(',')[0]}" if target and target != "Other" else "Fit" if target else \
            name_range(fit['lo'], fit['hi'], i, f_corr, ion_f if magnetic or mach else None, electron_f)

    scales = []
    if mark and plasma:
        known = ('Ion gyrofrequency f_ci', 'Lower hybrid frequency f_LH')
        scales = [(lbl, plasma[1][n_][0]) for n_, lbl in _SCALE_MARKS if mach >= 2 or n_ in known]
    if mark and f_corr and f_corr > f[0]:
        scales = [('1/2πτ<sub>c</sub>', f_corr)] + scales
    probe = _probe_of(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not _is_magnitude(df, col) else ''
    title = _interval_title(probe, f"{instrument or key} {_var_label(df, col)}", coord, _span(df))
    _show(psd_ranges_plot(f, p, _psd_unit(df.attrs.get('unit', '')), fits, scales=scales, title=title, show_refs=refs,
                          noise=noise if mark else None), "psd", scope=f"{key}/{col}",
          label=f"{key}, {_var_label(df, col)}")
    with _details():
        _psd_details(key, df, info, plasma, psd, fits, mode, mach, (float(f[0]), float(f[-1])), len(f) - len(ff))
    if df.attrs.get('label') == 'B' and len(_components(df)) == 3:
        with _STAGE.under[_PLOT]:
            box = st.expander("Anisotropy of B", icon=":material/swap_vert:", key=_k("psd_aniso"), on_change="rerun")
            if box.open:
                with box:
                    _render_anisotropy(df, _components(df), plasma, scales, probe, df.attrs.get('coord', ''))


def _psd_details(key, df, info, plasma, psd, fits, mode, mach, limits, lines: int):
    """Fitted ranges and how the spectrum was made, beside the figure."""
    from physics import RANGE_TYPICAL
    from plots import RANGE_COLORS, _minus
    if fits:
        rows = ""
        for i, x in enumerate(fits):
            again = any(y['name'] == x['name'] for y in fits[:i])
            usual = RANGE_TYPICAL.get(x['name'], '') if df.attrs.get('unit') == 'nT' and not again else ''
            rows += (f"<tr><td><i style='background:{RANGE_COLORS[i % 5]}'></i>{x['name']}"
                     f"<small>{x['lo']:.3g} to {x['hi']:.3g} Hz, {np.log10(x['hi'] / x['lo']):.1f} decades"
                     + (f"<br>Usual: {usual}" if usual else "") + "</small></td>"
                     f"<td>{_minus(x['alpha'])} ± {x['err']:.2f}</td></tr>")
        st.markdown(f"<table class='lab-fits'><tr><th>Range</th><th>Slope α</th></tr>{rows}</table>",
                    unsafe_allow_html=True)
        breaks = [b['lo'] for a, b in zip(fits, fits[1:]) if b['lo'] <= a['hi'] * 1.02]
        if breaks:
            txt = ", ".join(f"{b:.3g} Hz" for b in breaks)
            if plasma:
                val = {n_: plasma[1][k_][0] for n_, k_ in (('f_ci', 'Ion gyrofrequency f_ci'),) + (
                    (('f(ρ_i)', 'Taylor frequency of ρ_i'), ('f(d_i)', 'Taylor frequency of d_i')) if mach >= 2 else ())}
                near = lambda b: min(val.items(), key=lambda kv: abs(np.log10(b / kv[1])))
                txt = ", ".join(f"{b:.3g} Hz = {b / near(b)[1]:.2g} {near(b)[0]}" for b in breaks)
            st.caption(f"Breaks: {txt}")
    if mode in ("Automatic", "Manual") and not plasma and info['trange']:
        st.caption("Without the plasma parameters of this interval the ranges are only numbered and the scales are "
                   "not marked.")
        _compute_plasma_button(info, "pp_compute_psd", "Compute Them (downloads ESA moments)")
    elif plasma and mach < 2:
        st.caption(f"Slow flow, V/V_A = {mach:.2g}: Taylor's hypothesis does not hold, so f_ci marks the ion scales "
                   "and lengths are not put on the frequency axis.")
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
    st.caption(f"{_dataset_line(key, df, info)}{f', {coord}' if coord else ''}")
    _notes(f"Welch (1967) method: Hann window, {psd.nperseg:,}-sample segments overlapping by half, "
           f"{psd.n_segments:,} averaged, sampling {psd.sampling_frequency:.4g} Hz, resolution "
           f"Δf = {psd.sampling_frequency / psd.nperseg:.3g} Hz, {limits[0]:.3g} to {limits[1]:.3g} Hz."
           + (" Ranges are fitted on the spectrum averaged in 20 log-spaced bins per decade, so every decade weighs the "
              "same; ± is the standard error of the slope. Breaks sit where neighboring lines cross. Lines more than 6 "
              f"times above their surroundings, such as the spin tone, are left out of the fit ({lines} "
              f"point{'s' if lines != 1 else ''} here) but are drawn. The automatic fit ends at 0.75 of the Nyquist "
              "frequency, or where the spectrum is within 3 times the instrument noise: 12 pT/√Hz for FGM (Auster et al. "
              "2008), Roux et al. (2008) for SCM." if fits else "")
           + (" " + _RANGE_RULES if fits and mode in ("Automatic", "Manual") else ""))


@st.cache_data(show_spinner=False, ttl=3600, max_entries=16)
def _anisotropy(values: np.ndarray):
    from physics import variance_anisotropy
    return variance_anisotropy(values)


def _beside(width: int, name: str) -> tuple:
    """A place for a figure of a fixed width, and the rest of the line for its table."""
    row = st.container(horizontal=True, gap="medium")
    return row.container(width=width), row.container(width="stretch", key=f"beside_{name}")


def _render_anisotropy(df, comps, plasma, scales, probe, coord):
    import plotly.graph_objects as go
    from physics import angle_deg, field_aligned, log_bin_spectrum
    from plots import lab_style, auto_legend, PSD_WIDTH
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
    left, right = _beside(PSD_WIDTH, f"aniso{_suffix()}")
    right.markdown(_table_html(rows), unsafe_allow_html=True)
    right.caption("Fluctuations about the interval mean field ⟨B⟩. σ²⊥/σ²∥ is 2 for isotropic fluctuations and ≫ 2 "
               "for transverse, Alfvénic ones. The compressibility is near 0 for incompressible, Alfvénic "
               "fluctuations and rises with compressive content. " + note)
    e_par, e1, e2 = field_aligned(values)
    t = df.index.values.astype('datetime64[ns]')
    p_par = cached_psd(values @ e_par, t)
    p_perp = cached_psd(values @ e1, t).power + cached_psd(values @ e2, t).power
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
    lab_style(fig, height=460, xtitle="Frequency [Hz]", ytitle="Ratio", logx=True, logy=True,
              title=_interval_title(probe, "Anisotropy of B", coord, _span(df)))
    fig.update_yaxes(dtick='D2')
    fig.update_layout(width=PSD_WIDTH, title_font_size=16)
    with left:
        _show(auto_legend(fig, width=PSD_WIDTH), "anisotropy", scope=f"{probe}/{coord}", alone=True)
    right.caption("P⊥/P∥ above 2: transverse fluctuations dominate at that frequency. One global mean field is used, "
               "so low frequencies mix in the rotation of the field itself.")


# ============================================================================
# Wavelet spectrogram
# ============================================================================

@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _wavelet(values: np.ndarray, dt: float, f_lo: float, f_hi: float, n_freq: int):
    from physics import morlet_cwt_power, cone_of_influence
    freqs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_freq)
    return freqs, morlet_cwt_power(values, dt, freqs), cone_of_influence(len(values), dt)


def _wavelet_input(df, cols, max_samples: int = 1 << 16):
    """(times, values, dt, block) on a uniform grid, averaged in blocks so that at most max_samples remain."""
    import warnings
    import pandas as pd
    _, grid, dt = _on_grid(df, cols)
    factor = int(np.ceil(len(grid) / max_samples))
    if factor > 1:
        n = len(grid) // factor * factor
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            values = np.nanmean(grid[:n].reshape(-1, factor, len(cols)), axis=1)
    else:
        values = grid
    t0 = df.index.values[0].astype('datetime64[ns]').astype('int64')
    times = pd.to_datetime(t0 + (np.arange(len(values)) * factor + (factor - 1) / 2) * dt * 1e9)
    return times, np.ascontiguousarray(values, dtype=np.float64), float(dt * factor), factor


def _wavelet_marks(info) -> list:
    """[(label, frequency)] of f_ci, f_LH, f_ce/2 and f_ce once the plasma parameters are known."""
    plasma = _plasma_params(info)
    if not plasma:
        return []
    prm = plasma[1]
    f_ce = prm['Electron gyrofrequency f_ce'][0]
    return [('f<sub>ci</sub>', prm['Ion gyrofrequency f_ci'][0]),
            ('f<sub>LH</sub>', prm['Lower hybrid frequency f_LH'][0]), ('f<sub>ce</sub>/2', f_ce / 2),
            ('f<sub>ce</sub>', f_ce)]


def _marks_text(marks: list, f_lo: float, f_hi: float) -> str:
    """Values of the marked frequencies, and which of them lie outside the plot."""
    plain = lambda lbl: re.sub(r'<sub>(.*?)</sub>', r'_\1', lbl)
    inside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if f_lo <= f <= f_hi]
    outside = [f"{plain(lbl)} {f:.3g} Hz" for lbl, f in marks if not f_lo <= f <= f_hi]
    return " ".join(x for x in (f"Marked: {', '.join(inside)}." if inside else "",
                                f"Outside the frequency range shown: {', '.join(outside)}." if outside else "") if x)


def render_wavelet_analysis(datasets: dict, info: dict, subsample_pts: int):
    from plots import wavelet_figure, COMPONENT_COLORS
    lines = {k: v for k, v in _lines(datasets).items() if not _is_position(v)}
    if not lines:
        st.info("Wavelet spectrograms need a time series (B, E, V).")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    bar = _bar()
    key = _pick_dataset(bar, keys, "wav_dataset")
    df = lines[key]
    info = _info_of(df, info)
    comps = _components(df)
    col = _pick_variable(bar, df, "wav_col", _variable_order(df, "Trace"), len(keys))
    cols = comps if col == "Trace" else [col]
    times, values, dt, factor = _wavelet_input(df, cols)
    duration = len(values) * dt
    f_nyq = 0.5 / dt
    if len(values) < 32:
        st.error(f"Only {len(values)} samples: the wavelet transform needs at least 32. Load a longer interval or a "
                 "higher data rate.")
        return
    f_lo = _number(bar, "Lowest", _k(f"wav_flo_{key}"), 1 / duration, f_nyq, 4 / duration, "Hz", 130)
    f_hi = _number(bar, "Highest", _k(f"wav_fhi_{key}"), 1 / duration, f_nyq, f_nyq * 0.8, "Hz", 130)
    with _options(bar):
        with_series = st.checkbox("Time Series Above", value=True, key=_k("wav_series"))
        mark = st.checkbox("Mark $f_{ci}$, $f_{LH}$, $f_{ce}$", value=True, key=_k("wav_mark"))
        normalize = st.checkbox("Relative to Mean", key=_k("wav_norm"),
                                help="Divide each frequency by its time average, so short wave bursts stand out")
        n_freq = st.number_input("Number of Frequencies", 30, 160, 80, 10, key=_k("wav_nf"))
    if f_hi <= f_lo:
        st.error("The highest frequency must be above the lowest")
        return
    try:
        with st.spinner("Computing the wavelet transform"):
            freqs, power, coi = _wavelet(values, dt, float(f_lo), float(f_hi), int(n_freq))
    except Exception as e:
        st.error(f"Wavelet transform failed: {e}")
        return
    gap = ~np.all(np.isfinite(values), axis=1)
    if gap.any():
        power = power.copy()
        power[:, gap] = np.nan
    if mark:
        _known_plasma(info)
    marks = _wavelet_marks(info) if mark else []
    if mark and not marks and info['trange']:
        st.caption("Frequencies f_ci, f_LH and f_ce need the plasma parameters of this interval.")
        _compute_plasma_button(info, "pp_compute_wav")
    plot_df = _subsampled(key, df, min(subsample_pts, 20_000))
    series_cols = [c for c in df.columns if c in cols or _is_magnitude(df, c)]
    series = [(_symbol(df, c), plot_df[c],
               '#000000' if _is_magnitude(df, c) else COMPONENT_COLORS[i % 3])
              for i, c in enumerate(series_cols)]
    probe = _probe_of(df, info)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' and not _is_magnitude(df, col) else ''
    fig = wavelet_figure(times, freqs, power, coi, series=series if with_series else None,
                         series_label=f"{df.attrs.get('label', key)} {coord}".strip(), unit=df.attrs.get('unit', ''),
                         psd_units=_psd_unit(df.attrs.get('unit', '')), marks=marks, normalize=normalize,
                         title=_interval_title(probe, f"{df.attrs.get('instrument', key)} {_var_label(df, col)}",
                                               coord, _span(df)))
    _show(fig, "wavelet", scope=f"{key}/{col}{'/relative' if normalize else ''}", frame=df)
    with _details():
        st.caption(" ".join(x for x in (_marks_text(marks, float(f_lo), float(f_hi)) if marks else "",
                                        _dataset_line(key, df, info)) if x))
        _notes(f"Morlet wavelet (ω₀ = 6, Torrence and Compo 1998), {len(freqs)} log-spaced frequencies. Power is "
               "scaled to a one-sided PSD (2Δt|W|²), comparable with the Welch spectrum. Pale area: cone of "
               "influence; data gaps are left blank."
               + (f" Data averaged in blocks of {factor} samples to {1 / dt:.4g} samples/s before the transform."
                  if factor > 1 else ""))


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
    rows = [(f"Turbulence intensity Ti of {_symbol(df, col)}",
             f"{100 * std / abs(mean):.3g} %" if mean and abs(mean) > 0.2 * std else "undefined: mean close to zero")]
    comps = _components(df)
    if df.attrs.get('kind') == 'vector' and len(comps) >= 3:
        v = df[comps[:3]].to_numpy(dtype=np.float64)
        v = v[np.all(np.isfinite(v), axis=1)]
        if len(v) > 3:
            b0 = float(np.linalg.norm(v.mean(axis=0)))
            db = float(np.sqrt(np.sum(v.var(axis=0, ddof=1))))
            rows.append((f"Ti of the vector {df.attrs.get('label') or ''} (all components)",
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
    from physics import KERNELS, histogram, kde_binned
    from plots import lab_style, auto_legend
    lines = _lines(datasets) or _valid(datasets)
    keys = list(lines)
    bar = _bar()
    key = _pick_dataset(bar, keys, "pdf_dataset")
    df = lines[key]
    col = _pick_variable(bar, df, "pdf_col", _variable_order(df), len(keys))
    quantity = bar.segmented_control("Quantity", ["Values", "Increments"], default="Values", key=_k("pdf_quantity"),
                                     required=True, help="Increments δx(τ) = x(t + τ) − x(t); their PDFs grow heavy "
                                                         "tails at small τ in intermittent turbulence.")
    dt = _cadence(df)
    unit = df.attrs.get('unit', '')
    name = _symbol(df, col)
    if quantity == "Increments":
        raw = _on_grid(df, [col])[1][:, 0]
        max_lag = max(2, min(len(raw) // 10, 5000))
        _clamp_state(_k("pdf_lag"), 1, max_lag)
        lag = bar.slider("Lag τ [samples]", 1, max_lag, 1, key=_k("pdf_lag"), width=220)
        x = raw[lag:] - raw[:-lag]
        name = f"δ{name}(τ = {lag * dt:.3g} s)"
    else:
        x = df[col].to_numpy(dtype=np.float64)
    finite = x[np.isfinite(x)]
    if len(finite) < 10:
        st.error("Too few valid samples")
        return
    plot_type = bar.segmented_control("Estimate", ["Histogram", "Kernel", "Both"], default="Histogram",
                                      key=_k("pdf_type"), required=True)
    kernel, bw = 'gaussian', 1.0
    with _options(bar):
        bins = st.slider("Bins", 20, 300, 80, key=_k("pdf_bins"))
        if plot_type != "Histogram":
            kernel = st.selectbox("Kernel", list(KERNELS), key=_k("pdf_kernel"), format_func=KERNELS.get,
                                  help="Shape of the small bump that stands for each sample. All kernels have the same "
                                       "width (standard deviation h), so the choice changes little.")
            bw = st.select_slider("Bandwidth ×", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], value=1.0, key=_k("pdf_bw"),
                                  help="Multiplies the bandwidth h of Silverman's rule of thumb. Larger is smoother.")
        logy = st.checkbox("Log Y", value=True, key=_k("pdf_logy"))
        gauss = st.checkbox("Gaussian", value=True, key=_k("pdf_gauss"), help="Gaussian with the same mean and σ")
        standard = st.checkbox("Standardize", key=_k("pdf_std"), help="Plot (x − mean)/σ, so shapes can be compared")
    mu, sd = float(np.mean(finite)), float(np.std(finite))
    xs = (finite - mu) / sd if standard and sd > 0 else finite
    fig = go.Figure()
    if plot_type in ("Histogram", "Both"):
        centers, density, width = histogram(xs, bins)
        fig.add_trace(go.Bar(x=centers, y=np.where(density > 0, density, np.nan), name='Histogram', width=width or None,
                             marker_color='#1f77b4', opacity=0.55 if plot_type == "Both" else 0.85))
    if plot_type != "Histogram":
        gx, gy, hw = kde_binned(xs, kernel, bw)
        fig.add_trace(go.Scatter(x=gx, y=np.where(gy > 0, gy, np.nan), mode='lines',
                                 name=f"{KERNELS[kernel]} kernel, h = {hw:.3g}", line=dict(color='#d62728', width=2.2)))
    if gauss:
        m0, s0 = (0.0, 1.0) if standard else (mu, sd)
        gx = np.linspace(xs.min(), xs.max(), 400)
        fig.add_trace(go.Scatter(x=gx, y=np.exp(-0.5 * ((gx - m0) / s0) ** 2) / (s0 * np.sqrt(2 * np.pi)),
                                 mode='lines', name='Gaussian', line=dict(color='black', width=1.5, dash='dash')))
    lab_style(fig, height=520, xtitle=f"({name} − mean) / σ" if standard else name + (f" [{unit}]" if unit else ""),
              ytitle="Probability density", logy=logy,
              title=_interval_title(_probe_of(df, info), df.attrs.get('instrument', key), df.attrs.get('coord', ''), _span(df)))
    if logy:
        h_floor = 1.0 / (len(xs) * (np.ptp(xs) / bins or 1.0))
        top = max(np.nanmax(np.asarray(t.y, dtype=float)) for t in fig.data if t.y is not None)
        fig.update_yaxes(dtick=None, range=[np.log10(h_floor / 2), np.log10(top * 2)])
    fig.update_layout(bargap=0, hovermode='x unified')
    _show(auto_legend(fig, width=520), "pdf", scope=f"{key}/{col}/{quantity}{'/standardized' if standard else ''}",
          label=name)
    with _details():
        try:
            s = _ext_stats(np.ascontiguousarray(x), dt)
            extra = _turbulence_intensity(df, col, s) if quantity == "Values" else None
            st.markdown(_stats_html(s, unit, extra), unsafe_allow_html=True)
            _notes("Gaussian: skewness 0, flatness 3. Uncertainties of skewness and flatness are √(6/N) and "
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
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend, gaussian_line, RANGE_COLORS, COMPONENT_COLORS
    lines = {k: v for k, v in _lines(datasets).items() if not _is_position(v)}
    if not lines:
        st.info("Needs a time series dataset")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    bar = _bar()
    key = _pick_dataset(bar, keys, "sf_dataset")
    df = lines[key]
    comps = _components(df)
    col = _pick_variable(bar, df, "sf_col", (["Vector"] if len(comps) >= 2 else []) + _variable_order(df), len(keys))
    dt = _cadence(df)
    n = len(df)
    if n < 50:
        st.error(f"Only {n} samples: structure functions need at least 50. Load a longer interval or a higher data "
                 "rate.")
        return
    max_s = _number(bar, "Largest Lag", _k(f"sf_max_{key}"), 10 * dt, n * dt / 2, n * dt / 5, "s", 140)
    cols = comps if col == "Vector" else [col]
    values = np.ascontiguousarray(_on_grid(df, cols)[1])
    with st.spinner("Computing increments at every lag"):
        lags, sf = _sf(values, max(2, int(max_s / dt)), 40)
    tau = lags * dt
    unit = df.attrs.get('unit', '')
    orders = [1, 2, 3, 4, 5, 6]
    p_max = max(1, int(np.floor(np.log10(n))) - 1)
    fig = go.Figure()
    for i, p in enumerate(orders):
        fig.add_trace(go.Scatter(x=tau, y=sf[f'S{p}'], mode='lines+markers', name=f"S<sub>{p}</sub>",
                                 line=dict(color=RANGE_COLORS[i % 5] if p != 6 else '#000', width=1.6),
                                 marker=dict(size=4), opacity=1 if p <= p_max else 0.45))
    unit_p = (unit if unit.isalpha() else f"({unit})") + "<sup>p</sup>"
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle=f"S<sub>p</sub>(τ) [{unit_p}]" if unit else "S<sub>p</sub>(τ)",
              logx=True, logy=True, title="Structure functions")
    label = f"{key}, {'all components' if col == 'Vector' else _symbol(df, col)}"
    _show(auto_legend(fig, width=370), "sf", scope=f"{key}/{col}", column=(0, 2), label=label)
    fig = go.Figure()
    if col == "Vector" and sf['K_comp'].shape[1] > 1:
        for j, c in enumerate(cols):
            fig.add_trace(go.Scatter(x=tau, y=sf['K_comp'][:, j], mode='lines', name=_symbol(df, c),
                                     line=dict(color=COMPONENT_COLORS[j % 3], width=1), opacity=0.7))
    fig.add_trace(go.Scatter(x=tau, y=sf['K'], mode='lines+markers', name='K (mean)' if col == "Vector" else 'K',
                             line=dict(color='black', width=2.2), marker=dict(size=5)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Kurtosis K(τ)", logx=True, logy=True,
              title="Scale-dependent kurtosis")
    gaussian_line(fig)
    _show(auto_legend(fig, width=370), "kurtosis", scope=f"{key}/{col}", column=(1, 2), label=label)

    with _details():
        _render_exponents(key, col, tau, sf, orders, p_max, dt, n)


def _render_exponents(key, col, tau, sf, orders, p_max, dt, n):
    """Scaling exponents fitted over a range of lags."""
    import pandas as pd
    import plotly.graph_objects as go
    from physics import scaling_exponents
    from plots import lab_style, auto_legend
    st.markdown("#### Scaling Exponents ζ<sub>p</sub>", unsafe_allow_html=True)
    whole = tau[-1] / tau[0]
    bar = _bar("exponents")
    rng = _lag_range(bar, "Fit", f"sf_fit_{key}_{col}", tau, (tau[0] * whole ** 0.2, tau[0] * whole ** 0.7),
                     help="Lags used for ζ_p. Set them to the inertial range of your interval; the first values are only "
                          "the middle of the plotted lags.")
    ess = bar.checkbox("Extended Self-Similarity", key=_k("sf_ess"),
                       help="Fit S_p against S_3 instead of τ (Benzi et al. 1993); widens the usable range")
    zeta = scaling_exponents(tau, sf, orders, rng, ess=ess)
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
        _show(auto_legend(fig, width=700), "zeta", scope=f"{key}/{col}", alone=True)
    with g2:
        st.dataframe(pd.DataFrame({'p': orders, 'ζ_p (fit)': [f"{z:.3f} ± {e:.3f}" for z, e in zip(zs, es)],
                                   'ζ_p / ζ_3': [f"{z:.3f}" for z in zs_n], 'K41 p/3': [f"{p / 3:.3f}" for p in orders]}),
                     hide_index=True, width="stretch", height=35 * 7 + 3)
    _notes(f"S_p(τ) = ⟨|δx(τ)|^p⟩ with δx the {'vector increment magnitude' if col == 'Vector' else 'increment'}, "
               f"on a uniform {dt:.3g} s grid that skips data gaps. K(τ) = ⟨δx_i⁴⟩/⟨δx_i²⟩², per component"
               f"{' and averaged' if col == 'Vector' else ''}; Gaussian 3, growth towards small τ is the signature "
               "of intermittency. ζ_p are normalized by ζ_3 to compare with K41 (p/3) and She and Lévêque (1994). "
               f"With {n:,} samples, orders above about p = {p_max} are not converged (Dudok de Wit 2004) and "
               "drawn faded.")


# ============================================================================
# Phase coherence
# ============================================================================

_TRENDS = {'Cubic': 3, 'Linear': 1, 'None': None}
PHASE_MAX_SAMPLES, PHASE_LAGS = 1 << 20, 30


@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def _phase_coherence(x: np.ndarray, max_lag: int, n_copies: int, order):
    """Index and increment kurtosis of one variable (cached, so adding a variable computes only that one)."""
    from physics import phase_coherence, close_series, structure_functions, log_lags
    lags = log_lags(len(x), max_lag, PHASE_LAGS)
    return lags, phase_coherence(x, lags, n_copies, order), structure_functions(close_series(x, order), lags, (1,))['K']


def render_phase_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import log_lags, longest_block
    from plots import lab_style, auto_legend, gaussian_line, COMPONENT_COLORS
    lines = {k: v for k, v in _lines(datasets).items() if not _is_position(v)}
    if not lines:
        st.info("Needs a time series dataset")
        return
    keys = sorted(lines, key=lambda k: (lines[k].attrs.get('label') not in ('B', 'E'), k))
    bar = _bar()
    key = _pick_dataset(bar, keys, "phase_dataset")
    df = lines[key]
    order = _variable_order(df)
    cols = bar.pills("Variables", order, selection_mode="multi", default=order, key=_k(f"phase_cols_{key}"),
                     format_func=lambda c: _button_name(df, c))
    cols = [c for c in df.columns if c in cols]
    if not cols:
        st.caption("Pick at least one variable")
        return
    grid_t, grid, dt = _on_grid(df, list(df.columns))
    grid = grid[:, [list(df.columns).index(c) for c in cols]]
    block, i0, i1 = longest_block(grid)
    if len(block) < 256:
        st.error(f"Only {len(block)} samples in a row without a gap: the phases need at least 256. Load a longer "
                 "interval or a higher data rate.")
        return
    if len(block) < 0.98 * len(grid):
        st.warning(f"Phases need data without gaps, so only the longest unbroken stretch is used: "
                   f"{grid_t[i0]:%Y-%m-%d %H:%M:%S} to {grid_t[i1 - 1]:%H:%M:%S}, "
                   f"{100 * len(block) / len(grid):.0f} % of the interval.")
    factor = int(np.ceil(len(block) / PHASE_MAX_SAMPLES))
    if factor > 1:
        block = block[:len(block) // factor * factor].reshape(-1, factor, block.shape[1]).mean(axis=1)
        dt *= factor
    n = len(block)

    max_s = _number(bar, "Largest Lag", _k(f"phase_max_{key}"), 10 * dt, n * dt / 4, n * dt / 10, "s", 140)
    max_lag = max(2, int(max_s / dt))
    tau = log_lags(n, max_lag, PHASE_LAGS) * dt
    rng = _lag_range(bar, "Average", f"phase_mean_{key}", tau, (tau[0], tau[-1]),
                     help="Lags averaged in the table, shaded in the plot. They start with every lag; set them to the "
                          "range you study.")
    with _options(bar):
        trend = st.segmented_control("Remove Trend", list(_TRENDS), default="Cubic", key=_k("phase_trend"), required=True,
                                     help="Polynomial subtracted before the phases are computed. A slow change across "
                                          "the interval is itself a coherent structure and raises the index. Cubic as "
                                          "in Chian and Miranda (2009).")
        copies = st.number_input("Random-Phase Copies", 20, 500, 100, 10, key=_k("phase_copies"),
                                 help="Copies of the signal with the same spectrum and random phases. More copies give "
                                      "a smoother index and take longer.")
    results = {}
    try:
        with st.spinner("Computing the random-phase copies"), \
                _timed("Phase coherence", st.session_state.get("perf_telemetry", False)):
            for j, c in enumerate(cols):
                if np.ptp(block[:, j]) > 0:
                    results[c] = _phase_coherence(np.ascontiguousarray(block[:, j]), max_lag,
                                                  int(copies), _TRENDS[trend])
    except Exception as e:
        st.error(f"Phase coherence failed: {e}")
        return
    if not results:
        st.error("The chosen variables are constant in this interval")
        return
    names, plain = {c: _symbol(df, c) for c in results}, {c: _col_name(c) for c in results}
    comps = _components(df)
    scalar_colors = ['#000000', '#d62728', '#1f77b4', '#2ca02c']
    colors = {c: '#000000' if _is_magnitude(df, c) else COMPONENT_COLORS[comps.index(c) % 3] if c in comps
              else scalar_colors[i % 4] for i, c in enumerate(results)}

    sel = (tau >= rng[0] * 0.98) & (tau <= rng[1] * 1.02)
    coord = df.attrs.get('coord', '') if df.attrs.get('kind') == 'vector' else ''
    fig = go.Figure()
    fig.add_vrect(x0=rng[0], x1=rng[1], fillcolor="rgba(53,102,214,0.10)", line_width=0, layer='below')
    lo = np.min([r['lo'] for _, r, _ in results.values()], axis=0)
    hi = np.max([r['hi'] for _, r, _ in results.values()], axis=0)
    ok = np.isfinite(lo) & np.isfinite(hi)
    fig.add_trace(go.Scatter(x=np.r_[tau[ok], tau[ok][::-1]], y=np.r_[hi[ok], lo[ok][::-1]], fill='toself',
                             fillcolor='rgba(120,120,120,0.28)', line=dict(width=0), mode='lines',
                             name='Random', hoverinfo='skip'))
    for c, (_, r, _) in results.items():
        fig.add_trace(go.Scatter(x=tau, y=r['C'], mode='lines+markers', name=names[c],
                                 line=dict(color=colors[c], width=1.8), marker=dict(size=4)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Phase coherence index C<sub>φ</sub>", logx=True)
    shown = np.concatenate([r['C'] for _, r, _ in results.values()] + [lo, hi])
    shown = shown[np.isfinite(shown)]
    fig.update_yaxes(range=[min(-0.1, shown.min() - 0.05), max(1.05, shown.max() + 0.05)] if len(shown) else [-0.1, 1.05])
    _show(auto_legend(fig, width=370), "phase", scope=f"{key}/index", column=(0, 2), label=key)
    fig = go.Figure()
    for c, (_, _, k) in results.items():
        fig.add_trace(go.Scatter(x=tau, y=k, mode='lines+markers', name=names[c],
                                 line=dict(color=colors[c], width=1.8), marker=dict(size=4)))
    lab_style(fig, height=460, xtitle="Lag τ [s]", ytitle="Increment kurtosis K(τ)", logx=True, logy=True)
    gaussian_line(fig)
    _show(auto_legend(fig, width=370), "phase_k", scope=f"{key}/kurtosis", column=(1, 2), label=key)

    with _details():
        rows = []
        for c, (_, r, _) in results.items():
            good = sel & np.isfinite(r['C'])
            if not good.any():
                rows.append({'Variable': plain[c], 'Mean C': "not determined", 'Largest C': "–", 'At τ [s]': "–",
                             'Lags Above Random': "–"})
                continue
            best = np.nonzero(good)[0][int(np.argmax(r['C'][good]))]
            rows.append({'Variable': plain[c], 'Mean C': f"{r['C'][good].mean():.3f}",
                         'Largest C': f"{r['C'][best]:.3f} ± {r['err'][best]:.3f}", 'At τ [s]': f"{tau[best]:.3g}",
                         'Lags Above Random': f"{int(np.sum(r['C'][good] > r['hi'][good]))} of {int(good.sum())}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if any(np.isnan(r['C']).any() for _, r, _ in results.values()):
            st.caption("Lags where the index cannot be determined (its uncertainty is above 0.25) are left out: load a "
                       "longer interval to reach them.")
        _notes(
            "C_φ(τ) = (S_PRS − S_ORG)/(S_PRS − S_PCS) with S(τ) = ⟨|x(t + τ) − x(t)|⟩ (Hada et al. 2003; Koga et al. 2007; "
            "Chian and Miranda 2009). ORG is the signal, PRS the mean of copies with the same power spectrum and random "
            "phases, PCS the copy with all phases equal. 0: random phases; 1: fully aligned phases, that is coherent "
            "structures. At the largest τ it can leave this range and says little. Gray: where 95 % of the random-phase copies fall; ± is their standard deviation. If the kurtosis "
            "and C_φ rise together towards small τ, the intermittency comes from coherent structures. Noise has random "
            "phases, so C_φ drops where the instrument noise takes over.")
        st.caption(f"{_dataset_line(key, df, info)}{f', {coord}' if coord else ''}. {n:,} samples analyzed"
                   + (f", averaged in blocks of {factor} to {1 / dt:.4g} samples/s" if factor > 1 else "")
                   + ". Fourier phases assume a periodic signal, and a jump between its ends would count as a coherent "
                     "structure. Whatever trend is chosen, the ends are therefore trimmed by at most 2 % to a common level "
                     "and the line joining them is subtracted. The random phases start from a fixed seed, so a repeat gives the same result.")
        table = {'tau_s': tau}
        for c, (_, r, k) in results.items():
            table.update({f"C_{c}": r['C'], f"C_{c}_random_2.5%": r['lo'], f"C_{c}_random_97.5%": r['hi'], f"K_{c}": k})
        st.download_button("Download Phase Coherence (CSV)", pd.DataFrame(table).to_csv(index=False),
                           "themis_phase_coherence.csv", "text/csv", on_click="ignore", key=f"phase_csv{_suffix()}")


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
        best = None
        for fg_rate in ('fgl', 'fgs'):
            try:
                fgm = load_product('fgm', fg_rate, probe, trange, 'gse')['FGM']
            except Exception:
                continue
            b = _mean_over(v.index, fgm[['Bx', 'By', 'Bz']])
            cover = float(np.mean(np.isfinite(b[:, 0])))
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
    if x == 0 or 1e-2 <= abs(x) < 10 ** digits:
        return f"{x:.{digits}g}".replace('-', '−')
    m, e = f"{x:.{digits - 1}e}".split('e')
    return f"{m} × 10{str(int(e)).translate(_SUP)}"


def render_cascade_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import alfven_units, correlation_time, angle_deg, _E, _MP
    from plots import lab_style, auto_legend
    if _server_only(info):
        return
    bar = _bar()
    info = _pick_context(bar, info, "cas_context")
    probe, trange = info['probe'], info['trange']
    key = (probe, tuple(trange))
    store = st.session_state.setdefault('cascade_inputs', {})
    if key not in store:
        st.markdown("<p class='lede'>How fast does turbulence pass energy from large scales to small ones, where it heats "
                    "the plasma? The third-order law of Politano and Pouquet (1998) gives that rate ε from the ion velocity, "
                    f"the density and the magnetic field. This loads the ESA ion moments and FGM data of {_craft(probe)}; "
                    "the moments come every spin (3 to 4 s), so the rate reaches down to lags of a few spins.</p>",
                    unsafe_allow_html=True)
        if st.button("Compute Cascade Rate", type="primary", key="cascade_go" + _suffix()):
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
    max_s = _number(bar, "Largest Lag", _k(f"cas_max_{key}"), 10 * dt, len(v) * dt / 2, len(v) * dt / 4, "s", 140)
    lags, res = _cascade(np.ascontiguousarray(v), np.ascontiguousarray(b_a), dt, max(2, int(max_s / dt)))
    tau = lags * dt
    speed = res['speed']
    # The mean vector is much smaller than the field itself where B turns, so the plasma scales use the median |B|
    b0, b_typical = float(np.linalg.norm(np.nanmean(bnt, axis=0))), float(np.nanmedian(np.linalg.norm(bnt, axis=1)))
    d_i = 227.7 / np.sqrt(n0)
    rho_i = np.sqrt(2 * inp['t_i'] * _E / _MP) / (_E * b_typical * 1e-9 / _MP) / 1e3
    tau_i = max(d_i, rho_i) / speed
    tau_c = correlation_time(bnt, dt)
    ok_rng = np.isfinite(tau_c) and tau_c > tau_i
    first = tuple(np.clip((tau_i, tau_c) if ok_rng else (0, 0), tau[0], tau[-1]))
    if first[1] < 1.3 * first[0]:         # no inertial range among these lags: their middle part
        first = tau[0] * (tau[-1] / tau[0]) ** 0.3, tau[0] * (tau[-1] / tau[0]) ** 0.7
    rng = _lag_range(bar, "Average", f"cas_mean_{key}", tau, first,
                     help="Lags averaged for ε, shaded in the plot. They start with the inertial range, from the ion "
                          "scale to the correlation time.")
    sel = (tau >= rng[0] * 0.995) & (tau <= rng[1] * 1.005) & np.isfinite(res['eps'])

    fig = go.Figure()
    fig.add_vrect(x0=rng[0], x1=rng[1], fillcolor="rgba(53,102,214,0.10)", line_width=0, layer='below')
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
              logy=True, title=_interval_title(probe, "Energy Cascade Rate", '', [pd.Timestamp(t) for t in trange]))
    _show(auto_legend(fig, width=900), "cascade", scope=f"{probe}/{trange[0]}", label=_context_label(key))
    with _details():
        eps_sel = res['eps'][sel]
        # The lags of a range are not independent, so their mean is as uncertain as a single one
        error = float(np.nanmedian(res['err'][sel])) if len(eps_sel) else float('nan')
        rho = n0 * 1e6 * _MP
        left, right = st.columns(2, gap="large")
        with left:
            if len(eps_sel):
                m = float(np.mean(eps_sel))
                rows = [("ε, mean over the range", f"{_sci(m)} J kg⁻¹ s⁻¹"),
                        ("Its standard error", f"{_sci(error, 2)} J kg⁻¹ s⁻¹"),
                        ("ε⁺, ε⁻", f"{_sci(float(np.mean(res['eps_p'][sel])))}, {_sci(float(np.mean(res['eps_m'][sel])))} J kg⁻¹ s⁻¹"),
                        ("ρε", f"{_sci(m * rho)} W m⁻³"),
                        ("Lags with ε > 0", f"{float(np.mean(eps_sel > 0)) * 100:.0f} % of {int(sel.sum())}")]
            else:
                rows = [("ε", "no lags in the chosen range")]
            rows += [("Mean flow U", f"{speed:.0f} km/s"),
                     ("θ<sub>BV</sub>", f"{angle_deg(np.nanmean(bnt, axis=0), np.nanmean(v, axis=0)):.0f}°"),
                     ("n, |B₀|", f"{n0:.3g} cm⁻³, {b0:.3g} nT"),
                     ("Ion scale, τ<sub>c</sub>", f"{tau_i:.3g} s, {tau_c:.3g} s" if np.isfinite(tau_c) else f"{tau_i:.3g} s, –"),
                     ("Samples", f"{nsamp:,} at {dt:.3g} s")]
            st.markdown(_table_html(rows), unsafe_allow_html=True)
        with right:
            _cascade_checks(eps_sel, error, dur / tau_c if np.isfinite(tau_c) else float('nan'),
                            speed / (21.8 * b_typical / np.sqrt(n0)), float(np.nanstd(dens) / n0))
        _notes(
            f"{inp['source']}, {_period(df)}. ε is the energy that each kilogram of plasma passes from large to small "
            "scales per second, and so an estimate of the heating rate of the turbulence. Elsasser fields z± = v ± b with "
            "b = B/√(μ₀ρ) at the mean density, Taylor's "
            "hypothesis along the mean flow U: ε± = 3⟨(δz∓·Û)|δz±|²⟩/(4Uτ), ε = (ε⁺ + ε⁻)/2 (Politano and Pouquet "
            "1998; Sorriso-Valvo et al. 2007). Filled markers: ε > 0, a direct cascade; open markers: ε < 0. The shaded "
            "band is the averaged range; by default it runs from the Taylor-shifted ion scale (larger of ρ_i and d_i, "
            "dotted line) to the correlation time of B. Error bars are standard errors that count one independent sample "
            "per lag length. The law assumes homogeneous, isotropic, incompressible "
            "turbulence. Hadid et al. (2018) found with Cluster and THEMIS that ρε is about 10⁻¹³ W m⁻³ in the "
            "magnetosheath, some two orders of magnitude or more above the fast solar wind (about 10⁻¹⁶), and "
            "that density fluctuations, which this law leaves out, raise the rate.")


def _cascade_checks(eps, error: float, n_corr: float, mach: float, compress: float):
    """Whether the interval meets the assumptions of the third-order law."""
    same = float(max(np.mean(eps > 0), np.mean(eps < 0))) if len(eps) else float('nan')
    clear = abs(float(np.mean(eps))) / error if len(eps) and error > 0 else float('nan')
    checks = [("Clear of zero, |ε| ≥ 2 standard errors", f"{clear:.2g}", clear >= 2),
              ("One sign over the range", f"{100 * same:.0f} % of the lags", same >= 0.9),
              ("Enough samples, T/τ<sub>c</sub> ≥ 10", f"{n_corr:.0f}", n_corr >= 10),
              ("Taylor's hypothesis, V/V<sub>A</sub> ≥ 2", f"{mach:.2g}", mach >= 2),
              ("Nearly incompressible, δn/n ≤ 0.2", f"{compress:.2g}", compress <= 0.2)]
    rows = "".join(f"<tr><td>{name}</td><td>{value}</td><td class='word {'yes' if ok else 'no'}'>{'Yes' if ok else 'No'}</td></tr>"
                   for name, value, ok in checks)
    st.markdown("<table class='lab-place lab-checks'><tr><th>Does the law apply here?</th><th>Value</th><th>Met</th></tr>"
                f"{rows}</table>", unsafe_allow_html=True)
    failed = sum(not ok for *_, ok in checks)
    st.caption("ε cannot be told from zero in this interval. Third-order moments converge slowly: a longer interval, or the "
               "mean over many intervals, is needed." if not clear >= 2 else
               "All conditions are met: ε can be compared with published rates." if not failed else
               "One condition is not met: treat ε as an order of magnitude." if failed == 1 else
               f"{failed} of {len(checks)} conditions are not met: do not use ε as a heating rate for this interval.")


# ============================================================================
# Partial variance of increments
# ============================================================================

def render_pvi_analysis(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    import plotly.graph_objects as go
    from physics import pvi_series, pvi_events, structure_functions
    from plots import lab_style
    vec = {k: v for k, v in _lines(datasets).items() if len(_components(v)) == 3 and not _is_position(v)}
    if not vec:
        st.info("PVI needs a vector dataset (three components)")
        return
    keys = sorted(vec, key=lambda k: (vec[k].attrs.get('label') != 'B', k))
    bar = _bar()
    key = _pick_dataset(bar, keys, "pvi_dataset")
    df = vec[key]
    dt = _cadence(df)
    comps = _components(df)
    max_lag = max(2, min(len(df) // 10, int(round(10.0 / dt)) if dt > 0 else 100))
    _clamp_state(_k("pvi_lag"), 1, max_lag)
    lag = figure_settings.with_limits(bar, f"1 to {max_lag} samples of {dt:.3g} s", _k("pvi_lag"), 150).number_input(
        "Lag τ [samples]", 1, max_lag, 1, key=_k("pvi_lag"))
    threshold = figure_settings.with_limits(bar, "0.5 to 20", _k("pvi_theta"), 140).number_input(
        "Threshold θ", 0.5, 20.0, 3.0, 0.5, key=_k("pvi_theta"))
    avg = bar.segmented_control("Average Over", ["Whole Interval", "Moving Window"], default="Whole Interval",
                                key=_k("pvi_avg"), required=True)
    window = None
    if avg == "Moving Window":
        win_s = _number(bar, "Window", _k("pvi_win"), 50 * dt, max(50 * dt, len(df) * dt),
                        max(50 * dt, len(df) * dt / 10), "s", 130, help="Should span many correlation times (Greco et al. 2018)")
        window = int(win_s / dt)
    grid_t, vals, dt = _on_grid(df, comps)
    pvi, rms = pvi_series(vals, int(lag), window)
    if not len(pvi):
        st.error("Not enough data for this lag")
        return
    t_mid = grid_t[:-lag] + pd.Timedelta(seconds=lag * dt / 2)
    events, n_events = pvi_events(pvi, t_mid.values, threshold, dt)
    unit = df.attrs.get('unit', '')
    label = df.attrs.get('label', 'B')
    plot = _subsample_df(pd.DataFrame({'pvi': pvi}, index=t_mid), subsample_pts)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=plot.index, y=plot['pvi'].to_numpy(), mode='lines', name='PVI',
                               line=dict(color='black', width=1.1), hovertemplate='PVI %{y:.2f}<extra></extra>'))
    for th, c in ((threshold, '#d62728'),) + (((6.0, '#ff7f0e'),) if threshold < 6 else ()):
        fig.add_hline(y=th, line=dict(color=c, dash='dash', width=1.2), annotation_text=f"{th:g}",
                      annotation_position="top left", annotation_font=dict(color=c))
    lab_style(fig, height=430, xtitle="Epoch [UTC]", ytitle=f"PVI ({label}, τ = {lag * dt:.3g} s)",
              title=_interval_title(_probe_of(df, info), f"PVI of {df.attrs.get('instrument', key)}", df.attrs.get('coord', ''), _span(df)))
    fig.update_layout(showlegend=False, hovermode='x')
    _show(fig, "pvi", scope=key, frame=df)
    with _details():
        flat = structure_functions(vals, np.array([int(lag)]), orders=(2,))['K'][0]
        c1, c2 = st.columns(2, gap="large")
        c1.markdown(_table_html([
            ("Maximum PVI", f"{np.nanmax(pvi):.2f}"), (f"Events above θ = {threshold:g}", f"{n_events:,}"),
            (f"Time above θ = {threshold:g}", f"{100 * np.mean(pvi[np.isfinite(pvi)] > threshold):.2f} %"),
            ("Increment flatness K(τ)", f"{flat:.2f}"), ("RMS increment", f"{rms:.3g} {unit}"),
            ("Lag τ", f"{lag} sample{'s' if lag != 1 else ''}, {lag * dt:.4g} s")]), unsafe_allow_html=True)
        c2.caption("An event is a run of consecutive samples above the threshold. For Gaussian vector increments PVI² "
                   "follows χ²₃/3, so PVI > 3 would occur in only about 0.0006 % of samples. K(τ) = ⟨ΔB_i⁴⟩/⟨ΔB_i²⟩², "
                   f"averaged over the components, is 3 for Gaussian increments. {_dataset_line(key, df, info)}")
        if events:
            st.markdown("#### Strongest Events")
            st.dataframe(pd.DataFrame({
                'Peak time (UTC)': pd.to_datetime([e['time'] for e in events]).strftime('%Y-%m-%d %H:%M:%S.%f').str[:-3],
                'Peak PVI': [f"{e['peak']:.2f}" for e in events],
                'Duration above θ [s]': [f"{e['duration']:.3g}" for e in events]}),
                hide_index=True, width="stretch", height=min(36 * (len(events) + 1) + 4, 330))
        with st.expander("Definition", type="compact", key=f"quiet_pvi{_suffix()}"):
            st.markdown(r"""
For a vector field $\mathbf{B}$ sampled at times $t$, with lag $\tau$ (Greco et al. 2008, 2018):

$$\mathrm{PVI}(t,\tau) = \frac{|\Delta\mathbf{B}(t,\tau)|}{\sqrt{\langle|\Delta\mathbf{B}(t,\tau)|^2\rangle}}, \qquad \Delta\mathbf{B}(t,\tau) = \mathbf{B}(t+\tau) - \mathbf{B}(t)$$

The angle brackets average over the whole interval or over a moving window. PVI > 3 marks non-Gaussian structures,
PVI > 6 is typical of current sheets and reconnection sites (Servidio et al. 2011). Each value is placed at the
center of its increment.
""")


# ============================================================================
# Event overview
# ============================================================================

_OVERVIEW_PANELS = ["Magnetic Field B", "Electric Field E", "Density", "Ion Velocity", "Electron Velocity",
                    "Temperature", "Ion Spectrogram", "Electron Spectrogram"]
_OVERVIEW_DEFAULT = ["Magnetic Field B", "Density", "Ion Velocity", "Ion Spectrogram", "Electron Spectrogram"]


def _server_only(info) -> bool:
    """True (after a note) when the loaded data came from an uploaded file."""
    if not info.get('contexts'):
        st.info("This page needs THEMIS data loaded from the server, not an uploaded file.")
    return not info.get('contexts')


def _overview_loader(name: str, probe: str, fast: bool, tr: tuple):
    esa = 'f' if fast else 'r'
    if name == "Magnetic Field B":
        return load_product('fgm', 'fgl' if fast else 'fgs', probe, tr, 'gse')['FGM']
    if name == "Electric Field E":
        return load_product('efi', 'eff' if fast else 'efs', probe, tr, 'gse')['EFI']
    if name in ("Density", "Temperature"):
        out = {}
        for s, who in (('i', 'Ion'), ('e', 'Electron')):
            try:
                out[who] = load_product('esa', esa, probe, tr, 'gse', s)[f"{who} {name.lower()}"]
            except Exception as e:
                out[f"{who} error"] = str(e)
        if not any(who in out for who in ('Ion', 'Electron')):
            raise ValueError("; ".join(out.values()))
        return out
    who = 'Ion' if name.startswith('Ion') else 'Electron'
    d = load_product('esa', esa, probe, tr, 'gse', who[0].lower())
    return d[f"{who} velocity"] if name.endswith('Velocity') else d[f"{who} energy flux"]


def _overview_data(probe: str, fast: bool, trange: tuple, panels: tuple):
    cache = st.session_state.setdefault('overview_cache', {})
    store = cache.setdefault((probe, fast, trange), {})
    while len(cache) > 8:
        cache.pop(next(iter(cache)))
    out, errors = {}, []
    for name in panels:
        if name not in store:
            try:
                store[name] = ('ok', _overview_loader(name, probe, fast, trange))
            except Exception as e:
                store[name] = ('error', str(e))
        status, value = store[name]
        if status == 'ok':
            if isinstance(value, dict):
                errors += [f"{name}, {k[:-6].lower()}s: {v}" for k, v in value.items() if k.endswith(' error')]
                value = {k: v for k, v in value.items() if not k.endswith(' error')}
            out[name] = value
        else:
            errors.append(f"{name}: {value}")
    return out, errors


def render_overview(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from plots import plot_stack, COMPONENT_COLORS
    if _server_only(info):
        return
    bar = _bar()
    info = _pick_context(bar, info, "ov_context")
    trange = tuple(info['trange'])
    probes = list(PROBES)
    probe = bar.selectbox("Probe", probes, index=probes.index(info['probe']),
                         key=_k(f"ov_probe_{info['probe']}_{trange[0]}"), format_func=_probe_choice(trange[0]),
                          help="Any probe, also one that is not loaded", width=230)
    res = bar.segmented_control("Resolution", ["Survey", "Fast Survey"], default="Survey", key=_k("ov_res"),
                               help="Survey: FGM spin fit, EFI spin fit and ESA reduced moments, every spin, the whole "
                                    "orbit. Fast survey: FGM 4/s, EFI 8/s and ESA full-distribution moments, only in "
                                    "each orbit's science zone.") or "Survey"
    panels = st.pills("Panels", _OVERVIEW_PANELS, selection_mode="multi", default=_OVERVIEW_DEFAULT, key=_k("ov_panels"),
                      label_visibility="collapsed")
    if not panels:
        st.caption("Pick at least one panel")
        return
    fast = res == "Fast Survey"
    with st.spinner("Loading the overview panels"), _timed("Overview", st.session_state.get("perf_telemetry", False)):
        data, errors = _overview_data(probe, fast, trange, tuple(p for p in _OVERVIEW_PANELS if p in panels))
    budget = max(3000, subsample_pts // 4)
    out = []

    def line(df, cols, names, colors, ytitle, log=False):
        sub = _subsample_df(df[cols], budget)
        out.append({'kind': 'lines', 'log': log, 'ytitle': ytitle,
                    'traces': [(n, sub.index, sub[c].to_numpy(), col) for c, n, col in zip(cols, names, colors)]})
    first_index = None
    for name in _OVERVIEW_PANELS:
        if name not in panels or name not in data:
            continue
        d = data[name]
        if first_index is None:
            first_index = next(iter(d.values())).index if isinstance(d, dict) else d.index
        if name == "Magnetic Field B":
            line(d, ['Bx', 'By', 'Bz', 'Bt'], ['B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|'], COMPONENT_COLORS[:3] + ['#000000'],
                 "B GSE<br>[nT]")
        elif name == "Electric Field E":
            line(d, ['Ex', 'Ey', 'Ez'], ['E<sub>x</sub>', 'E<sub>y</sub>', 'E<sub>z</sub>'], COMPONENT_COLORS[:3], "E GSE<br>[mV/m]")
        elif name.endswith("Velocity"):
            s = 'i' if name.startswith('Ion') else 'e'
            line(d, ['Vx', 'Vy', 'Vz'], [f"V<sub>{s}{c}</sub>" for c in 'xyz'], COMPONENT_COLORS[:3],
                 f"V<sub>{s}</sub> GSE<br>[km/s]")
        elif name in ("Density", "Temperature"):
            col = 'N' if name == "Density" else 'T'
            sym = 'n' if name == "Density" else 'T'
            traces = []
            for who, s, colr in (('Ion', 'i', '#000000'), ('Electron', 'e', '#d62728')):
                if who in d:
                    sub = _subsample_df(d[who][[col]], budget)
                    traces.append((f"{sym}<sub>{s}</sub>", sub.index, sub[col].to_numpy(), colr))
            out.append({'kind': 'lines', 'traces': traces, 'log': True,
                        'ytitle': "n<br>[cm⁻³]" if name == "Density" else "T<br>[eV]"})
        else:
            who = 'Ion' if name.startswith('Ion') else 'Electron'
            out.append(_spectrogram_panel(who, d))
    for e in errors:
        st.warning(f"Not loaded: {e}")
    if errors and st.button("Try Again", key="ov_again" + _suffix()):
        st.session_state.pop('overview_cache', None)
        st.rerun()
    if not out:
        return
    axis = pd.DataFrame(index=first_index[:0])
    axis.attrs.update(probe=probe, trange=trange)
    _show(plot_stack(out, title=_interval_title(probe.upper(), "Overview", '', _span(pd.DataFrame(index=first_index), trange))), "event_overview",
          scope="/".join([probe, trange[0], res] + [n for n in _OVERVIEW_PANELS if n in data and n in panels]), frame=axis,
          label=f"{_craft(probe, True, trange[0])}, {res.lower()}")
    with _details():
        _notes(f"{_craft(probe)}, FGM {'low rate' if fast else 'spin fit'}, EFI {'fast survey' if fast else 'spin fit'} "
               f"and ESA {'full' if fast else 'reduced'} moments and omnidirectional energy spectra (energy flux, "
               "eV/(cm² s sr eV)), GSE. Panels share the time axis. These products are loaded for the overview only; "
               "load them from the data form to analyze them.")


# ============================================================================
# Solar wind and region
# ============================================================================

ORBIT_PAD_H = 16  # hours of orbit shown either side of the interval


@st.cache_data(show_spinner=False, ttl=3600, max_entries=8)
def _context_inputs(probe: str, trange: tuple):
    """OMNI around the interval and STATE positions (GSE, GSM) of one probe, in R_E."""
    import pandas as pd
    from themis_data import load_omni
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    pad = max(pd.Timedelta(hours=2), t1 - t0)
    omni = load_omni(t0 - pad, t1 + pad)
    wide = (str(t0 - pd.Timedelta(hours=ORBIT_PAD_H)), str(t1 + pd.Timedelta(hours=ORBIT_PAD_H)))
    pos = {c: load_product('state', 'pos', probe, wide, c)['Position'][['X', 'Y', 'Z']] for c in ('gse', 'gsm')}
    return omni, pos['gse'], pos['gsm']


def _upstream_at(omni, index):
    """OMNI interpolated to the given times; short gaps (up to 10 min) are bridged."""
    if omni.empty:
        return omni.reindex(index)
    o = omni.interpolate(method='time', limit=10, limit_area='inside')
    return o.reindex(o.index.union(index)).interpolate(method='time', limit_area='inside').reindex(index)


_REGION_COLORS = {'Solar wind': '#e6a100', 'Magnetosheath': '#2e8b57', 'Magnetosphere': '#3566d6',
                  'Unknown': '#888888'}


def _region_result(probe, trange):
    import pandas as pd
    from physics import classify_region, FAIRFIELD_BS_NOSE
    omni, gse, gsm = _context_inputs(probe, tuple(trange))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    sel = (gse.index >= t0 - pd.Timedelta(seconds=45)) & (gse.index <= t1 + pd.Timedelta(seconds=45))
    g, m = gse[sel], gsm.reindex(gse.index[sel], method='nearest', tolerance=pd.Timedelta(seconds=20))
    if g.empty:
        raise ValueError("no STATE positions in this interval")
    up = _upstream_at(omni, g.index)
    nominal = bool(up[['Pdyn', 'Bz_GSM']].isna().all().any())
    if nominal:
        up['Pdyn'], up['Bz_GSM'], up['BSN_x'] = 2.0, 0.0, np.nan
    for c in ('Pdyn', 'Bz_GSM', 'BSN_x'):
        up[c] = up[c].fillna(up[c].median())
    nose = np.hypot(np.hypot(up['BSN_x'], up['BSN_y'].fillna(0)), up['BSN_z'].fillna(0)).to_numpy()
    if nominal or not np.isfinite(nose).any():
        nose = np.full(len(up), FAIRFIELD_BS_NOSE)
    res = classify_region(g.to_numpy(), m.to_numpy(), up['Pdyn'].to_numpy(), up['Bz_GSM'].to_numpy(), nose)
    return dict(omni=omni, gse=gse, gsm=gsm, times=g.index, up=up, nose=nose, nominal=nominal, **res)


def _pd_mode(values) -> str:
    vals, counts = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return str(vals[np.argmax(counts)]) if len(vals) else ''


def region_label(info) -> str:
    """Short region label of the loaded interval if computed already this session, else ''."""
    res = st.session_state.get('region_cache', {}).get((info.get('probe'), tuple(info.get('trange') or ())))
    if not res:
        return ''
    near = _pd_mode(res['near'])
    return _pd_mode(res['region']) + (f", near the {near}" if near else '')


@st.cache_resource(show_spinner=False)
def _earth_image() -> str:
    """assets/earth.png mirrored so the day side faces left (+X on a reversed axis), as a data URI."""
    import base64
    import io
    from pathlib import Path
    from PIL import Image, ImageOps
    path = Path(__file__).parent / 'assets' / 'earth.png'
    if not path.exists():
        return ''
    im = ImageOps.mirror(Image.open(path).convert('RGBA')).resize((160, 160), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _omni_rows(up):
    """Medians of the upstream solar wind: [(name, value, unit)]."""
    med = up.median(numeric_only=True)

    def f(key, fmt):
        v = med.get(key, np.nan)
        return format(v, fmt).replace('-', '−') if np.isfinite(v) else "–"
    cone = np.degrees(np.arccos(np.clip(abs(med.get('Bx', np.nan)) / med.get('B', np.nan), 0, 1)))
    return [("Field |B|", f('B', '.1f'), "nT"), ("B<sub>y</sub> GSM", f('By_GSM', '.1f'), "nT"),
            ("B<sub>z</sub> GSM", f('Bz_GSM', '.1f'), "nT"),
            ("Cone angle", f"{cone:.0f}" if np.isfinite(cone) else "–", "°"), ("Speed", f('V', '.0f'), "km/s"),
            ("Density", f('n', '.1f'), "cm⁻³"), ("Dynamic pressure", f('Pdyn', '.2f'), "nPa"),
            ("Proton β", f('beta', '.2g'), ""), ("Alfvén Mach number", f('M_A', '.1f'), ""),
            ("Magnetosonic Mach number", f('M_ms', '.1f'), ""), ("SYM-H", f('SYM_H', '.0f'), "nT")]


_PLACE_VIEWS = ["Location", "Upstream Solar Wind", "Model Magnetic Field"]


def render_context_page(datasets: dict, info: dict, subsample_pts: int):
    """Where the probes were, the solar wind upstream of the Earth, and the measured field against a model.
    One view at a time; all probes loaded for the interval are shown together."""
    _head(PAGE_TITLES['render_context_page'])
    if _server_only(info):
        return
    S = st.session_state
    contexts = info['contexts']
    spans = list(dict.fromkeys(tuple(t) for _, t in contexts))
    bar = _bar()
    view = bar.segmented_control("View", _PLACE_VIEWS, default=_PLACE_VIEWS[0], key=_k("ctx_view"), required=True,
                                 label_visibility="collapsed")
    trange = spans[0]
    if len(spans) > 1:
        if S.get(_k("ctx_span")) not in spans:
            S.pop(_k("ctx_span"), None)
        trange = bar.selectbox("Interval", spans, key=_k("ctx_span"), format_func=_when, width=330,
                               label_visibility="collapsed")
    probes = [p for p, t in contexts if tuple(t) == trange]
    cache, fresh, results = S.setdefault('region_cache', {}), False, {}
    for p in probes:
        if (p, trange) not in cache:
            try:
                with st.spinner(f"Loading OMNI solar wind and the position of {_craft(p)}"):
                    cache[(p, trange)] = _region_result(p, trange)
                fresh = True
            except Exception as e:
                st.warning(f"{_craft(p)}: {e}")
                continue
        results[p] = cache[(p, trange)]
    if not results:
        return
    if fresh:
        st.rerun()  # the sidebar was drawn before this page: redraw it with the region
    if next(iter(results.values())).get('nominal'):
        st.warning("OMNI has no solar wind data for this interval yet (it is published one to two months behind). "
                   "The region uses average conditions, P_dyn 2 nPa and B_z 0, so treat it as a rough guide; the "
                   "model field is not computed.")
        if view != "Location":
            return
    if view == "Location":
        _render_location(results, trange)
    elif view == "Upstream Solar Wind":
        _render_omni(next(iter(results.values())), trange)
    else:
        probe = next(iter(results))
        if len(results) > 1:
            probe = bar.segmented_control("Probe", list(results), default=probe, key=_k(f"ctx_probe_{''.join(results)}"),
                                          format_func=_craft, required=True, label_visibility="collapsed")
        _render_t96({k: df for k, df in datasets.items() if df.attrs.get('probe') == probe
                     and tuple(df.attrs.get('trange') or ()) == trange}, results[probe], probe, trange)


def _location_table(results: dict) -> str:
    """One column per probe."""
    columns = {}
    for p, res in results.items():
        pos = res['gse'].reindex(res['times']).to_numpy()
        g = res['gsm'].reindex(res['times'])
        mlt = (12 + np.degrees(np.arctan2(np.nanmedian(g['Y']), np.nanmedian(g['X']))) / 15) % 24
        names, counts = np.unique(res['region'].astype(str), return_counts=True)
        region = names[np.argmax(counts)]
        if len(names) > 1:
            region += f"<br><small>{100 * counts.max() / counts.sum():.0f} % of the time</small>"
        if near := _pd_mode(res['near']):
            region += f"<br><small>near the {near}</small>"
        d_mp, d_bs = float(np.nanmedian(res['d_mp'])), float(np.nanmedian(res['d_bs']))
        num = lambda v: f"{v:.1f}".replace('-', '−') if np.isfinite(v) else "–"
        columns[p] = [region] + [num(np.nanmedian(pos[:, i])) for i in range(3)] + [
            num(float(np.nanmedian(res['r']))), num(mlt), num(d_mp), num(d_bs)]
    r_e = "<small>R<sub>E</sub></small>"
    rows = ["Region", f"X GSE {r_e}", f"Y GSE {r_e}", f"Z GSE {r_e}", f"Distance to Earth {r_e}",
            "Local time <small>h MLT</small>", f"To the magnetopause {r_e}", f"To the bow shock {r_e}"]
    head = "".join(f"<th>{_craft(p)}</th>" for p in columns)
    body = "".join(f"<tr><td>{name}</td>" + "".join(f"<td{' class=word' if i == 0 else ''}>{c[i]}</td>" for c in columns.values())
                   + "</tr>" for i, name in enumerate(rows))
    return f"<table class='lab-place'><tr><th></th>{head}</tr>{body}</table>"


def _render_location(results: dict, trange: tuple):
    """Orbits against the model boundaries, square, with the positions beside them."""
    import pandas as pd
    import plotly.graph_objects as go
    from plots import lab_style, auto_legend
    from physics import shue_magnetopause, fairfield_bow_shock
    first = next(iter(results.values()))
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    pdyn, bz = (float(np.nanmedian(first['up'][c])) for c in ('Pdyn', 'Bz_GSM'))
    nose = float(np.nanmedian(first['nose']))
    left, right = st.columns([5, 4], gap="large")
    with left:
        plane = st.segmented_control("Plane", ["X–Y", "X–Z"], default="X–Y", key=_k("ctx_plane"), required=True,
                                     label_visibility="collapsed")
    c = plane[-1]
    phi = np.linspace(-np.radians(150), np.radians(150), 600)
    fig = go.Figure()
    for r, name, color in ((shue_magnetopause(np.abs(phi), pdyn, bz), "Magnetopause", 'Magnetosphere'),
                           (fairfield_bow_shock(phi, nose), "Bow shock", 'Solar wind')):
        fig.add_trace(go.Scatter(x=r * np.cos(phi), y=r * np.sin(phi), mode='lines', name=name,
                                 line=dict(color=_REGION_COLORS[color], width=1.8)))
    many = len(results) > 1
    far = []
    for p, res in results.items():
        track = res['gse']
        color = _PROBE_COLORS[p] if many else '#d62728'
        now = track[(track.index >= t0) & (track.index <= t1)]
        now = now if len(now) else track.reindex(res['times'])
        fig.add_trace(go.Scatter(x=track['X'], y=track[c], mode='lines', name=f"{_craft(p)}, ±{ORBIT_PAD_H} h",
                                 line=dict(color=color, width=1), opacity=0.7, showlegend=False))
        fig.add_trace(go.Scatter(x=now['X'], y=now[c], mode='lines', name=_craft(p), line=dict(color=color, width=4)))
        mid = now.iloc[[len(now) // 2]]
        fig.add_trace(go.Scatter(x=mid['X'], y=mid[c], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker=dict(size=9, color=color, line=dict(color='white', width=1.5))))
        far.append(track[['X', c]].agg(['min', 'max']))
    if earth := _earth_image():
        fig.add_layout_image(source=earth, xref='x', yref='y', x=0, y=0, sizex=2, sizey=2, xanchor='center',
                             yanchor='middle', sizing='stretch', layer='above')
    x_hi = max([nose + 4] + [float(b.loc['max', 'X']) + 3 for b in far])
    x_lo = min([-20.0] + [float(b.loc['min', 'X']) - 3 for b in far])
    y_max = max([20.0] + [float(b[c].abs().max()) + 3 for b in far])
    side = max(x_hi - x_lo, 2 * y_max)               # a square with equal scales on both axes
    lab_style(fig, height=580, xtitle="X GSE [R<sub>E</sub>]", ytitle=f"{c} GSE [R<sub>E</sub>]",
              title=_interval_title('' if many else next(iter(results)), '', '', [t0, t1]))
    fig.update_xaxes(range=[x_hi, x_hi - side], scaleanchor='y', scaleratio=1, constrain='domain')
    fig.update_yaxes(range=[-side / 2, side / 2], constrain='domain')
    fig.update_layout(width=570, margin=dict(l=70, r=20, t=50, b=56), title_font_size=16)
    with left:
        _show(auto_legend(fig, width=570), "orbit", scope=f"{trange[0]}/{plane}")
    with right:
        st.markdown(_location_table(results), unsafe_allow_html=True)
        st.caption("Medians over the interval. Distances to the boundaries are the shortest ones; positive is outside "
                   "the magnetopause and upstream of the bow shock.")
        if len(first['times']) > 2:
            figd = go.Figure()
            for p, res in results.items():
                for col, name, color, dash in (('d_mp', "To the magnetopause", 'Magnetosphere', 'solid'),
                                               ('d_bs', "To the bow shock", 'Solar wind', 'dash' if many else 'solid')):
                    if np.isfinite(res[col]).any():
                        figd.add_trace(go.Scatter(
                            x=res['times'], y=res[col], mode='lines', name=name, showlegend=not many,
                            line=dict(color=_PROBE_COLORS[p] if many else _REGION_COLORS[color], dash=dash, width=1.8),
                            hovertemplate=f"{_craft(p)}: %{{y:.1f}} R<sub>E</sub><extra></extra>"))
            if many:            # the colors are those of the orbits; the legend tells the two boundaries apart
                for name, dash in (("To the magnetopause", 'solid'), ("To the bow shock", 'dash')):
                    figd.add_trace(go.Scatter(x=first['times'][:1], y=[None], mode='lines', name=name,
                                              line=dict(color='black', dash=dash, width=1.8)))
            figd.add_hline(y=0, line=dict(color='black', width=1))
            lab_style(figd, height=290, xtitle="Epoch [UTC]", ytitle="Distance [R<sub>E</sub>]")
            figd.update_layout(margin=dict(t=36), legend=dict(orientation='h', x=1, y=1.01, xanchor='right', yanchor='bottom',
                                                              font=dict(size=12)))
            _show(figd, "boundary_distance", scope=trange[0])
    _notes(f"The region follows from the model boundaries for the upstream solar wind, P_dyn {pdyn:.2f} nPa and B_z "
           f"{bz:.1f} nT (GSM): the Shue et al. (1998) magnetopause, and the Fairfield (1971) average bow shock scaled so "
           "that its nose matches the OMNI bow shock nose (Farris and Russell 1994 standoff distance). Both are "
           "rotationally symmetric about the X axis and drawn in the plane through the Earth, so a probe far from that "
           "plane can look closer to a boundary than it is; the distances are computed in three dimensions. Near means "
           "within the scatter of the model, about 1 R_E for the magnetopause and 1.5 R_E for the bow shock. In the distant "
           "tail, as ARTEMIS sees it, the models are extrapolated: check the region in the data. The thick part of an "
           f"orbit is the loaded interval, the thin line {ORBIT_PAD_H} h before and after it.")


def _render_omni(res, trange):
    """The solar wind around the interval, with its medians beside it."""
    import pandas as pd
    from plots import plot_stack
    o = res['omni']
    t0, t1 = pd.Timestamp(trange[0]), pd.Timestamp(trange[1])
    panels = [("B [nT]", [('B', '|B|', 'black'), ('By_GSM', 'B<sub>y</sub> GSM', '#2ca02c'),
                          ('Bz_GSM', 'B<sub>z</sub> GSM', '#d62728')]),
              ("V [km/s]", [('V', 'V', 'black')]),
              ("n [cm⁻³]", [('n', 'n', 'black')]),
              ("P<sub>dyn</sub> [nPa]", [('Pdyn', 'P<sub>dyn</sub>', 'black')]),
              ("Mach", [('M_A', 'M<sub>A</sub>', 'black'), ('M_ms', 'M<sub>ms</sub>', '#d62728')]),
              ("SYM-H [nT]", [('SYM_H', 'SYM-H', 'black')])]
    fig = plot_stack([dict(kind='lines', ytitle=ytitle, traces=[(name, o.index, o[col].to_numpy(), color)
                                                                for col, name, color in series if col in o])
                      for ytitle, series in panels], title=f"Upstream solar wind, {t0:%d %B %Y}", panel_height=98)
    for i in range(len(panels)):
        fig.add_vrect(x0=t0, x1=t1, fillcolor='#3566d6', opacity=0.18, line_width=0, row=i + 1, col=1)
        fig.update_yaxes(nticks=4, row=i + 1, col=1)
    left, right = st.columns([5, 2], gap="large")
    with left:
        _show(fig, "solar_wind_omni", scope=trange[0])
    with right:
        rows = "".join(f"<tr><td>{a}</td><td>{b} <span>{u}</span></td></tr>" for a, b, u in _omni_rows(res['up']))
        st.markdown(f"<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Medians over the interval</td></tr>"
                    f"{rows}</table>", unsafe_allow_html=True)
    _notes("1-min OMNI data, time-shifted to the bow shock nose (King and Papitashvili 2005). The shaded band is the "
           "loaded interval. The cone angle is between the IMF and the Sun-Earth line; below about 45° the subsolar "
           "shock is quasi-parallel and a foreshock forms upstream of it.")


def _render_t96(datasets, res, probe, trange):
    """The measured field against IGRF and Tsyganenko T96 at the position of the probe."""
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from plots import lab_style
    from physics import T96_VALID
    times = res['times']
    if len(times) > 400:
        times = times[np.linspace(0, len(times) - 1, 400).astype(int)]
    gsm = res['gsm'].reindex(times, method='nearest', tolerance=pd.Timedelta(seconds=40)).to_numpy()
    upt = res['up'].reindex(times)
    try:
        model = _t96_cached(times.values, gsm, upt['Pdyn'].to_numpy(), upt['SYM_H'].to_numpy(),
                            upt['By_GSM'].to_numpy(), upt['Bz_GSM'].to_numpy())
    except ImportError:
        st.info("The geopack package is not installed, so the model field is not available.")
        return
    reg = _pd_mode(res['region'])
    if reg != 'Magnetosphere':
        st.info(f"{_craft(probe)} is in the {reg.lower()}. T96 describes the field inside the magnetopause only, so "
                "this comparison is not meaningful here.")
    elif float(np.nanmedian(res['r'])) > 40:
        st.info("T96 is fitted to data inside about 40 R_E; at lunar distance it is an extrapolation.")
    med = upt.median(numeric_only=True)
    labels = {'Pdyn': 'P_dyn', 'SYM_H': 'SYM-H', 'By_GSM': 'B_y', 'Bz_GSM': 'B_z'}
    out = [f"{labels[k]} {med[k]:.3g} (fitted {lo:g} to {hi:g})" for k, (lo, hi) in T96_VALID.items()
           if np.isfinite(med.get(k, np.nan)) and not (lo <= med[k] <= hi)]
    if out:
        st.warning("Upstream conditions outside the T96 fitting range: " + "; ".join(out) + ".")
    fgm = next((df for df in datasets.values() if df.attrs.get('instrument') == 'FGM'
                and {'Bx', 'By', 'Bz'} <= set(df.columns)), None)
    coord = (fgm.attrs.get('coord') or '').lower() if fgm is not None else 'gsm'
    if coord not in ('gse', 'gsm'):
        st.info(f"FGM is loaded in {coord.upper()}; load it in GSE or GSM to compare with the model.")
        coord, fgm = 'gsm', None
    b_mod = model[coord]
    obs = None
    if fgm is not None:
        o = fgm[['Bx', 'By', 'Bz']].resample('30s').mean()
        obs = o.reindex(o.index.union(times)).interpolate(method='time', limit_area='inside').reindex(times).to_numpy()
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.015)
    for i, name in enumerate(('B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|')):
        size = lambda a: a[:, i] if i < 3 else np.linalg.norm(a, axis=1)
        if obs is not None:
            fig.add_trace(go.Scatter(x=times, y=size(obs), mode='lines', name='FGM, 30 s means', showlegend=i == 0,
                                     line=dict(color='black', width=1.5), legendgroup='obs'), row=i + 1, col=1)
        fig.add_trace(go.Scatter(x=times, y=size(b_mod), mode='lines', name='IGRF + T96', showlegend=i == 0,
                                 line=dict(color='#d62728', width=1.5, dash='dash'), legendgroup='mod'), row=i + 1, col=1)
        fig.update_yaxes(title_text=f"{name} [nT]", row=i + 1, col=1)
    lab_style(fig, height=600, title=_interval_title(probe, '', coord.upper(), [pd.Timestamp(t) for t in trange]))
    for i, name in enumerate(('B<sub>x</sub>', 'B<sub>y</sub>', 'B<sub>z</sub>', '|B|')):
        fig.update_yaxes(title_text=f"{name} [nT]", title_font=dict(size=13), tickfont_size=11, nticks=5, row=i + 1, col=1)
    fig.update_layout(legend=dict(orientation='h', y=1.005, x=1, xanchor='right', yanchor='bottom'), margin=dict(t=56),
                      title_font_size=16)
    fig.update_xaxes(title_text="Epoch [UTC]", row=4, col=1)
    left, right = st.columns([5, 2], gap="large")
    with left:
        _show(fig, "field_model_t96", scope=f"{probe}/{trange[0]}")
    with right:
        if obs is not None:
            d = obs - b_mod
            num = lambda v: f"{np.nanmedian(v):.1f}".replace('-', '−')
            rows = [(f"ΔB<sub>{c}</sub>", num(d[:, i]), "nT") for i, c in enumerate('xyz')]
            rows += [("|ΔB|", num(np.linalg.norm(d, axis=1)), "nT"), ("Dipole tilt", num(model['tilt']), "°")]
            st.markdown("<table class='lab-stats lab-units'><tr class='grp'><td colspan='2'>Median, measured minus model</td>"
                        "</tr>" + "".join(f"<tr><td>{a}</td><td>{b} <span>{u}</span></td></tr>" for a, b, u in rows)
                        + "</table>", unsafe_allow_html=True)
        else:
            st.caption(f"Load FGM of {_craft(probe)} to compare the model with the measured field.")
    _notes("IGRF internal field plus the T96 external field (Tsyganenko 1995; Tsyganenko and Stern 1996), driven "
           "by the OMNI dynamic pressure, B_y and B_z (GSM) and SYM-H in place of Dst, computed with the geopack "
           "package at the STATE positions (1 min).")


@st.cache_data(show_spinner="Computing the T96 model field", ttl=3600, max_entries=8)
def _t96_cached(times, gsm, pdyn, symh, by, bz):
    from physics import tsyganenko_t96
    return tsyganenko_t96(times, gsm, pdyn, symh, by, bz)


# ============================================================================
# Pages and entry point
# ============================================================================

PAGE_TITLES = {
    'render_overview': "Event Overview",
    'render_time_series_analysis': "Time Series",
    'render_summary_analysis': "Data Quality and Statistics",
    'render_plasma_page': "Plasma Parameters",
    'render_context_page': "Location and Solar Wind",
    'render_psd_analysis': "Power Spectral Density (PSD)",
    'render_wavelet_analysis': "Wavelet Spectrogram",
    'render_pdf_analysis': "PDF and Moments",
    'render_sf_analysis': "Structure Functions",
    'render_phase_analysis': "Phase Coherence",
    'render_cascade_analysis': "Energy Cascade Rate",
    'render_pvi_analysis': "Partial Variance of Increments (PVI)",
}

SIDEBAR_TITLES = {'render_pvi_analysis': "Partial Var of Increments (PVI)"}       # shorter than on the page

# Form choices to keep while another page is shown (Streamlit drops the state of undrawn widgets)
_FORM_KEYS = {"probes", "coord", "inst_key", "esa_species", "start_date", "end_date", "start_time", "end_time",
              "start_mode", "perf_telemetry", "orb_plane", "orb_coord", "orb_probes", "orb_start_date",
              "orb_start_time", "orb_end_date", "orb_end_time", "include_current", "palette"}


# Pages that can show several plots one under another. True: the page works on a probe and interval, so a
# second plot needs a second probe or interval
_REPEATABLE = {'render_overview': False, 'render_plasma_page': True,
               'render_psd_analysis': False, 'render_wavelet_analysis': False, 'render_pdf_analysis': False,
               'render_sf_analysis': False, 'render_phase_analysis': False, 'render_cascade_analysis': True,
               'render_pvi_analysis': False}
MAX_PLOTS = 8


def _setting_names(page: str) -> list:
    """Widgets of a page that hold settings, not the choice of what is plotted."""
    return [n for n in st.session_state.get('_names_of', {}).get(page, ())
            if not n.endswith(('_dataset', '_context', '_col')) and not n.startswith(('axis_', 'ov_probe'))]


def _copy_settings(page: str, source: int, targets: list):
    S = st.session_state
    key = lambda name, number: f"{name}~{number}" if number else name
    for name in _setting_names(page):
        if key(name, source) in S:
            for t in targets:
                S[key(name, t)] = S[key(name, source)]
                S['_page_keys'].add(key(name, t))


def _add_plot(page: str):
    """A new plot at the end, with the settings of the last one."""
    S = st.session_state
    plots = S[f"plots_{page}"]
    S['plot_count'] = S.get('plot_count', 0) + 1       # numbers are never used twice, on any page
    _copy_settings(page, plots[-1], [S['plot_count']])
    plots.append(S['plot_count'])
    S[f"sel_{page}"] = S['plot_count']


def _remove_plot(page: str, number: int):
    """Remove a plot and forget its choices. The plot before it is shown next."""
    S = st.session_state
    plots = S[f"plots_{page}"]
    place = plots.index(number)
    S[f"plots_{page}"] = plots = [n for n in plots if n != number] or [0]
    for k in [k for k in S.get('_page_keys', set()) if k.endswith(f"~{number}")]:
        S['_page_keys'].discard(k)
        S.pop(k, None)
    S[f"sel_{page}"] = plots[max(0, place - 1)]


def _jump(page: str):
    """The user chose a plot: the page moves to it once it is drawn."""
    st.session_state['_jump'] = st.session_state.get(f"sel_{page}")


# Pages with the tables beside the figure: widths of the two columns
_BESIDE = {'render_pdf_analysis': [2, 1]}


def _render_repeated(fn, data, info, points):
    """A page with one plot, or several one under another.

    A bar at the top, which stays in view, chooses a plot. The controls of that plot follow, then the plots
    of the page as a single figure, then the tables and notes of the chosen plot."""
    global _PLOT, _POSITION, _STAGE
    page, S = fn.__name__, st.session_state
    plots = S.setdefault(f"plots_{page}", [0])
    if _REPEATABLE[page] and len(plots) > 1 and len(info.get('contexts') or []) < 2:
        plots[:] = plots[:1]         # the other probes or intervals are no longer loaded
    n, sel = len(plots), f"sel_{page}"
    if S.get(sel) not in plots:
        S[sel] = plots[0]
    chosen = S[sel]
    top = st.container(key="plot_bar", gap=None)          # stays in view when there are several plots
    with top:
        adder = _head(PAGE_TITLES[page])
    if n > 1:
        bar = top.container(horizontal=True, gap="small", vertical_alignment="center", key="plot_tabs")
        bar.segmented_control("Plot", plots, key=sel, required=True, label_visibility="collapsed", on_change=_jump,
                              args=(page,), format_func=lambda m: f"Plot {plots.index(m) + 1}")
        bar.button("Remove This Plot", key=f"rm_{page}", on_click=_remove_plot, args=(page, chosen),
                   icon=":material/close:", type="tertiary")
        bar.button("Copy Settings to All Plots", key=f"same_{page}", on_click=_copy_settings,
                   icon=":material/content_copy:", type="tertiary",
                   args=(page, chosen, [m for m in plots if m != chosen]),
                   help="Everything except the dataset and variable")
        st.html("<style>" + ",".join(f'[data-testid="stLayoutWrapper"]:has(> .st-key-{part}_{m})' for part in ("pc", "pd", "pu")
                                        for m in plots if m != chosen)
                + "{display:none}</style>")
    # Every plot runs on every pass, so that its settings are kept; only those of the chosen one are visible
    controls = {m: st.container(key=f"pc_{m}") for m in plots}
    if page == 'render_psd_analysis':
        from plots import PSD_WIDTH
        middle, side = _beside(PSD_WIDTH, "psd")
    elif page in _BESIDE:
        middle, side = st.columns(_BESIDE[page], gap="medium")
    else:
        middle, side = st.container(), st.container()
    body = middle.container()
    details = {m: side.container(key=f"pd_{m}") for m in plots}
    under = {m: st.container(key=f"pu_{m}") for m in plots}
    _STAGE = _Stage(page, body, details, under)
    try:
        for _POSITION, _PLOT in enumerate(plots):
            if n > 1:
                details[_PLOT].caption(f"PLOT {_POSITION + 1}")
            with controls[_PLOT]:
                fn(data, info, points)
        _PLOT = _POSITION = 0
        jump = S.pop('_jump', None)
        _STAGE.draw(plots.index(jump) if jump in plots else None)
        drawn = bool(_STAGE.figures)
    finally:
        _PLOT, _POSITION, _STAGE = 0, 0, None
    if not drawn and n == 1 and not (_REPEATABLE[page] and info.get('contexts')):
        return                      # nothing to compare with
    alone = _REPEATABLE[page] and len(info.get('contexts') or []) < 2
    adder.button("Add Plot to This Figure", key=f"add_{page}", on_click=_add_plot, args=(page,), icon=":material/add:",
                 disabled=n >= MAX_PLOTS or alone,
                 help="Load a second probe or interval to compare it here" if alone else
                 f"At most {MAX_PLOTS} plots" if n >= MAX_PLOTS else
                 "One more plot in the same figure, under the others, with its own dataset, variable and settings")


def _analysis_page(fn):
    def run():
        data = st.session_state.get('data') or {}
        if not st.session_state.get('data_loaded') or not data:
            _head(PAGE_TITLES[fn.__name__])
            st.info("No data loaded yet. Choose a probe, instruments and an interval first.")
            if st.button("Go to Load Data", type="primary"):
                _go('load')
            return
        info, points = st.session_state.get('download_info', {}), DRAWN_POINTS
        if fn.__name__ in _REPEATABLE:
            _render_repeated(fn, data, info, points)
        else:
            fn(data, info, points)
    run.__name__ = f"page_{fn.__name__}"
    return run


def main():
    apply_custom_css()
    for k, v in (('data', None), ('data_loaded', False), ('download_info', {})):
        st.session_state.setdefault(k, v)
    keep = _FORM_KEYS | st.session_state.get('_page_keys', set())
    for k in list(st.session_state.keys()):
        if k in keep or k.startswith(("rate_", figure_settings.PREFIX, figure_settings.TIME_PREFIX,
                                         figure_settings.OPEN_PREFIX)):
            st.session_state[k] = st.session_state[k]

    def page(key, fn, path):
        PAGES[key] = st.Page(_analysis_page(fn), title=SIDEBAR_TITLES.get(fn.__name__, PAGE_TITLES[fn.__name__]),
                             url_path=path)
        return PAGES[key]
    PAGES['load'] = st.Page(render_data_loader, title="Load Data", url_path="load", default=True)
    nav = st.navigation({
        "Data": [PAGES['load']],
        "Interval": [page('overview', render_overview, 'overview'),
                     page('ts', render_time_series_analysis, 'time-series'),
                     page('summary', render_summary_analysis, 'summary')],
        "Plasma Environment": [page('context', render_context_page, 'solar-wind'),
                               page('plasma', render_plasma_page, 'plasma')],
        "Spectra": [page('psd', render_psd_analysis, 'psd'), page('wavelet', render_wavelet_analysis, 'wavelet')],
        "Intermittency and Cascade": [
            page('pdf', render_pdf_analysis, 'pdf'), page('sf', render_sf_analysis, 'structure-functions'),
            page('pvi', render_pvi_analysis, 'pvi'), page('phase', render_phase_analysis, 'phase-coherence'),
            page('cascade', render_cascade_analysis, 'cascade-rate')],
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
