"""
Load a request into the session, from the form or from a link.
"""

import numpy as np
import streamlit as st

import figure_settings
from errors import LOAD_ERRORS, DataError, explained, NoData, problem_text
from session.products import load_product
from session.request import (TIME_FORMAT, common_value, interval_text, item_label, request_from_link,
                             request_problems, share_params)
from session.timing import timed
from themis_data import INSTRUMENTS, MISSION_START, craft, rate_label


def open_link():
    """Load the request in the address once per session, when nothing is loaded yet."""
    if st.session_state.get('data_loaded') or st.session_state.get('link_tried'):
        return
    st.session_state['link_tried'] = True
    try:
        req = request_from_link()
    except DataError as e:
        st.session_state['link_error'] = problem_text("The link could not be opened", e)
        return
    if not req:
        return
    with st.spinner("Loading the linked interval"):
        errors = run_load(req)
    if st.session_state.get('request') != req:
        st.session_state['link_error'] = problem_text("The linked interval was not loaded", errors)
    else:
        _set_form(req)


def sync_link():
    """Keep the address in step with the loaded request, so it can be copied and shared."""
    want = share_params()
    if not want:
        if st.session_state.get('data_loaded') and 'p' in st.query_params:
            st.query_params.clear()     # an uploaded file has no link: drop that of the data before it
        return
    have = {k: (st.query_params.get_all(k) if k == 'p' else st.query_params.get(k)) for k in st.query_params.keys()}
    if have != want:
        st.query_params.from_dict(want)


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
        when = {t: interval_text(t) for t in tranges}
    out, used = [], set()
    for it, loaded in results:
        names = {}
        for k in loaded:
            same = [i for i, l in results if k in l]
            tags = []
            if not common_value(items, 'probe'):
                tags.append(craft(it['probe']))
            if not common_value(same, 'rate'):
                tags.append(rate_label(it['inst'], it['rate']).split(',')[0].lower())
            if not common_value(same, 'coord') and loaded[k].attrs.get('kind') == 'vector':
                tags.append(it['coord'].upper())
            if len(tranges) > 1:
                tags.append(when[tuple(it['trange'])])
            name = f"{k} ({', '.join(tags)})" if tags else k
            if name not in used:         # the same quantity again, from an overlapping choice of species
                used.add(name)
                names[k] = name
        out.append(names)
    return out


def run_load(req: dict, keep_settings: bool = False) -> list:
    """Load every product of a request into the session. Returns the errors, as DataErrors."""
    results, errors = [], []
    items = req['items']
    if problems := request_problems(items):
        return problems
    bar = st.progress(0.0, text="Loading") if len(items) > 1 else None
    with timed("Download", st.session_state.get("perf_telemetry", False)):
        for n, it in enumerate(items):
            if bar:
                bar.progress(n / len(items), text=f"Loading {item_label(it)}")
            label = item_label(it, when=not common_value(items, 'trange'))
            try:
                loaded = load_product(it['inst'], it['rate'], it['probe'], tuple(it['trange']), it['coord'],
                                      it['species'] or 'i')
            except LOAD_ERRORS as e:
                errors.append(explained(e, label))
                continue
            for k in [k for k, df in loaded.items() if not np.isfinite(df.to_numpy(dtype=np.float64)).any()]:
                errors.append(NoData(f"{label}: {k.lower()} has no valid values in this interval"))
                loaded = {name: df for name, df in loaded.items() if name != k}
            if loaded:
                results.append((it, loaded))
    if bar:
        bar.empty()
    if not results:
        return errors or [NoData("no data in this interval")]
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
    forget_page_settings(time_only=keep_settings)
    return errors


def forget_page_settings(time_only: bool = False):
    """New data: drop the limits on time axes, and unless the same products were only moved in time
    also the choices made on the analysis pages, whose defaults follow the data."""
    figure_settings.clear(time_only)
    if not time_only:
        for k in st.session_state.pop('_page_keys', set()):
            st.session_state.pop(k, None)
        for k in [k for k in st.session_state.keys() if str(k).startswith('plots_')]:
            del st.session_state[k]


def shift_request(direction: int):
    """Load the same products for the window just before (-1) or after (+1), each by its own length."""
    from datetime import date, datetime
    req = st.session_state.get('request')
    if not req or not req.get('items'):
        return
    items = []
    for it in req['items']:
        t0, t1 = (datetime.strptime(t, TIME_FORMAT) for t in it['trange'])
        d = (t1 - t0) * direction
        if (t0 + d).date() < MISSION_START or (t1 + d).date() > date.today():
            st.session_state['sidebar_error'] = [
                DataError(f"it would start before the THEMIS data begin, {MISSION_START}", "This is the first interval of this length.")
                if direction < 0 else DataError("it would end after today", "This is the last interval of this length so far.")]
            return
        items.append(dict(it, trange=[(t0 + d).strftime(TIME_FORMAT), (t1 + d).strftime(TIME_FORMAT)]))
    new = {'items': items}
    errors = run_load(new, keep_settings=True)
    if st.session_state.get('request') != new:
        st.session_state['sidebar_error'] = errors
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
    a, b = (datetime.strptime(t, TIME_FORMAT) for t in it['trange'])
    S["start_date"], S["start_time"], S["end_date"], S["end_time"] = a.date(), a.time(), b.date(), b.time()
    S["probes"], S["coord"], S["inst_key"] = [it['probe']], it['coord'], it['inst']
    S[f"rate_{it['inst']}"] = it['rate']
    if INSTRUMENTS[it['inst']].species:
        S["esa_species"] = it['species']
