"""
The form that loads THEMIS and ARTEMIS data.
"""

import streamlit as st

from session.loading import run_load
from session.products import days_of
from session.request import TIME_FORMAT, go_to, item_label, request_item, request_problems
from themis_data import COORDS, INSTRUMENTS, PROBES, SPECIES, probe_choice, rate_label
from ui.availability import rate_kind, render_availability
from ui.form_parts import step_heading, time_range_inputs
from ui.messages import show_problem
from ui.text import duration_text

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
            a, b = datetime.strptime(t0, TIME_FORMAT), datetime.strptime(t1, TIME_FORMAT)
            st.session_state["probes"] = [probe]
            st.session_state["start_date"], st.session_state["start_time"] = a.date(), a.time()
            st.session_state["end_date"], st.session_state["end_time"] = b.date(), b.time()
    st.session_state["example_event"] = None


def _add_items(items: list):
    listed = st.session_state.setdefault("load_list", [])
    listed.extend(it for it in items if it not in listed)


def _remove_item(i: int):
    listed = st.session_state.get("load_list", [])
    if 0 <= i < len(listed):
        listed.pop(i)


def render_themis_form():
    """Three steps for one choice of data. Choices go into the load list, each with its own probes,
    product, coordinates and time range."""
    from themis_data import cached_days
    step_heading(1, "Instrument and Probes")
    c_inst, c_probe = st.columns(2)
    inst_key = c_inst.selectbox("Instrument", list(INSTRUMENTS), key="inst_key",
                                format_func=lambda k: f"{INSTRUMENTS[k].name} ({INSTRUMENTS[k].short})")
    probes = c_probe.multiselect("Probes", list(PROBES), key="probes",
                                 format_func=probe_choice(st.session_state["start_date"]),
                                 placeholder="Choose one or more",
                                 help="Choose several to compare them. A, D and E fly near-Earth orbits (apogee about "
                                      "12 R_E). B and C orbit the Moon as ARTEMIS since 2011; before that they had "
                                      "apogees of 30 and 19 R_E.")
    probes = [p for p in PROBES if p in probes]
    inst = INSTRUMENTS[inst_key]
    st.caption(INSTRUMENT_DESC[inst_key])

    step_heading(2, "Data Product")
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

    step_heading(3, "Time Range")
    st.selectbox("Example Events", [e[0] for e in EXAMPLE_EVENTS], index=None, key="example_event",
                 placeholder="Start from an example event (optional): fills in the probe and the time range",
                 on_change=_use_example, label_visibility="collapsed")
    start, end = time_range_inputs()
    trange = (start.strftime(TIME_FORMAT), end.strftime(TIME_FORMAT))
    current = [request_item(inst_key, rate, species, p, coord, trange) for p in probes] if end > start else []
    if end <= start:
        st.error("The end must be after the start. Change one of the two.")
    else:
        note = f"Duration {duration_text(start, end)}"
        if rate_kind(inst_key, rate) == 'burst':
            note += ", burst data exist only in short intervals, see the availability below"
        st.caption(note)
    if not probes:
        st.warning("Choose at least one probe")
    elif end > start:
        render_availability(start, end, probes, inst_key)

    step_heading(4, "Load List")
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
        c_lbl.markdown(f"<div class='load-item'>{i + 1}. {item_label(it)}</div>", unsafe_allow_html=True)
        c_rm.button("Remove", key=f"rm_item_{i}", on_click=_remove_item, args=(i,), type="tertiary")
    if listed and fresh:
        include = st.checkbox("Also load the choice in steps 1 to 3, which is not in the list", value=True,
                              key="include_current", help="\n\n".join(item_label(it) for it in fresh))
    else:
        include = True
    items = listed + (fresh if include else [])
    problems = request_problems(items)
    if items and not problems:
        files = {}
        for it in items:
            for day in days_of(it['trange']):
                files[(it['inst'], it['probe'], day)] = cached_days(it['inst'], it['probe'], day, day)[1]
        missing = sum(not have for have in files.values())
        st.caption(f"{len(files)} day file{'s' if len(files) != 1 else ''}, "
                   + ("all in the local cache" if not missing else "to download" if missing == len(files) else
                      f"{missing} to download"))
    if problems:
        show_problem("This request cannot be loaded", problems, st.warning)

    label = f"Load {len(items)} Products" if len(items) > 1 else \
        f"Load {INSTRUMENTS[items[0]['inst']].short} Data" if items else "Load Data"
    if st.button(label, type="primary", width="stretch", disabled=not items or bool(problems)):
        new = {'items': [dict(it) for it in items]}
        with st.spinner("Loading THEMIS data with PySPEDAS"):
            errors = run_load(new)
        if st.session_state.get('request') == new:
            if len(items) > 1:
                st.session_state["load_list"] = [dict(it) for it in items]
            go_to('ts')
        else:
            show_problem("The data were not loaded", errors)
    st.markdown("<div class='form-note'>Loaded data last for this session only. Export what you want to keep.</div>",
                unsafe_allow_html=True)
