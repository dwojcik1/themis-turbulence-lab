"""
Event Overview.
"""

import streamlit as st

from errors import LOAD_ERRORS, combined, explained, NoData
from session.products import load_product
from session.timing import timed
from themis_data import PROBES, craft, probe_choice
from ui.controls import control_row, pick_context, server_only
from ui.datasets import interval_title, title_span
from ui.drawing import spectrogram_panel, subsample
from ui.messages import show_problem
from ui.plot_state import details_area, plot_suffix, show_figure, show_notes, widget_key

_OVERVIEW_PANELS = ["Magnetic Field B", "Electric Field E", "Density", "Ion Velocity", "Electron Velocity",
                    "Temperature", "Ion Spectrogram", "Electron Spectrogram"]
_OVERVIEW_DEFAULT = ["Magnetic Field B", "Density", "Ion Velocity", "Ion Spectrogram", "Electron Spectrogram"]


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
            except LOAD_ERRORS as e:
                out[f"{who} error"] = explained(e)
        if not any(who in out for who in ('Ion', 'Electron')):
            raise combined(list(out.values()))
        return out
    who = 'Ion' if name.startswith('Ion') else 'Electron'
    d = load_product('esa', esa, probe, tr, 'gse', who[0].lower())
    if name.endswith('Velocity'):
        return d[f"{who} velocity"]
    if f"{who} energy flux" not in d:
        raise NoData(f"no ESA {who.lower()} spectra in this interval")
    return d[f"{who} energy flux"]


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
            except LOAD_ERRORS as e:
                store[name] = ('error', explained(e))
        status, value = store[name]
        if status == 'ok':
            if isinstance(value, dict):
                errors += [v.about(f"{name}, {k[:-6].lower()}s") for k, v in value.items() if k.endswith(' error')]
                value = {k: v for k, v in value.items() if not k.endswith(' error')}
            out[name] = value
        else:
            errors.append(value.about(name))
    return out, errors


def render_overview(datasets: dict, info: dict, subsample_pts: int):
    import pandas as pd
    from plots import plot_stack, COMPONENT_COLORS
    if server_only(info):
        return
    bar = control_row()
    info = pick_context(bar, info, "ov_context")
    trange = tuple(info['trange'])
    probes = list(PROBES)
    probe = bar.selectbox("Probe", probes, index=probes.index(info['probe']),
                         key=widget_key(f"ov_probe_{info['probe']}_{trange[0]}"), format_func=probe_choice(trange[0]),
                          help="Any probe, also one that is not loaded", width=230)
    res = bar.segmented_control("Resolution", ["Survey", "Fast Survey"], default="Survey", key=widget_key("ov_res"),
                               help="Survey: FGM spin fit, EFI spin fit and ESA reduced moments, every spin, the whole "
                                    "orbit. Fast survey: FGM 4/s, EFI 8/s and ESA full-distribution moments, only in "
                                    "each orbit's science zone.") or "Survey"
    panels = st.pills("Panels", _OVERVIEW_PANELS, selection_mode="multi", default=_OVERVIEW_DEFAULT, key=widget_key("ov_panels"),
                      label_visibility="collapsed")
    if not panels:
        st.caption("Pick at least one panel")
        return
    fast = res == "Fast Survey"
    with st.spinner("Loading the overview panels"), timed("Overview", st.session_state.get("perf_telemetry", False)):
        data, errors = _overview_data(probe, fast, trange, tuple(p for p in _OVERVIEW_PANELS if p in panels))
    budget = max(3000, subsample_pts // 4)
    out = []

    def line(df, cols, names, colors, ytitle, log=False):
        sub = subsample(df[cols], budget)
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
                    sub = subsample(d[who][[col]], budget)
                    traces.append((f"{sym}<sub>{s}</sub>", sub.index, sub[col].to_numpy(), colr))
            out.append({'kind': 'lines', 'traces': traces, 'log': True,
                        'ytitle': "n<br>[cm⁻³]" if name == "Density" else "T<br>[eV]"})
        else:
            who = 'Ion' if name.startswith('Ion') else 'Electron'
            out.append(spectrogram_panel(who, d))
    if errors:
        show_problem("Some panels are missing", errors, st.warning)
    if errors and st.button("Try Again", key="ov_again" + plot_suffix()):
        st.session_state.pop('overview_cache', None)
        st.rerun()
    if not out:
        return
    axis = pd.DataFrame(index=first_index[:0])
    axis.attrs.update(probe=probe, trange=trange)
    show_figure(plot_stack(out, title=interval_title(probe.upper(), "Overview", '', title_span(pd.DataFrame(index=first_index), trange))), "event_overview",
                scope="/".join([probe, trange[0], res] + [n for n in _OVERVIEW_PANELS if n in data and n in panels]), frame=axis,
                label=f"{craft(probe, True, trange[0])}, {res.lower()}")
    with details_area():
        show_notes(f"{craft(probe)}, FGM {'low rate' if fast else 'spin fit'}, EFI {'fast survey' if fast else 'spin fit'} "
                   f"and ESA {'full' if fast else 'reduced'} moments and omnidirectional energy spectra (energy flux, "
                   "eV/(cm² s sr eV)), GSE. Panels share the time axis. These products are loaded for the overview only; "
                   "load them from the data form to analyze them.")
