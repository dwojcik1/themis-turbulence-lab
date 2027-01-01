"""
Controls shared by the analysis pages: rows, boxes with limits, choice of dataset, variable and probe.
"""

import streamlit as st

import figure_settings
from errors import LOAD_ERRORS, explained
from session.plasma import plasma_params
from session.request import interval_text
from themis_data import craft
from ui.datasets import button_name
from ui.messages import show_problem
from ui.plot_state import current, plot_suffix, widget_key


def pick_dataset(col, keys: list, name: str) -> str:
    """Dataset of the current plot. The second plot starts with the second dataset, and so on."""
    if len(keys) == 1:
        return keys[0]
    if st.session_state.get(widget_key(name)) not in keys:
        st.session_state.pop(widget_key(name), None)
    return col.selectbox("Dataset", keys, index=current.position % len(keys), key=widget_key(name), width=200)


def context_label(context: tuple) -> str:
    return f"{craft(context[0], True, context[1][0])}, {interval_text(context[1])}"


def pick_context(place, info: dict, name: str):
    """{'probe', 'trange'} for pages that work on a probe and interval instead of a dataset."""
    contexts = info.get('contexts') or []
    context = contexts[0]
    if len(contexts) > 1:
        if st.session_state.get(widget_key(name)) not in contexts:
            st.session_state.pop(widget_key(name), None)
        context = place.selectbox("Probe and Interval", contexts, index=current.position % len(contexts), key=widget_key(name),
                                  format_func=context_label, width=430)
    return {'probe': context[0], 'trange': list(context[1])}


def options_button(place):
    """Settings that are changed less often, behind one button."""
    return place.popover("Options", icon=":material/tune:", key=f"options_{current.stage.page}{plot_suffix()}")


def page_head(title: str):
    """Title of a page. Returns the place for a button at the right end of its line."""
    head = st.container(horizontal=True, vertical_alignment="center", key="plot_head")
    head.markdown(f"# {title}", width="stretch")
    return head.container(width="content")


def pick_variable(place, df, key: str, options: list, n_datasets: int) -> str:
    """Variable of the current plot: the choice of the first plot, or with a single dataset the next variable.
    Buttons for a few variables, a list for the energy channels of a spectrogram."""
    S = st.session_state
    if S.get(widget_key(key)) not in options:
        S[widget_key(key)] = options[current.position % len(options)] if n_datasets == 1 else \
            S[key] if S.get(key) in options else options[0]
    if len(options) == 1:
        return options[0]
    if len(options) > 7:
        return place.selectbox("Variable", options, key=widget_key(key), width=220)
    return place.segmented_control("Variable", options, key=widget_key(key), required=True,
                                   format_func=lambda c: button_name(df, c))


def control_row(name: str = "main"):
    """A row of controls that wraps on narrow screens. styles.py gives all controls in it one height."""
    return st.container(horizontal=True, gap="medium", vertical_alignment="bottom", key=f"bar_{name}{plot_suffix()}")


def number_box(place, label: str, key: str, lo: float, hi: float, default: float, unit: str = '', width: int = 130,
               help: str = None) -> float:
    """Number box that shows its limits while it is in use. A box the user has not changed follows its default."""
    S = st.session_state
    lo, hi = float(f"{lo:.3g}"), float(f"{hi:.4g}")
    first = min(max(float(f"{default:.3g}"), lo), hi)
    if S.get(key) is not None and S[key] == S.get(f"_first_{key}"):
        S[key] = first
    S[f"_first_{key}"] = first
    clamp_state(key, lo, hi)
    text = f"{lo:.3g} to {hi:.4g}{f' {unit}' if unit else ''}"
    box = figure_settings.with_limits(place, text, f"plain {key}", width)
    return box.number_input(f"{label} [{unit}]" if unit else label, min_value=lo, max_value=hi, value=first,
                            format="%.4g", key=key, help=help)


def clamp_state(key: str, lo: float, hi: float):
    """Keep a value typed earlier inside the limits of the data now loaded."""
    if key in st.session_state and st.session_state[key] is not None:
        st.session_state[key] = min(max(st.session_state[key], lo), hi)


def lag_range(place, label: str, key: str, tau, first: tuple, help: str = None) -> tuple:
    """Two boxes for a range of lags in seconds."""
    lo = number_box(place, f"{label} from", widget_key(f"{key}_lo"), tau[0], tau[-1], first[0], "s", 150)
    hi = number_box(place, "to", widget_key(f"{key}_hi"), tau[0], tau[-1], first[1], "s", 130, help=help)
    if lo < hi:
        return lo, hi
    st.error(f"{label}: the first lag must be below the second. All lags are used until then.")
    return float(tau[0]), float(tau[-1])


def compute_plasma_button(info, key: str, label: str = "Compute Plasma Parameters"):
    if st.button(label, key=key + plot_suffix()):
        try:
            with st.spinner("Loading FGM and ESA moments"):
                plasma_params(info, compute=True)
            st.rerun()
        except LOAD_ERRORS as e:
            show_problem("The plasma parameters were not computed", explained(e))


def server_only(info) -> bool:
    """True (after a note) when the loaded data came from an uploaded file."""
    if not info.get('contexts'):
        st.info("This page needs THEMIS data loaded from the server, not an uploaded file.")
    return not info.get('contexts')
