"""
figure_settings.py - Axis limits and settings under a figure
============================================================
Every figure of the app is drawn through show(): it applies the color palette of the sidebar and
the settings typed in the box under the figure, draws it, and draws that box.

Settings live in st.session_state under 'ps|<figure>|<field>', limits of a time axis under 'pst|...' so that
they can be dropped alone when another time window is loaded. Limits of a vertical axis also carry the dataset
and variable they were typed for. A box left at its first value changes nothing.
"""

import re

import numpy as np
import pandas as pd
import streamlit as st

from palettes import DEFAULT_PALETTE, PALETTE_NAMES, colorscale, recolor_lines

PREFIX, TIME_PREFIX, OPEN_PREFIX = 'ps|', 'pst|', 'po|'        # the last one: is the box of a figure open
_SIDEBAR = "As in Sidebar"

# Width on paper in mm, width on the screen in pixels and first font size. The widths are those of common journal
# columns; the text starts at about 8 pt on paper.
OWN, PAGE, SQUARE = "Standard", "Fit to Page", "Square"
SIZES = {OWN: None, PAGE: None, SQUARE: None, "One Column": (89, 560, 17), "Two Columns": (183, 1000, 15)}
SCREEN_SQUARE = 640
FONTS = {"Arial": "Arial, Helvetica, sans-serif", "Helvetica": "Helvetica, Arial, sans-serif",
         "Times New Roman": "Times New Roman, Times, serif", "Courier New": "Courier New, Courier, monospace",
         "Georgia": "Georgia, serif", "Palatino": "Palatino, Palatino Linotype, Book Antiqua, serif"}
FILES = {"PNG": 'png', "JPEG": 'jpeg', "SVG": 'svg', "PDF": 'pdf'}
TICKS = ("Outside", "Inside", "None")
DASHES = ('solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot')
DPI = 600


# ---------------------------------------------------------------------------
# Reading a figure
# ---------------------------------------------------------------------------

def _plain(text) -> str:
    """Axis title without HTML tags."""
    return re.sub(r'\s+', ' ', re.sub(r'<br\s*/?>', ' ', str(text or ''))).strip()


def _strip(text) -> str:
    return re.sub(r'<[^>]+>', '', _plain(text))


def _axis_key(ref: str) -> str:
    """'x2' -> 'xaxis2'."""
    return f"{ref[0]}axis{ref[1:]}"


def _panels(fig) -> list:
    """[(x reference, y reference, title)] of the panels that hold data, top to bottom."""
    pairs = []
    for t in fig.data:
        pair = (getattr(t, 'xaxis', None) or 'x', getattr(t, 'yaxis', None) or 'y')
        if pair not in pairs:
            pairs.append(pair)
    top = lambda p: -((fig.layout[_axis_key(p[1])].domain or (0, 1))[1])
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    heads = meta.get('heads') or {}
    out = []
    for i, (x, y) in enumerate(sorted(pairs, key=top)):
        title = _strip(fig.layout[_axis_key(y)].title.text) or f"Panel {i + 1}"
        out.append((x, y, f"{_strip(heads[y])}: {title}" if heads.get(y) else title))
    return out


def _x_groups(fig, xs: list) -> list:
    """Horizontal axes that move together."""
    root = {}

    def find(x):
        seen = set()
        while x in root and root[x] != x and x not in seen:
            seen.add(x)
            x = root[x]
        return x
    for x in xs:
        a, b = find(x), find(fig.layout[_axis_key(x)].matches or x)
        root[a] = b
    groups = {}
    for x in xs:
        groups.setdefault(find(x), []).append(x)
    return list(groups.values())


def _values(fig, ref: str) -> np.ndarray:
    """All data on one axis as floats (nanoseconds for times)."""
    from plots import _to_num
    axis, out = ref[0], []
    for t in fig.data:
        if (getattr(t, f'{axis}axis', None) or axis) != ref or getattr(t, axis, None) is None:
            continue
        v = _to_num(getattr(t, axis))
        out.append(v[np.isfinite(v)])
    return np.concatenate(out) if out else np.array([])


def _is_time(fig, ref: str) -> bool:
    from plots import _is_dates
    return any(_is_dates(getattr(t, ref[0], None)) for t in fig.data
               if (getattr(t, f'{ref[0]}axis', None) or ref[0]) == ref)


def _data_range(fig, ref: str):
    """(low, high) of the data on an axis in its own units; positive values only on a log axis."""
    v = _values(fig, ref)
    if fig.layout[_axis_key(ref)].type == 'log':
        v = v[v > 0]
    if not len(v):
        return None
    lo, hi = float(v.min()), float(v.max())
    return (lo, hi) if hi > lo else (lo - 0.5, hi + 0.5)


def _current_range(fig, ref: str):
    """The range the axis would show without the user's limits: (low, high, reversed)."""
    ax = fig.layout[_axis_key(ref)]
    if ax.range is not None and None not in ax.range:
        a, b = ax.range
        if not isinstance(a, (int, float, np.number)):
            a, b = pd.Timestamp(a).value, pd.Timestamp(b).value
        elif ax.type == 'log':
            a, b = 10 ** a, 10 ** b
        return min(a, b), max(a, b), a > b
    r = _data_range(fig, ref)
    return None if r is None else (*r, ax.autorange == 'reversed')


# ---------------------------------------------------------------------------
# Reading what the user typed
# ---------------------------------------------------------------------------

def parse_number(text: str) -> float:
    """'0.01', '1e-2', '10^-2' or '0,01'."""
    s = text.strip().replace('−', '-').replace(' ', '')
    if ',' in s and '.' not in s:
        s = s.replace(',', '.')
    if m := re.fullmatch(r'10\^\(?([+-]?\d+(?:\.\d+)?)\)?', s):
        return 10.0 ** float(m.group(1))
    return float(s)


def parse_time(text: str, first_ns: float) -> float:
    """'HH:MM', 'HH:MM:SS' (first moment at or after the start of the data's day) or a full date and
    time, as nanoseconds."""
    s = text.strip()
    first = pd.Timestamp(int(first_ns))
    if m := re.fullmatch(r'(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?', s):
        h, mi, sec = int(m.group(1)), int(m.group(2)), float(m.group(3) or 0)
        if h > 24 or mi > 59 or sec >= 60:
            raise ValueError(s)
        t = first.normalize() + pd.Timedelta(hours=h, minutes=mi, seconds=sec)
        # Data that start late in the evening: 00:30 means the next day
        return float((t + pd.Timedelta(days=1) if first - t > pd.Timedelta(hours=12) else t).value)
    if not re.match(r'\d{4}-\d{2}-\d{2}', s):
        raise ValueError(s)
    return float(pd.Timestamp(s).value)


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def _fmt_times(a: float, b: float) -> tuple:
    a, b = pd.Timestamp(int(a)), pd.Timestamp(int(b))
    form = '%H:%M:%S' if a.date() == b.date() else '%Y-%m-%d %H:%M'
    return a.strftime(form), b.strftime(form)


# ---------------------------------------------------------------------------
# Applying
# ---------------------------------------------------------------------------

def _set_scale(fig, ref: str, kind: str):
    """Switch an axis between linear and log; annotations on log axes are placed by log10."""
    ax = fig.layout[_axis_key(ref)]
    was_log, log = ax.type == 'log', kind == 'Log'
    if was_log == log:
        return
    lo_hi = None
    if ax.range is not None and None not in ax.range:
        r = np.asarray(ax.range, dtype=float)
        if was_log:
            lo_hi = list(10 ** r)
        elif (r > 0).all():
            lo_hi = list(np.log10(r))
    ax.update(type='log' if log else 'linear', range=lo_hi, dtick=None, exponentformat='power')
    if lo_hi is None:
        ax.autorange = True
    for a in fig.layout.annotations or ():
        if a[f'{ref[0]}ref'] == ref and isinstance(a[ref[0]], (int, float)):
            v = a[ref[0]]
            if was_log:
                a[ref[0]] = 10 ** v
            elif v > 0:
                a[ref[0]] = float(np.log10(v))


def _union(ranges):
    ranges = [r for r in ranges if r is not None]
    return (min(r[0] for r in ranges), max(r[1] for r in ranges), *ranges[0][2:]) if ranges else None


def _set_limits(fig, ref: str, lo_txt, hi_txt, time: bool, name: str) -> list:
    """Set one or both limits of an axis. Returns messages for what could not be used."""
    lo_txt, hi_txt = (lo_txt or '').strip(), (hi_txt or '').strip()
    if not lo_txt and not hi_txt:
        return []
    cur, data = _current_range(fig, ref), _data_range(fig, ref)
    if cur is None:
        return []
    ax = fig.layout[_axis_key(ref)]
    out, problems = [cur[0], cur[1]], []
    for i, (txt, what) in enumerate(((lo_txt, 'Min'), (hi_txt, 'Max'))):
        if not txt:
            continue
        try:
            v = parse_time(txt, data[0]) if time else parse_number(txt)
        except ValueError:
            problems.append(f"{name} {what}: cannot read '{txt}'"
                            + (". Write a time as 04:05 or 2008-02-26 04:05:00" if time else ", a number is needed"))
            continue
        if ax.type == 'log' and v <= 0:
            problems.append(f"{name} {what} must be above zero on a log axis")
            continue
        out[i] = v
    if not out[0] < out[1]:
        return problems + [f"{name} Min must be below {name} Max, so these limits are not used"]
    if data and (out[0] > data[1] or out[1] < data[0]):
        problems.append(f"There are no data between these {name} limits")
    ax.range = _as_range(fig, ref, (*out, cur[2]), time)
    ax.autorange = None
    if ax.type == 'log' and np.log10(out[1] / out[0]) < 1.5:
        ax.dtick = None                       # one tick per decade is too few here
    return problems


def _fmt_ns(ns: float) -> str:
    return pd.Timestamp(int(ns)).strftime('%Y-%m-%d %H:%M:%S.%f')


def _as_range(fig, ref: str, span: tuple, time: bool) -> list:
    """(low, high, reversed) as Plotly wants it: times as text, log axes as powers of ten."""
    a, b, reverse = span
    if time:
        a, b = _fmt_ns(a), _fmt_ns(b)
    elif fig.layout[_axis_key(ref)].type == 'log':
        a, b = float(np.log10(a)), float(np.log10(b))
    return [b, a] if reverse else [a, b]


def _font_size(fig) -> int:
    ax = fig.layout.xaxis
    return int(ax.tickfont.size or fig.layout.font.size or 12)


def _set_font(fig, size: int):
    """All text in proportion to the numbers on the axes."""
    k = size / _font_size(fig)
    fig.update_layout(font_size=size, title_font_size=round((fig.layout.title.font.size or 17) * k),
                      **{f"{key}_font_size": size for key in fig.layout.to_plotly_json() if key.startswith('legend')})
    fig.update_xaxes(tickfont_size=size, title_font_size=size + 1)
    fig.update_yaxes(tickfont_size=size, title_font_size=size + 1)
    for a in fig.layout.annotations or ():
        a.font.size = round((a.font.size or 12) * k)
    for t in fig.data:
        if t.type == 'heatmap':
            t.colorbar.tickfont.size = size
            t.colorbar.title.font.size = size
    m = fig.layout.margin
    wider = lambda v: round(v * max(1, 0.5 + k / 2))
    grow = round(14 * max(0, k - 1)) if fig.layout.title.text else 0          # a larger title needs more room
    fig.update_layout(margin=dict(l=wider(m.l or 80), b=wider(m.b or 60), r=wider(m.r) if (m.r or 0) > 60 else m.r,
                                  t=(60 if m.t is None else m.t) + grow))


def _has_line(t) -> bool:
    return getattr(t, 'line', None) is not None and 'lines' in str(getattr(t, 'mode', '') or '') and t.fill is None


def _line_width(fig) -> float:
    """Line width of the first curve."""
    return next((float(t.line.width or 2) for t in fig.data if _has_line(t)), 0.0)


def _set_line_width(fig, width: float, usual: float):
    """Every line in proportion, so that fits and medians keep their weight."""
    for t in fig.data:
        if _has_line(t):
            t.line.width = round(float(t.line.width or 2) * width / usual, 2)


def _dash_lines(fig):
    """A dash pattern of its own for every curve, so that they can be told apart without color."""
    curves = [t for t in fig.data if _has_line(t) and t.name and (t.line.dash or 'solid') == 'solid']
    names = list(dict.fromkeys(t.name for t in curves))
    black = {t.name for t in curves if str(t.line.color).lower() in ('black', '#000', '#000000')}
    names.sort(key=lambda n: n not in black)
    for t in curves:
        t.line.dash = DASHES[names.index(t.name) % len(DASHES)]


def _set_ticks(fig, where: str):
    """Black ticks with minor ones between them. Inside: on all four sides of the frame. Outside: not under a
    panel whose axis is labelled further down."""
    side = where.lower() if where != "None" else ''
    for ax in list(fig.select_xaxes()) + list(fig.select_yaxes()):
        on = side if side != 'outside' or ax.showticklabels is not False else ''
        ax.update(ticks=on, mirror='ticks' if on == 'inside' else True, ticklen=7, tickwidth=1, tickcolor='black',
                  minor=dict(ticks=on, ticklen=4, tickwidth=1, tickcolor='black', showgrid=False))


def _add_letters(fig, panels: list, size: int):
    """(a), (b), ... inside the upper left corner, or the right one where a legend is on the left."""
    legends = [v for k, v in fig.layout.to_plotly_json().items() if k.startswith('legend') and (v.get('x') or 0) < 0.5]
    for i, (x, y, _) in enumerate(panels):
        lo, hi = fig.layout[_axis_key(y)].domain or (0, 1)
        left = any((g.get('xanchor') == 'left') and lo < (g.get('y') or 0) <= hi + 1e-6 and (g.get('y') or 0) < 1.0
                   and (g.get('y') or 0) > lo + 0.5 * (hi - lo) for g in legends)
        fig.add_annotation(x=0.99 if left else 0.01, xref=f"{x} domain", y=0.97, yref=f"{y} domain", showarrow=False,
                           xanchor='right' if left else 'left', yanchor='top', text=f"({chr(97 + i % 26)})",
                           font=dict(size=size + 5, color='black'), bgcolor='rgba(255,255,255,0.8)', borderpad=1)


def _as_scatter(fig):
    """Curves as vector graphics: SVG and PDF files hold WebGL curves only as a picture."""
    import plotly.graph_objects as go
    d = fig.to_plotly_json()
    for t in d['data']:
        if t['type'] == 'scattergl':
            t['type'] = 'scatter'
    return go.Figure(d)


def _add_marks(fig, xs: list, text: str, time: bool) -> list:
    """Vertical lines and shaded ranges at the places typed: '04:12, 04:30 to 04:35'."""
    problems = []
    data = _union([_data_range(fig, x) for x in xs])
    for part in (p_.strip() for p_ in re.split(r'[,;]', text) if p_.strip()):
        ends = re.split(r'\s*(?:–|\bto\b|\.\.)\s*' + (r'|(?<=\d)\s*-\s*(?=\d{1,2}:)' if time else ''), part)
        try:
            v = [parse_time(e, data[0]) if time else parse_number(e) for e in ends]
            if len(v) not in (1, 2):
                raise ValueError(part)
        except (ValueError, TypeError):
            problems.append(f"Marks: cannot read '{part}'")
            continue
        at = [_fmt_ns(t) for t in v] if time else v
        for x in xs:
            for y in sorted({t.yaxis or 'y' for t in fig.data if (t.xaxis or 'x') == x}):
                where = dict(xref=x, yref=f"{y} domain", y0=0, y1=1)
                if len(at) == 2:
                    fig.add_shape(type='rect', x0=at[0], x1=at[1], fillcolor='rgba(90,90,90,0.18)', line_width=0,
                                  layer='above', **where)
                else:
                    fig.add_shape(type='line', x0=at[0], x1=at[0], line=dict(color='black', width=1.3, dash='dash'),
                                  layer='above', **where)
    return problems


def _wrap_title(fig, width: float):
    """A title longer than the figure goes on two lines."""
    from plots import _text_length
    text, size = str(fig.layout.title.text or ''), fig.layout.title.font.size or 17
    if not text or '<br>' in text or _text_length(text) * size * 0.53 < width * 0.96:
        return
    cuts = [m.end() for m in re.finditer(r', ', text)]
    if not cuts:
        return
    cut = min(cuts, key=lambda c: abs(_text_length(text[:c]) - _text_length(text) / 2))
    extra = round(size * 1.3)
    height, top = fig.layout.height or 450, fig.layout.margin.t or 60
    fig.update_layout(title=dict(text=f"{text[:cut].rstrip(' ,')}<br>{text[cut:]}", y=1 - (size * 1.3 + 8) / (height + extra),
                                 yanchor='middle'), height=height + extra, margin_t=top + extra)


def _clamp_zoom(fig, groups: list, ys: list, time: dict):
    """Stop zooming out far beyond the data, where an axis has no sensible numbers left."""
    def bounds(refs):
        r = _union([r for x in refs for r in (_current_range(fig, x), _data_range(fig, x)) if r is not None])
        if r is None:
            return None
        lo, hi = r[0], r[1]
        if fig.layout[_axis_key(refs[0])].type == 'log':
            return (float(np.log10(lo)) - 3, float(np.log10(hi)) + 3) if lo > 0 else None
        pad = (hi - lo) * (1 if time.get(refs[0]) else 3)
        return (_fmt_ns(lo - pad), _fmt_ns(hi + pad)) if time.get(refs[0]) else (lo - pad, hi + pad)
    for refs in groups + [[y] for y in ys]:
        if any(fig.layout[_axis_key(r)].scaleanchor for r in refs):
            continue
        if b := bounds(refs):
            for r in refs:
                fig.layout[_axis_key(r)].update(minallowed=b[0], maxallowed=b[1])


def clear(time_only: bool = False):
    """Forget the settings of every figure, or only the limits on time axes."""
    for k in list(st.session_state.keys()):
        if str(k).startswith(TIME_PREFIX) or (not time_only and str(k).startswith(PREFIX)):
            del st.session_state[k]


def _reset(fid: str):
    for k in list(st.session_state.keys()):
        if str(k).startswith((f"{PREFIX}{fid}|", f"{TIME_PREFIX}{fid}|")):
            del st.session_state[k]


def _same_color_range(heat: list):
    """One color range for spectrograms of the same quantity and unit."""
    from plots import _decade_ticks
    groups = {}
    for t in heat:
        groups.setdefault((t.name, t.colorbar.title.text), []).append(t)
    for members in groups.values():
        if len(members) > 1:
            lo, hi = min(t.zmin for t in members), max(t.zmax for t in members)
            for t in members:
                t.zmin, t.zmax = lo, hi
                t.colorbar.update(_decade_ticks(lo, hi))


def _repeats(heat: list) -> bool:
    names = [(t.name, t.colorbar.title.text) for t in heat]
    return len(set(names)) < len(names)


def _set_colors(traces: list, lo_txt: str, hi_txt: str) -> list:
    """Limits of a color bar, typed as values (the colors show their logarithm)."""
    problems = []
    for t in traces:
        lims = [t.zmin, t.zmax]
        for j, txt in enumerate((lo_txt, hi_txt)):
            if not (txt := (txt or '').strip()):
                continue
            what = f"Color {'Max' if j else 'Min'}"
            try:
                v = parse_number(txt)
                if v > 0:
                    lims[j] = float(np.log10(v))
                else:
                    problems.append(f"{what} must be above zero, the color scale is logarithmic")
            except ValueError:
                problems.append(f"{what}: cannot read '{txt}', a number is needed")
        if lims[0] >= lims[1]:
            problems.append("Color Min must be below Color Max, so these limits are not used")
        elif lims != [t.zmin, t.zmax]:
            from plots import _decade_ticks
            t.zmin, t.zmax = lims
            if lims[1] - lims[0] >= 1:
                t.colorbar.update(_decade_ticks(*lims))
            else:                                   # less than a decade: plain numbers
                vals = np.linspace(*lims, 4)
                t.colorbar.update(tickvals=vals, ticktext=[f"{10 ** v:.3g}" for v in vals])
    return problems


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def show(fig, key: str):
    """Draw a figure with the user's palette and settings, and the settings box under it.

    key names the figure (widget key and file name). layout.meta['scopes'], set by plots.combine_figures, says
    which dataset and variable each vertical axis shows."""
    from plots import PLOTLY_CONFIG, auto_legend
    S = st.session_state
    fid = key
    get = lambda name, default=None: S.get(f"{PREFIX}{fid}|{name}", default)
    heat = [t for t in fig.data if t.type == 'heatmap']
    panels = _panels(fig)
    if not panels:
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=f"fig_{key}")
        return fig, ''
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    scope = {y: (meta.get('scopes') or {}).get(y, y) for _, y, _ in panels}
    xs = list(dict.fromkeys(p[0] for p in panels))
    groups = _x_groups(fig, xs)
    time = {x: _is_time(fig, x) for x in xs}

    # Settings of a horizontal axis go with the quantity on it, and with its plot when it is not shared
    x_id = {}
    for g in groups:
        title = next((_strip(fig.layout[_axis_key(x)].title.text) for x in reversed(g)
                      if fig.layout[_axis_key(x)].title.text), '')
        own = "" if len(groups) == 1 else "|" + scope[next(y for x, y, _ in panels if x == g[0])]
        for x in g:
            x_id[x] = f"{TIME_PREFIX if time[x] else PREFIX}{fid}|x|{title}{own}"

    # Palette
    own = get('palette', _SIDEBAR)
    name = S.get('palette', DEFAULT_PALETTE) if own == _SIDEBAR else own
    for t in heat:
        t.colorscale = colorscale(name, get('direction') == "Reversed")
    recolor_lines(fig, name)
    if repeats := _repeats(heat):
        if get('same', True):
            _same_color_range(heat)

    # Time axes end where the data end
    for g in groups:
        if (time[g[0]] or meta.get('elapsed')) and all(fig.layout[_axis_key(x)].range is None for x in g):
            if whole := _union([_data_range(fig, x) for x in g]):
                for x in g:
                    fig.layout[_axis_key(x)].range = _as_range(fig, x, (*whole, False), time[x])

    # What the figure is without the user's settings: shown in the box
    shown, data, scale0 = {}, {}, {}
    for x, y, _ in panels:
        for ref in (x, y):
            shown[ref], data[ref] = _current_range(fig, ref), _data_range(fig, ref)
            scale0[ref] = 'Log' if fig.layout[_axis_key(ref)].type == 'log' else 'Linear'
    plots = len(set((meta.get('heads') or {}).values())) or 1
    sizes = [s for s in SIZES if s != OWN or fig.layout.width]
    size0 = sizes[0]
    size = get('size', size0)
    if size not in sizes:
        size = S[f"{PREFIX}{fid}|size"] = size0
    paper = SIZES[size]
    base = dict(font=_font_size(fig), width=_line_width(fig), height=int(fig.layout.height or 450))
    first = dict(size=size0, grid=bool(fig.layout.xaxis.showgrid), plots=plots,
                 font=paper[2] if paper else base['font'], width=max(base['width'], 1.4) if paper else base['width'],
                 height=max(base['height'], round(paper[1] * 0.75)) if paper and plots == 1 and len(panels) == 1 else
                 SCREEN_SQUARE if size == SQUARE and plots == 1 else base['height'],
                 title=bool(_strip(fig.layout.title.text)),
                 legend=any(t.type != 'heatmap' and t.name and t.showlegend is not False for t in fig.data)
                 and fig.layout.showlegend is not False)

    problems = []
    for g in groups:
        base_key = x_id[g[0]]
        if not time[g[0]]:
            for x in g:
                _set_scale(fig, x, S.get(f"{base_key}|scale") or scale0[x])
        lo, hi = S.get(f"{base_key}|0"), S.get(f"{base_key}|1")
        if lo or hi:
            whole = _union([_current_range(fig, x) for x in g])
            if whole:
                for x in g:
                    fig.layout[_axis_key(x)].range = _as_range(fig, x, whole, time[x])
                    problems += [m for m in _set_limits(fig, x, lo, hi, time[x], "X") if m not in problems]
    for _, y, _ in panels:
        _set_scale(fig, y, get(f'{scope[y]}|scale') or scale0[y])
        problems += _set_limits(fig, y, get(f'{scope[y]}|0'), get(f'{scope[y]}|1'), False, "Y")
        problems += _set_colors([t for t in heat if (t.yaxis or 'y') == y], get(f'{scope[y]}|c0'), get(f'{scope[y]}|c1'))
    _clamp_zoom(fig, groups, [y for _, y, _ in panels], time)
    for g in groups:
        if marks := S.get(f"{x_id[g[0]]}|marks"):
            problems += [m for m in _add_marks(fig, g, marks, time[g[0]]) if m not in problems]

    # Look
    width_px = paper[1] if paper else {OWN: fig.layout.width, SQUARE: SCREEN_SQUARE}.get(size)
    fig.update_layout(width=width_px, height=int(get(_sized('height', size, first), first['height'])))
    font, line = int(get(_sized('font', size), first['font'])), float(get(_sized('width', size), first['width']) or 0)
    if font != base['font']:
        _set_font(fig, font)
    if line and base['width'] and abs(line - base['width']) > 1e-6:
        _set_line_width(fig, line, base['width'])
    family = FONTS.get(get('family')) or FONTS["Arial"]
    fig.update_layout(font_family=family, title_font_family=family)
    if get('dashes'):
        _dash_lines(fig)
    _set_ticks(fig, get('ticks') or TICKS[0])
    if (g := get('grid')) is not None and g != first['grid']:
        fig.update_xaxes(showgrid=g, gridcolor='#E5E5E5')
        fig.update_yaxes(showgrid=g, gridcolor='#E5E5E5')
    if first['legend'] and get('legend') is False:
        fig.update_layout(showlegend=False)
    if first['title'] and get('title') is False:
        room = 22 if plots == 1 else 20
        fig.update_layout(title_text='', margin_t=max(26, (fig.layout.margin.t or 60) - room))
    if width := meta.get('auto_legend'):
        if font != base['font'] or (width_px and width_px != width):
            auto_legend(fig, width_px or width)
    if get('letters'):
        _add_letters(fig, panels, font)
    _wrap_title(fig, width_px or 1000)

    stem = "".join(ch if ch.isalnum() else "_" for ch in key.lower()).strip("_")
    form = FILES.get(get('file'), 'png')
    file = dict(PLOTLY_CONFIG['toImageButtonOptions'], filename=f"themis_{stem}", format=form)
    if width_px:
        file.update(width=width_px, height=int(fig.layout.height or 450),
                    scale=round((paper[0] if paper else 89) / 25.4 * DPI / width_px, 3))
    if form in ('svg', 'pdf'):
        fig, file['scale'] = _as_scatter(fig), 1
    if form == 'pdf':             # Plotly writes an SVG file, which the script turns into the PDF
        file.update(format='svg', filename=f"{file['filename']}.pdf")
    fig.update_layout(margin_pad=0)            # the data reach the frame
    config = dict(PLOTLY_CONFIG, toImageButtonOptions=file, edits=dict(legendPosition=True))
    with st.container(key=f"fs_{stem}", gap=None):
        st.plotly_chart(fig, width=width_px or "stretch", config=config, key=f"fig_{key}")
        if form == 'pdf':
            st.html(f'<script src="app/static/pdf/figure_pdf.js" data-name="{file["filename"]}" '
                    f'data-mm="{paper[0] if paper else 0}"></script>', unsafe_allow_javascript=True)
        for p in problems:
            st.warning(p)
        # Its state is kept in the session, so a rerun or another page does not close it
        with st.expander("Axis Limits and Plot Settings", icon=":material/tune:", type="compact",
                         key=f"{OPEN_PREFIX}{fid}", on_change="rerun"):
            _box(fig, fid, panels, heat, scope, x_id, time, shown, data, scale0, first, repeats, sizes, paper, font, line)
    return fig, stem


def scroll_to(fig, stem: str, place: int, nonce: int):
    """Move the page so that one plot of a combined figure is at the top of the window."""
    tops = (fig.layout.meta or {}).get('tops') or [1.0]
    m, height = fig.layout.margin, fig.layout.height
    offset = m.t + (1 - tops[min(place, len(tops) - 1)]) * (height - m.t - m.b) - 34 if place else 0
    st.html(f"""<script>/* {nonce} */ setTimeout(() => {{
        const fig = document.querySelector('.st-key-fs_{stem}'), main = fig && fig.closest('[data-testid="stMain"]');
        if (!main) return;
        const bar = document.querySelector('.st-key-plot_bar');
        const y = fig.getBoundingClientRect().top - main.getBoundingClientRect().top + main.scrollTop;
        main.scrollTo({{top: y + {offset:.0f} - (bar ? bar.offsetHeight : 0) - 8, behavior: 'smooth'}});
    }}, 200);</script>""", unsafe_allow_javascript=True)


def _sized(name: str, size: str, first: dict = None) -> str:
    """Key of a setting that starts anew when the size or the natural height of the figure changes."""
    return f"{name}|{size}" + (f"|{first['plots']}|{first['height']}" if first else "")


# ---------------------------------------------------------------------------
# Boxes that show their limits
# ---------------------------------------------------------------------------

def with_limits(place, text: str, name: str, width="stretch"):
    """A container whose widget shows a small note with its limits while the user is in it."""
    slug = re.sub(r'\W+', '_', name)
    box = place.container(key=f"lim_{slug}", gap=None, width=width)
    inner = box.container(gap=None)
    box.markdown(f"<div class='lim-pop'>{text}</div>", unsafe_allow_html=True)
    return inner


def _time_choices(lo: float, hi: float) -> list:
    """Round times between two moments, at most about 50, for a list to choose from."""
    span = (hi - lo) / 1e9
    steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400]
    step = next((s for s in steps if span / s <= 50), 86400) * 10 ** 9
    a, b = pd.Timestamp(int(lo)), pd.Timestamp(int(hi))
    form = '%H:%M:%S' if a.date() == b.date() else '%Y-%m-%d %H:%M'
    ticks = range(int(-(-int(lo) // step) * step), int(hi) + 1, int(step))
    return list(dict.fromkeys([a.strftime(form)] + [pd.Timestamp(t).strftime(form) for t in ticks] + [b.strftime(form)]))


def _cells(widths=(1, 1, 1)):
    """One line of the settings grid. Every line has the same height, so both halves of the box line up."""
    return st.columns(widths, gap="small", vertical_alignment="bottom")


def _range_text(r, log: bool = False) -> str:
    return "" if r is None else f"Data from {_fmt(r[0])} to {_fmt(r[1])}" + (", above 0 only" if log else "")


def _box(fig, fid, panels, heat, scope, x_id, time, shown, data, scale0, first, repeats, sizes, paper, font, line):
    """The settings: axes on the left (one line per axis), look of the figure on the right."""
    slug = re.sub(r'[^a-zA-Z0-9]+', '_', fid)
    halves = st.container(horizontal=True, gap="large", key=f"halves_{slug}")
    left, right = halves.container(), halves.container()          # one under the other where the figure is narrow
    with left:
        _axes_half(fid, panels, heat, scope, x_id, time, shown, data, scale0)
    with right:
        _look_half(fig, fid, slug, first, repeats, sizes, paper, font, line)


def _axes_half(fid, panels, heat, scope, x_id, time, shown, data, scale0):
    S, P, scales = st.session_state, f"{PREFIX}{fid}|", ["Linear", "Log"]
    i = 0
    if len(panels) > 1:
        names = [f"{j + 1}. {p[2]}" for j, p in enumerate(panels)]
        maps = [j for j, p in enumerate(panels) if any((t.yaxis or 'y') == p[1] for t in heat)]
        if (S.get(P + "panel") or 0) >= len(panels):
            del S[P + "panel"]
        i = st.selectbox("Panel", range(len(panels)), index=maps[0] if len(maps) == 1 else 0,
                         format_func=names.__getitem__, key=P + "panel")
    x, y, _ = panels[i]

    c = _cells()
    now = _fmt_times(*shown[x][:2]) if time[x] else tuple(map(_fmt, shown[x][:2])) if shown[x] else ("", "")
    for j, what in enumerate(("Min", "Max")):
        if time[x]:
            c[j].selectbox(f"X {what} (UTC)", _time_choices(*data[x]), index=None, key=f"{x_id[x]}|{j}",
                           placeholder=now[j], accept_new_options=True)
        else:
            with_limits(c[j], _range_text(data[x], scale0[x] == 'Log'), f"{fid} {x_id[x]} {j}").text_input(
                f"X {what}", key=f"{x_id[x]}|{j}", placeholder=now[j])
    if time[x]:
        c[2].selectbox("X Scale", ["Time"], disabled=True, key=f"time_scale_{fid}")
    else:
        c[2].selectbox("X Scale", scales, index=scales.index(scale0[x]), key=f"{x_id[x]}|scale")

    c = _cells()
    now = tuple(map(_fmt, shown[y][:2])) if shown[y] else ("", "")
    for j, what in enumerate(("Min", "Max")):
        with_limits(c[j], _range_text(data[y], scale0[y] == 'Log'), f"{fid} {scope[y]} y{j}").text_input(
            f"Y {what}", key=f"{P}{scope[y]}|{j}", placeholder=now[j])
    c[2].selectbox("Y Scale", scales, index=scales.index(scale0[y]), key=f"{P}{scope[y]}|scale")

    z = next((t for t in heat if (t.yaxis or 'y') == y), None)
    if z is not None:
        from plots import _plain as unpack
        v = unpack(z.z).astype(float)
        v = v[np.isfinite(v)]
        text = f"Data from {10 ** v.min():.3g} to {10 ** v.max():.3g}" if len(v) else ""
        c = _cells()
        for j, (what, lim) in enumerate((("Min", z.zmin), ("Max", z.zmax))):
            with_limits(c[j], text, f"{fid} {scope[y]} c{j}").text_input(
                f"Color {what}", key=f"{P}{scope[y]}|c{j}", placeholder=f"{10 ** lim:.3g}")
        c[2].selectbox("Color Direction", ["Normal", "Reversed"], key=P + "direction")
    st.text_input("Marks", key=f"{x_id[x]}|marks", placeholder="04:12, 04:30 to 04:35" if time[x] else "0.1, 0.5 to 2")
    st.caption("Empty boxes follow the data. " + ("Choose a time or type one, such as 04:05:30. " if time[x] else "")
               + "Marks are dashed lines, or a shaded band for a range.")


def _look_half(fig, fid, slug, first, repeats, sizes, paper, font, line):
    P, size, widths = f"{PREFIX}{fid}|", st.session_state.get(f"{PREFIX}{fid}|size", first['size']), (1.7, 1, 1)
    c = _cells(widths)
    c[0].selectbox("Size", sizes, index=sizes.index(first['size']), key=P + "size",
                   help="Fit to Page fills the window. One column is 89 mm and two columns 183 mm wide, as in most "
                        "journals; the text and the lines are then given in their size on paper.")
    with_limits(c[1], "200 to 6000 px", f"{fid} height").number_input(
        "Height [px]", 200, 6000, value=first['height'], step=50, key=P + _sized('height', size, first))
    c[2].selectbox("File", list(FILES), key=P + "file",
                   help="Format of the camera button at the top right of the figure. PNG keeps lines and text sharp, "
                        "JPEG (the same as JPG) makes smaller files. PDF and SVG are vector files, sharp at any size: "
                        "PDF for LaTeX and journals, SVG for editing in Inkscape or Illustrator.")
    c = _cells(widths)
    c[0].selectbox("Font", list(FONTS), key=P + "family")
    with_limits(c[1], "6 to 40 px", f"{fid} font").number_input(
        "Font Size", 6, 40, value=first['font'], step=1, key=P + _sized('font', size))
    if first['width']:
        with_limits(c[2], "0.2 to 10 px", f"{fid} width").number_input(
            "Line Width", 0.2, 10.0, value=float(first['width']), step=0.2, format="%.1f", key=P + _sized('width', size))
    c = _cells(widths)
    c[0].selectbox("Color Palette", [_SIDEBAR] + PALETTE_NAMES, key=P + "palette")
    c[1].selectbox("Ticks", TICKS, key=P + "ticks")
    c[2].button("Reset", key=f"reset_{fid}", on_click=_reset, args=(fid,), icon=":material/restart_alt:", width="stretch")
    with st.container(horizontal=True, gap="medium", key=f"checks_{slug}"):
        if first['title']:
            st.checkbox("Title", value=True, key=P + "title", help="Journals want the title in the caption")
        if first['legend']:
            st.checkbox("Legend", value=True, key=P + "legend", help="Drag the legend to move it")
        st.checkbox("Grid", value=first['grid'], key=P + "grid")
        st.checkbox("Panel Letters", key=P + "letters", help="(a), (b), (c) in the corner of every panel")
        if first['legend']:
            st.checkbox("Dashed Lines", key=P + "dashes",
                        help="A dash pattern for every curve, so that they can be told apart in black and white")
        if repeats:
            st.checkbox("Same Color Range", value=True, key=P + "same",
                        help="One color range for all spectrograms of the same quantity, so that they can be compared")
    if paper:
        mm = paper[0] / paper[1]
        text_pt, line_pt = font * mm * 72 / 25.4, line * mm * 72 / 25.4
        small = [t for t, bad in (("text below 6 pt", text_pt < 6), ("lines below 0.5 pt", line and line_pt < 0.5)) if bad]
        st.caption(f"On paper: {paper[0]} × {fig.layout.height * mm:.0f} mm, text {text_pt:.1f} pt"
                   + (f", lines {line_pt:.1f} pt" if line else "") + f", {DPI} dpi."
                   + (f" Too small for many journals: {' and '.join(small)}." if small else ""))
