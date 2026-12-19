"""
Diagrams for the mission dialog, drawn in code so they stay sharp at any size
and follow the app's colours.
"""

import numpy as np

INK = "#ededed"
MUTED = "#85858b"
LINE = "rgba(237,237,237,0.28)"
ACCENT = "#8aaef5"
ACCENT_2 = "#f0b264"
ACCENT_3 = "#7fd1b9"

W, H = 360, 220


def _path(pts) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _earth(cx: float, cy: float, r: float) -> str:
    """Earth with its night side away from the Sun (the Sun is to the left)."""
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#3b5b8f"/>'
            f'<path d="M{cx:.1f},{cy - r:.1f} A{r:.1f},{r:.1f} 0 0 1 {cx:.1f},{cy + r:.1f} Z" fill="#1c2433"/>')


def _sun_arrow() -> str:
    return (f'<path d="M30,16 l-18,0 m0,0 l4,-3 m-4,3 l4,3" stroke="{MUTED}" stroke-width="1" fill="none"/>'
            f'<text x="34" y="19.5" fill="{MUTED}" font-size="10">to the Sun</text>')


# --- THEMIS orbits in the 2007 to 2009 tail seasons ------------------------------

SCALE = 7.4                       # px per Earth radius
EARTH_X, EARTH_Y = 92.0, 104.0


def _pt(x_re: float, y_re: float):
    """Sun to the left: +x (sunward) maps to the left."""
    return EARTH_X - x_re * SCALE, EARTH_Y - y_re * SCALE


def _orbit(apogee: float, perigee: float = 1.4, tilt_deg: float = 0.0) -> str:
    """Ellipse with Earth at a focus and its apogee in the tail (anti-sunward)."""
    a = (apogee + perigee) / 2
    b = np.sqrt(apogee * perigee)
    c = a - perigee
    t = np.linspace(0, 2 * np.pi, 160)
    x, y = a * np.cos(t) - c, b * np.sin(t)
    th = np.radians(tilt_deg)
    xr, yr = x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th)
    return _path([_pt(u, v) for u, v in zip(xr, yr)]) + " Z"


def _boundary(standoff: float, flare: float, x_min: float = -32) -> str:
    theta = np.linspace(-2.4, 2.4, 140)
    r = standoff * (2 / (1 + np.cos(theta))) ** flare
    x, y = r * np.cos(theta), r * np.sin(theta)
    keep = (x >= x_min) & (np.abs(y) < 14)
    return _path([_pt(u, v) for u, v in zip(x[keep], y[keep])])


def orbit_svg() -> str:
    orbits = [(30.0, ACCENT_2, "P1, 4 days"), (19.0, ACCENT, "P2, 2 days"), (11.8, ACCENT_3, "P3, P4, P5, 1 day")]
    paths = "".join(f'<path d="{_orbit(ap)}" fill="none" stroke="{col}" stroke-width="1.5"/>'
                    for ap, col, _ in orbits)
    probes = ""
    for x_re in (-30.0, -19.0, -11.8, -10.6, -9.4):        # the five probes lined up near midnight
        px, py = _pt(x_re, 0)
        probes += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.1" fill="{INK}"/>'
    labels = ""
    for (ap, col, text), y_re in zip(orbits, (-6.2, 4.6, -3.4)):
        lx, ly = _pt(-ap + 2.4 if ap > 20 else -ap + 1.2, y_re)
        labels += f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{col}" font-size="10.5" text-anchor="middle">{text}</text>'
    mp, bs = _boundary(10, 0.58), _boundary(13.5, 0.9)
    return f"""
<svg viewBox="0 0 {W} {H}" role="img" aria-label="THEMIS orbits lined up along the magnetotail" class="mission-svg">
  <path d="{bs}" fill="none" stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>
  <path d="{mp}" fill="none" stroke="{LINE}" stroke-width="1.2"/>
  {paths}{probes}
  {_earth(EARTH_X, EARTH_Y, SCALE)}
  {_sun_arrow()}
  {labels}
  <text x="{_pt(-20, -12.4)[0]:.1f}" y="{_pt(-20, -12.4)[1]:.1f}" fill="{MUTED}" font-size="10" text-anchor="middle">apogees 30, 19 and about 12 R<tspan baseline-shift="sub" font-size="7">E</tspan></text>
  <text x="{_pt(9.5, -11.2)[0]:.1f}" y="{_pt(9.5, -11.2)[1]:.1f}" fill="{MUTED}" font-size="9.5">magnetopause</text>
</svg>"""


# --- ARTEMIS: probes B and C around the Moon --------------------------------------

def artemis_svg() -> str:
    ex, ey, er = 54.0, 110.0, 9.0
    moon_r = 230.0                                   # px, the 60 R_E lunar distance (not to scale with Earth)
    ang = np.radians(np.linspace(-24, 24, 80))
    arc = _path([(ex + moon_r * np.cos(a), ey + moon_r * np.sin(a)) for a in ang])
    mx, my = ex + moon_r * np.cos(np.radians(-6)), ey + moon_r * np.sin(np.radians(-6))
    t = np.linspace(0, 2 * np.pi, 120)
    o1 = _path([(mx + 30 * np.cos(u) - 12, my + 14 * np.sin(u)) for u in t]) + " Z"
    o2 = _path([(mx + 14 * np.cos(u), my + 34 * np.sin(u) + 10) for u in t]) + " Z"
    b = (mx + 30 * np.cos(np.radians(200)) - 12, my + 14 * np.sin(np.radians(200)))
    c = (mx + 14 * np.cos(np.radians(70)), my + 34 * np.sin(np.radians(70)) + 10)
    # Lunar wake: the plasma void behind the Moon, downstream in the solar wind
    wake = (f'<path d="M{mx:.1f},{my - 7:.1f} L{W - 4},{my - 12:.1f} L{W - 4},{my + 12:.1f} L{mx:.1f},{my + 7:.1f} Z" '
            f'fill="rgba(237,237,237,0.06)"/>')
    return f"""
<svg viewBox="0 0 {W} {H}" role="img" aria-label="ARTEMIS probes in orbit around the Moon" class="mission-svg">
  <path d="{arc}" fill="none" stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>
  {wake}
  {_earth(ex, ey, er)}
  <circle cx="{mx:.1f}" cy="{my:.1f}" r="7" fill="#b9b9bd"/>
  <path d="{o1}" fill="none" stroke="{ACCENT_2}" stroke-width="1.4"/>
  <path d="{o2}" fill="none" stroke="{ACCENT}" stroke-width="1.4"/>
  <circle cx="{b[0]:.1f}" cy="{b[1]:.1f}" r="3" fill="{INK}"/>
  <circle cx="{c[0]:.1f}" cy="{c[1]:.1f}" r="3" fill="{INK}"/>
  <text x="{b[0] - 6:.1f}" y="{b[1] - 7:.1f}" fill="{ACCENT_2}" font-size="10.5" text-anchor="end">P1 (THB)</text>
  <text x="{c[0] + 7:.1f}" y="{c[1] + 12:.1f}" fill="{ACCENT}" font-size="10.5">P2 (THC)</text>
  <text x="{mx:.1f}" y="{my - 44:.1f}" fill="{INK}" font-size="10.5" text-anchor="middle">Moon</text>
  <text x="{ex:.1f}" y="{ey + 24:.1f}" fill="{INK}" font-size="10.5" text-anchor="middle">Earth</text>
  <text x="{(ex + mx) / 2 + 10:.1f}" y="{ey - 8:.1f}" fill="{MUTED}" font-size="10" text-anchor="middle">60 R<tspan baseline-shift="sub" font-size="7">E</tspan></text>
  <line x1="{ex + er + 6:.1f}" y1="{ey:.1f}" x2="{mx - 40:.1f}" y2="{my + 18:.1f}" stroke="{LINE}" stroke-width="1"/>
  {_sun_arrow()}
  <text x="{W / 2:.0f}" y="206" fill="{MUTED}" font-size="10" text-anchor="middle">solar wind, magnetosheath, distant tail and the lunar wake</text>
</svg>"""
