"""
palettes.py - Color palettes of the figures
===========================================
One name stands for the color scale of the spectrograms and the colors of the lines.

Four palettes are named after a type of color vision. Their scales and line colors were checked with the Machado et
al. (2009) simulation. Batlow, Lajolla and Oslo are from Crameri (2018), CoolWarm from Moreland (2009), Turbo from
Mikhailov (2019), the others from matplotlib.
"""

# Streamlit replaces #000001 to #000040 by the colors of its theme, so no scale may use them
_SCALES = {
    'Viridis': ['#440154', '#48186a', '#472d7b', '#424086', '#3b528b', '#33638d', '#2c728e',
                '#26828e', '#21918c', '#1fa088', '#28ae80', '#3fbc73', '#5ec962', '#84d44b',
                '#addc30', '#d8e219', '#fde725'],
    'Cividis': ['#00224e', '#002e6a', '#1a386f', '#32436d', '#434e6c', '#535a6d', '#61656f',
                '#6f7073', '#7d7c78', '#8c8878', '#9b9476', '#aba072', '#bcae6c', '#cdbb63',
                '#dec958', '#f0d846', '#fee838'],
    'Inferno': ['#010106', '#0b0724', '#210c4a', '#3d0965', '#57106e', '#71196e', '#8a226a',
                '#a32c61', '#bc3754', '#d24644', '#e45a31', '#f1731d', '#f98e09', '#fcac11',
                '#f9cb35', '#f2ea69', '#fcffa4'],
    'Magma': ['#010106', '#0a0822', '#1d1147', '#36106b', '#51127c', '#6a1c81', '#832681',
              '#9c2e7f', '#b73779', '#d0416f', '#e75263', '#f56b5c', '#fc8961', '#fea772',
              '#fec488', '#fde2a3', '#fcfdbf'],
    'Batlow': ['#011959', '#0d315d', '#114360', '#175262', '#226061', '#356a59', '#4d734d',
               '#677b3e', '#828231', '#a18a2b', '#c09036', '#dd954d', '#f29d6d', '#fca993',
               '#fdb4b6', '#fcc0d8', '#faccfa'],
    'Lajolla': ['#191900', '#271e08', '#372411', '#4d2b1c', '#67342a', '#853e39', '#a64644',
                '#c54f4a', '#d9604e', '#e17550', '#e58851', '#e99b52', '#edae54', '#f1c25a',
                '#f7da74', '#fcf0a2', '#fffecb'],
    'Oslo': ['#010203', '#0c141d', '#0f2235', '#123451', '#164670', '#1a588f', '#2369ae',
             '#3979c4', '#5a89cd', '#7b96cc', '#949fc7', '#a8a5c3', '#bdadc1', '#d4bcc6',
             '#ead3d7', '#f7ebec', '#fffefe'],
    'Gray': ['#000000', '#101010', '#202020', '#303030', '#404040', '#505050', '#606060',
             '#707070', '#808080', '#909090', '#a0a0a0', '#b0b0b0', '#c0c0c0', '#d0d0d0',
             '#e0e0e0', '#f0f0f0', '#ffffff'],
    'CoolWarm': ['#3b4cc0', '#4e68d8', '#6282ea', '#779af7', '#8db0fe', '#a3c2fe', '#b9d0f9',
                 '#ccd9ed', '#dddcdc', '#ecd3c5', '#f5c4ac', '#f7b093', '#f4987a', '#eb7d62',
                 '#dd5f4b', '#ca3b37', '#b40426'],
    'Turbo': ['#30123b', '#4040a2', '#466be3', '#4294ff', '#28bceb', '#18ddc2', '#32f298',
              '#6dfe62', '#a4fc3c', '#cdec34', '#eecf3a', '#fdac34', '#fb7e21', '#eb500e',
              '#d02f05', '#a91601', '#7a0403'],
    'Plasma': ['#0d0887', '#310597', '#4c02a1', '#6600a7', '#7e03a8', '#9511a1', '#aa2395',
               '#bc3587', '#cc4778', '#da5a6a', '#e66c5c', '#f0804e', '#f89540', '#fdac33',
               '#fdc527', '#f8df25', '#f0f921'],
    'Jet': ['#000080', '#0000c8', '#0000ff', '#0040ff', '#0080ff', '#00c0ff', '#16ffe1',
            '#49ffad', '#7dff7a', '#b1ff46', '#e4ff13', '#ffd000', '#ff9400', '#ff5900',
            '#ff1e00', '#c40000', '#800000'],
    'Rainbow': ['#ff00bf', '#e800ff', '#9100ff', '#3a00ff', '#001dff', '#0074ff', '#00cbff',
                '#00ffdc', '#00ff86', '#00ff30', '#26ff00', '#7cff00', '#d3ff00', '#ffd500',
                '#ff7e00', '#ff2800', '#ff0029'],
    'Hot': ['#0b0000', '#350000', '#5f0000', '#890000', '#b30000', '#dd0000', '#ff0800',
            '#ff3200', '#ff5c00', '#ff8600', '#ffb000', '#ffda00', '#ffff07', '#ffff46',
            '#ffff85', '#ffffc4', '#ffffff'],
    'Spectral': ['#5e4fa2', '#4273b3', '#3f97b7', '#60bba8', '#89d0a4', '#b3e0a2', '#d8ef9b',
                 '#f0f9a7', '#fffebe', '#feeb9d', '#fed27f', '#fdb365', '#f88c51', '#ef6645',
                 '#dc484c', '#be254a', '#9e0142'],
    'YlGnBu': ['#081d58', '#172976', '#253494', '#23499e', '#225ea8', '#1f78b4', '#1d91c0',
               '#2fa4c2', '#42b6c4', '#61c2bf', '#80cebb', '#a5dcb7', '#c8e9b4', '#dbf1b2',
               '#edf8b2', '#f7fcc6', '#ffffd9'],
}

# Standard line colors and what replaces them: x, y, z, then further ranges and curves
_CVD_LINES = {'#1f77b4': '#1f77b4', '#2ca02c': '#e69f00', '#d62728': '#a50026', '#9467bd': '#5e3c99',
              '#ff7f0e': '#7fcdbb', '#e6a100': '#e69f00', '#2e8b57': '#7fcdbb', '#3566d6': '#1f77b4'}
_GRAY_LINES = {'#1f77b4': '#4d4d4d', '#2ca02c': '#7d7d7d', '#d62728': '#adadad', '#9467bd': '#5e5e5e',
               '#ff7f0e': '#949494', '#e6a100': '#7d7d7d', '#2e8b57': '#5e5e5e', '#3566d6': '#4d4d4d'}

# Name in the list: (color scale, line colors)
PALETTES = {
    'Standard': ('Turbo', {}),
    'Protanopia (Cividis)': ('Cividis', _CVD_LINES),
    'Deuteranopia (Inferno)': ('Inferno', _CVD_LINES),
    'Tritanopia (Magma)': ('Magma', _CVD_LINES),
    'Achromatopsia (Gray)': ('Gray', _GRAY_LINES),
    **{name: (name, {}) for name in ('Viridis', 'Plasma', 'Batlow', 'Lajolla', 'Oslo', 'CoolWarm', 'YlGnBu',
                                     'Spectral', 'Hot', 'Jet', 'Rainbow')},
}
DEFAULT_PALETTE = 'Standard'
PALETTE_NAMES = list(PALETTES)
PALETTE_HELP = ("Colors of the spectrograms and lines in every figure. Protanopia and deuteranopia are the two types of "
                "red-green color blindness, tritanopia is blue-yellow, achromatopsia is no color vision; these four also "
                "change the line colors, and Gray suits black and white print. Standard is the Turbo color map.")


def _entry(name: str) -> tuple:
    return PALETTES.get(name, PALETTES[DEFAULT_PALETTE])


def colorscale(name: str, reverse: bool = False) -> list:
    """Plotly color scale [[position, color], ...] of a palette."""
    colors = _SCALES[_entry(name)[0]]
    if reverse:
        colors = colors[::-1]
    return [[i / (len(colors) - 1), c] for i, c in enumerate(colors)]


def swatch_html(name: str) -> str:
    """The color scale as a strip, and the colors of the x, y, z and magnitude lines beside it."""
    stops = ", ".join(c for _, c in colorscale(name))
    lines = _entry(name)[1]
    chips = "".join(f"<i style='background:{lines.get(c, c)}'></i>" for c in ('#1f77b4', '#2ca02c', '#d62728', '#000000'))
    return (f"<div class='palette-swatch'><span style='background:linear-gradient(to right,{stops})'></span>{chips}</div>")


def _swap_fill(fill, lines: dict):
    """'rgba(31,119,180,0.07)' in the new color with the same opacity."""
    if not isinstance(fill, str) or not fill.startswith('rgba('):
        return fill
    *rgb, alpha = [v.strip() for v in fill[5:-1].split(',')]
    new = lines.get('#' + ''.join(f"{int(v):02x}" for v in rgb))
    return f"rgba({int(new[1:3], 16)},{int(new[3:5], 16)},{int(new[5:7], 16)},{alpha})" if new else fill


def recolor_lines(fig, name: str):
    """Swap the standard line colors of a figure for those of the palette."""
    lines = _entry(name)[1]
    if not lines:
        return fig
    swap = lambda c: lines.get(c.lower(), c) if isinstance(c, str) else c
    for t in fig.data:
        if t.type == 'heatmap':
            continue
        for part in ('line', 'marker'):
            if part in t and t[part].color is not None:
                t[part].color = swap(t[part].color)
    for a in fig.layout.annotations or ():
        a.font.color = swap(a.font.color)
    for s in fig.layout.shapes or ():
        s.line.color = swap(s.line.color)
        s.fillcolor = _swap_fill(s.fillcolor, lines)
    return fig
