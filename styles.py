"""
styles.py - THEMIS Turbulence Laboratory theme
===============================================
Graphite neutrals for the chrome, one cobalt accent for the primary action
and selection, mono readouts for physical quantities. The white
publication-style Plotly figures carry the color; the chrome stays quiet.
"""

import streamlit as st


# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------
# Graphite ramp (dark)
BG_DEEP = "#0f0f10"      # sidebar
BG_PAGE = "#141415"      # page
BG_CARD = "#19191b"      # cards, expanders, forms, popovers
BG_RAISED = "#232325"    # inputs, active rows
HAIRLINE = "rgba(237, 237, 237, 0.08)"
HAIRLINE_STRONG = "rgba(237, 237, 237, 0.14)"

TEXT_PRIMARY = "#ededed"
TEXT_SECONDARY = "#a1a1a6"
TEXT_MUTED = "#85858b"

# Cobalt accent: fill for the primary action (white text >= 4.5:1),
# light tint for selection, links and focus on dark surfaces.
ACCENT = "#3566d6"
ACCENT_HOVER = "#2d58bd"
ACCENT_INK = "#8aaef5"
ACCENT_WASH = "rgba(53, 102, 214, 0.16)"
FOCUS_RING = "0 0 0 2px rgba(138, 174, 245, 0.45)"

EASE = "cubic-bezier(0.22, 1, 0.36, 1)"
MONO = "'Source Code Pro', ui-monospace, SFMono-Regular, Menlo, monospace"


@st.cache_resource
def _get_cached_css() -> str:
    """The stylesheet, built once."""
    return f"""
    <style>
    /* ======================================================================
       BASE
       Streamlit default families (Source Sans / Source Code) are kept;
       Source Code Pro is the mono partner for figures and units.
       ====================================================================== */
    .stApp {{
        background: {BG_PAGE} !important;
    }}
    .stApp > div,
    .stApp [data-testid="stAppViewContainer"],
    .stApp [data-testid="stAppViewContainer"] > div,
    .main .block-container {{
        background: transparent !important;
    }}

    header[data-testid="stHeader"],
    .stApp [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    /* Hide the Fork and GitHub source buttons Streamlit Cloud adds to the toolbar */
    [data-testid="stToolbarActions"] {{
        display: none !important;
    }}

    .stApp,
    .stApp p,
    .stApp span,
    .stApp label,
    .stApp li,
    .stMarkdown,
    .stText {{
        color: {TEXT_PRIMARY};
    }}

    /* Page-level headings: hierarchy from size and color, not weight */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {{
        color: {TEXT_PRIMARY} !important;
        font-weight: 500 !important;
        letter-spacing: 0 !important;
    }}
    .stApp h1 {{ font-size: 2rem !important; line-height: 1.15 !important; }}
    .stApp h2 {{ font-size: 1.75rem !important; line-height: 1.15 !important; }}
    .stApp h3 {{ font-size: 1.25rem !important; line-height: 1.3 !important; }}
    .stApp h4 {{ font-size: 1.0625rem !important; }}
    .stApp h5 {{ font-size: 0.9375rem !important; color: {TEXT_SECONDARY} !important; }}

    /* Figures and units read as instrument readouts */
    .stApp code,
    .mono {{
        font-family: {MONO} !important;
        font-variant-numeric: tabular-nums;
    }}
    .stApp code {{
        background: {BG_RAISED} !important;
        color: {TEXT_PRIMARY} !important;
        border-radius: 4px !important;
        padding: 0 4px !important;
    }}

    .stApp pre code, .stApp pre code span {{ background: transparent !important; padding: 0 !important; }}

    em {{ font-style: normal; }}

    /* ======================================================================
       SIDEBAR
       ====================================================================== */
    section[data-testid="stSidebar"] {{
        background: {BG_DEEP} !important;
        border-right: 1px solid {HAIRLINE} !important;
        box-shadow: none !important;
    }}
    section[data-testid="stSidebar"] > div,
    [data-testid="stSidebarContent"],
    [data-testid="stSidebarUserContent"] {{
        background: transparent !important;
    }}

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {{
        color: {TEXT_SECONDARY} !important;
    }}

    /* Sidebar section labels: small, close to their own items */
    section[data-testid="stSidebar"] h3 {{
        font-size: 0.8125rem !important;
        line-height: 1.25 !important;
        font-weight: 500 !important;
        color: {TEXT_MUTED} !important;
        margin: 24px 0 8px 0 !important;
        padding: 0 !important;
    }}
    section[data-testid="stSidebar"] h3 span {{
        color: {TEXT_MUTED} !important;
    }}

    /* ======================================================================
       BUTTONS
       ====================================================================== */
    .stButton > button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stDownloadButton"] > button,
    [data-testid="stFormSubmitButton"] > button {{
        background: {BG_RAISED} !important;
        border: 1px solid {HAIRLINE_STRONG} !important;
        border-radius: 8px !important;
        color: {TEXT_PRIMARY} !important;
        font-weight: 500 !important;
        min-height: 36px !important;
        padding: 0 16px !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
        transition: background-color 150ms {EASE}, border-color 150ms {EASE},
                    color 150ms {EASE}, transform 120ms {EASE} !important;
    }}
    .stButton > button p,
    [data-testid="stDownloadButton"] > button p {{
        color: inherit !important;
    }}
    .stButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover {{
        background: #2a2a2d !important;
        border-color: rgba(237, 237, 237, 0.2) !important;
        color: {TEXT_PRIMARY} !important;
    }}

    .stButton > button[kind="primary"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {{
        background: {ACCENT} !important;
        border: 1px solid {ACCENT} !important;
        color: #ffffff !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
    }}
    .stButton > button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {{
        background: {ACCENT_HOVER} !important;
        border-color: {ACCENT_HOVER} !important;
    }}

    .stButton > button:active,
    [data-testid="stDownloadButton"] > button:active {{
        transform: scale(0.98);
    }}

    .stButton > button:focus-visible,
    [data-testid="stDownloadButton"] > button:focus-visible {{
        box-shadow: {FOCUS_RING} !important;
        outline: none !important;
    }}

    /* ======================================================================
       INPUTS
       ====================================================================== */
    .stTextInput input, .stNumberInput input, .stDateInput input {{ font-variant-numeric: tabular-nums; }}

    /* Dropdown menus */
    [role="option"] {{
        border-radius: 8px !important;
        transition: background-color 120ms {EASE} !important;
    }}
    [role="option"]:hover,
    [role="option"][aria-selected="true"] {{
        background: {BG_RAISED} !important;
    }}

    /* ======================================================================
       SLIDER, PROGRESS
       ====================================================================== */
    .stSlider [role="slider"] {{
        background: {ACCENT} !important;
        border-color: {ACCENT} !important;
        box-shadow: none !important;
    }}
    .stSlider [role="slider"]:focus-visible {{
        box-shadow: {FOCUS_RING} !important;
    }}
    [data-testid="stSliderThumbValue"] {{
        font-family: {MONO} !important;
        font-variant-numeric: tabular-nums;
        color: {TEXT_MUTED} !important;
    }}

    .stProgress > div > div > div > div {{
        background: {ACCENT} !important;
    }}

    /* ======================================================================
       FILE UPLOADER
       ====================================================================== */
    [data-testid="stFileUploaderDropzone"] {{
        background: {BG_CARD} !important;
        border: 1px dashed {HAIRLINE_STRONG} !important;
        border-radius: 12px !important;
        transition: border-color 150ms {EASE} !important;
    }}
    [data-testid="stFileUploaderDropzone"]:hover {{
        border-color: rgba(138, 174, 245, 0.5) !important;
    }}

    /* ======================================================================
       SURFACES: EXPANDER, ALERT, DIALOG
       ====================================================================== */
    [data-testid="stExpander"] details {{
        background: {BG_CARD} !important;
        border: 1px solid {HAIRLINE} !important;
        border-radius: 12px !important;
    }}
    [data-testid="stExpander"] summary {{
        border-radius: 12px !important;
        transition: background-color 150ms {EASE} !important;
    }}
    [data-testid="stExpander"] summary:hover {{
        background: {BG_RAISED} !important;
    }}

    [data-testid="stAlert"] > div {{
        background: {BG_CARD} !important;
        border: 1px solid {HAIRLINE} !important;
        border-radius: 12px !important;
        color: {TEXT_PRIMARY} !important;
    }}

    [data-testid="stAlertContainer"] {{ padding: 8px 14px !important; min-height: 0 !important; }}
    [data-testid="stAlertContainer"] p {{ font-size: 0.875rem; line-height: 1.45; }}

    div[role="dialog"] {{
        background: {BG_PAGE} !important;
        border: 1px solid {HAIRLINE} !important;
        border-radius: 16px !important;
    }}

    /* ======================================================================
       TEXT ROLES
       ====================================================================== */
    hr {{
        border: none !important;
        border-top: 1px solid {HAIRLINE} !important;
        margin: 24px 0 !important;
    }}

    [data-testid="stCaptionContainer"] {{ opacity: 1 !important; }}
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {{
        color: {TEXT_MUTED} !important;
    }}
    [data-testid="stCaptionContainer"] p {{ font-size: 0.8125rem; line-height: 1.5; }}

    [data-testid="stTooltipIcon"] svg {{
        color: {TEXT_MUTED} !important;
    }}

    .stApp a {{
        color: {ACCENT_INK} !important;
        text-decoration: none;
    }}
    .stApp a:hover {{
        text-decoration: underline;
    }}

    .stApp strong {{
        font-weight: 600;
    }}

    /* Quiet note block, used for the subsampling note in the sidebar */

    /* Statistics table: labels left, tabular mono figures right */
    table.lab-stats {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
        border: none !important;
    }}
    table.lab-stats td {{
        border: none !important;
        border-top: 1px solid {HAIRLINE} !important;
        padding: 6px 0 !important;
        color: {TEXT_SECONDARY} !important;
        background: transparent !important;
    }}
    table.lab-stats tr:first-child td {{ border-top: none !important; }}
    /* Sidebar logo: a button drawn as the logo, lifted into the header row next to the collapse arrow */
    [data-testid="stSidebarContent"] {{ position: relative; }}
    [data-testid="stSidebarHeader"] {{ min-height: 84px; }}
    .st-key-sb_logo {{ position: absolute; top: 16px; left: 24px; width: 144px; z-index: 2; }}
    section[data-testid="stSidebar"] .st-key-sb_logo button,
    section[data-testid="stSidebar"] .st-key-sb_logo button:hover,
    section[data-testid="stSidebar"] .st-key-sb_logo button:focus,
    section[data-testid="stSidebar"] .st-key-sb_logo button:active {{
        width: 144px; height: 59px; min-height: 0; padding: 0;
        border: none !important; border-radius: 4px; transform: none !important;
        background: transparent url('app/static/logo.png?v=2') left center / contain no-repeat !important;
        color: transparent !important; box-shadow: none !important;
    }}
    section[data-testid="stSidebar"] .st-key-sb_logo button p {{ font-size: 0 !important; }}
    section[data-testid="stSidebar"] .st-key-sb_logo button:hover {{ opacity: 0.85; }}
    section[data-testid="stSidebar"] .st-key-sb_logo button:focus-visible {{ box-shadow: {FOCUS_RING} !important; }}
    /* The same logo in the top-left corner while the sidebar is collapsed */
    .st-key-main_logo {{ display: none; }}
    .stApp:has(section[data-testid="stSidebar"][data-collapsed="true"]) .st-key-main_logo {{
        display: block; position: fixed; top: 11px; left: 58px; width: 96px; z-index: 999991;
    }}
    .stApp:has(section[data-testid="stSidebar"][data-collapsed="true"]) .block-container {{ padding-top: 60px !important; }}
    .st-key-main_logo button, .st-key-main_logo button:hover,
    .st-key-main_logo button:focus, .st-key-main_logo button:active {{
        width: 96px; height: 39px; min-height: 0; padding: 0;
        border: none !important; border-radius: 4px; transform: none !important;
        background: transparent url('app/static/logo.png?v=2') left center / contain no-repeat !important;
        color: transparent !important; box-shadow: none !important;
    }}
    .st-key-main_logo button p {{ font-size: 0 !important; }}
    .st-key-main_logo button:hover {{ opacity: 0.85; }}
    .st-key-main_logo button:focus-visible {{ box-shadow: {FOCUS_RING} !important; }}
    table.lab-stats td span.word {{ font-family: "Source Sans", "Source Sans Pro", sans-serif; }}
    table.lab-stats td:last-child {{
        text-align: right;
        font-family: {MONO};
        font-variant-numeric: tabular-nums;
        color: {TEXT_PRIMARY} !important;
    }}

    /* ======================================================================
       LAYOUT
       ====================================================================== */
    .block-container {{
        max-width: 1600px !important;
        padding: 20px 32px 64px 32px !important;
    }}
    [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{ gap: 0.75rem; }}
    [data-testid="stHorizontalBlock"] {{
        gap: 16px !important;
    }}

    ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{
        background: rgba(237, 237, 237, 0.12);
        border-radius: 4px;
    }}
    ::-webkit-scrollbar-thumb:hover {{
        background: rgba(237, 237, 237, 0.2);
    }}

    /* ======================================================================
       DATA FORM
       ====================================================================== */
    .lede {{
        font-size: 1rem;
        line-height: 1.6;
        color: {TEXT_SECONDARY};
        margin: -4px 0 20px 0;
    }}
    .form-step {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1rem;
        font-weight: 500;
        color: {TEXT_PRIMARY};
        margin: 28px 0 8px 0;
    }}
    .form-step-n {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 22px;
        height: 22px;
        border-radius: 50%;
        border: 1px solid {HAIRLINE_STRONG};
        font-family: {MONO};
        font-size: 0.75rem;
        color: {TEXT_SECONDARY};
    }}
    .form-note {{
        text-align: center;
        margin-top: 8px;
        font-size: 0.8125rem;
        color: {TEXT_MUTED};
    }}
    .ack {{
        margin-top: 48px;
        padding-top: 16px;
        border-top: 1px solid {HAIRLINE};
        text-align: center;
        font-size: 0.8125rem;
        line-height: 1.5;
        color: {TEXT_MUTED};
    }}
    .ack a {{
        display: block;
        margin-top: 4px;
    }}
    .ack .author {{
        margin: 36px 0 0;
    }}
    .ack .author a {{
        display: inline;
    }}
    [data-testid="stMarkdownContainer"]:has(.load-item), [data-testid="stMarkdownContainer"]:has(.loaded-banner) {{ margin-bottom: 0 !important; }}
    .load-item {{
        padding: 6px 0;
        font-size: 0.875rem;
        color: {TEXT_PRIMARY};
    }}
    .sidebar-author {{
        margin-top: 14px;
        padding-top: 12px;
        border-top: 1px solid {HAIRLINE};
        font-size: 0.8125rem;
        color: {TEXT_MUTED};
    }}

    /* Sidebar: compact section labels, a card for the loaded request */
    .sb-label {{
        font-size: 0.6875rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        margin: 14px 0 6px 0;
        padding-top: 10px;
        border-top: 1px solid {HAIRLINE};
    }}
    .sb-label.first {{ border-top: none; padding-top: 0; margin-top: 4px; }}
    .sb-card {{
        font-size: 0.8125rem;
        line-height: 1.5;
        color: {TEXT_SECONDARY};
        padding: 8px 10px;
        border: 1px solid {HAIRLINE};
        border-radius: 8px;
        background: {BG_CARD};
        margin-bottom: 16px;
    }}
    .sb-card b {{ color: {TEXT_PRIMARY}; font-weight: 600; }}
    .sb-card .mono {{ font-family: {MONO}; font-size: 0.75rem; }}
    .sb-card .sb-item {{ margin-top: 6px; padding-top: 6px; border-top: 1px solid {HAIRLINE}; line-height: 1.4; }}
    .stButton button:disabled {{ opacity: 0.4 !important; cursor: not-allowed; }}
    /* Color scale as a strip, line colors as chips beside it */
    .palette-swatch {{ display: flex; gap: 4px; height: 10px; margin: -2px 0 14px 0; }}
    .palette-swatch span {{ flex: 1; border-radius: 3px; }}
    .palette-swatch i {{ width: 10px; border-radius: 3px; border: 1px solid {HAIRLINE_STRONG}; }}

    /* Title of a page with a button beside it; the bar that chooses a plot stays in view */
    [data-testid="stHeader"] {{ pointer-events: none; }}
    [data-testid="stHeader"] * {{ pointer-events: auto; }}
    [data-testid="stHeader"], [data-testid="stToolbar"] {{ background: transparent !important; }}
    [data-testid="stLayoutWrapper"]:has(> .st-key-plot_bar .st-key-plot_tabs) {{ position: sticky; top: 0; z-index: 100; }}
    .st-key-plot_bar {{ background: {BG_PAGE}; }}
    .st-key-plot_bar:has(.st-key-plot_tabs) {{ border-bottom: 1px solid {HAIRLINE}; }}
    .st-key-plot_tabs {{ padding: 8px 0 10px; }}
    .st-key-plot_head {{ min-height: 40px; }}
    .st-key-plot_head h3 {{ padding: 4px 0 !important; margin: 0 !important; }}
    .st-key-plot_head [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
    [class*="st-key-halves_"] > [data-testid="stLayoutWrapper"] {{ flex: 1 1 330px !important; min-width: min(330px, 100%); }}
    [class*="st-key-halves_"] > [data-testid="stLayoutWrapper"]:last-child {{ flex-basis: 400px !important; min-width: min(400px, 100%); }}
    /* Limits of a box, shown while it is in use. The note takes no room, so the box lines up with its neighbors */
    [class*="st-key-lim_"] {{ position: relative; overflow: visible !important; }}
    [class*="st-key-lim_"], [class*="st-key-lim_"] [data-testid="stVerticalBlock"] {{ gap: 0 !important; }}
    [class*="st-key-lim_"] [data-testid="stElementContainer"]:has(.lim-pop) {{ position: static; height: 0; min-height: 0; }}
    .lim-pop {{
        display: none; position: absolute; top: calc(100% + 4px); left: 0; z-index: 1000; padding: 5px 9px;
        background: {BG_RAISED}; border: 1px solid {HAIRLINE_STRONG}; border-radius: 6px; font-size: 0.75rem;
        line-height: 1.3; color: {TEXT_PRIMARY}; white-space: nowrap; box-shadow: 0 6px 16px rgba(0, 0, 0, 0.45);
    }}
    [class*="st-key-lim_"]:focus-within .lim-pop {{ display: block; }}
    [class*="st-key-fs_"] [data-testid="stExpanderDetails"], [class*="st-key-fs_"] [data-testid="stExpander"] details {{ overflow: visible !important; }}
    [class*="st-key-lim_plain"] [data-testid="stNumberInputStepDown"],
    [class*="st-key-lim_plain"] [data-testid="stNumberInputStepUp"] {{ display: none; }}
    /* Rows of controls: one line for the labels, 40 px for every box and button */
    [class*="st-key-bar_"] [data-testid="stWidgetLabel"] p {{ white-space: nowrap; }}
    [class*="st-key-bar_"] [data-testid="stButtonGroup"] button:not([aria-label^="Help"]), [class*="st-key-bar_"] [data-testid="stPopover"] button,
    [class*="st-key-fs_"] [data-testid="stExpanderDetails"] .stButton button {{ min-height: 40px !important; height: 40px; }}
    [class*="st-key-bar_"] > [data-testid="stElementContainer"] > [data-testid="stCheckbox"] {{
        min-height: 40px; justify-content: center; margin-bottom: 0;
    }}
    /* The help icon stands next to its label everywhere */
    [data-testid="stWidgetLabel"] {{ min-height: 24px; }}
    [data-testid="stWidgetLabel"] > div:has(> .stTooltipIcon) {{ flex: 0 0 auto; margin-left: 6px; }}
    /* Fitted ranges beside a spectrum, positions beside the orbits */
    table.lab-fits, table.lab-place {{ width: 100%; border-collapse: collapse; border: none !important; font-size: 0.875rem; }}
    table.lab-fits th, table.lab-place th {{
        text-align: right; font-weight: 500; font-size: 0.75rem; color: {TEXT_MUTED}; border: none !important;
        border-bottom: 1px solid {HAIRLINE_STRONG} !important; padding: 0 0 6px 8px !important;
    }}
    table.lab-fits th:first-child {{ text-align: left; padding-left: 0 !important; }}
    table.lab-fits td, table.lab-place td {{
        border: none !important; border-bottom: 1px solid {HAIRLINE} !important; padding: 7px 0 7px 8px !important;
        vertical-align: top; text-align: right; font-family: {MONO}; font-variant-numeric: tabular-nums;
    }}
    table.lab-fits td:first-child, table.lab-place td:first-child {{
        text-align: left; padding-left: 0 !important; color: {TEXT_SECONDARY}; font-family: inherit;
    }}
    table.lab-place td.word {{ font-family: inherit; }}
    table.lab-fits td:last-child {{ white-space: nowrap; }}
    table.lab-fits i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; }}
    table.lab-fits small {{ display: block; margin: 2px 0 0 18px; color: {TEXT_MUTED}; font-size: 0.75rem; line-height: 1.45; }}
    table.lab-place small {{ color: {TEXT_MUTED}; font-size: 0.75rem; }}
    [class*="st-key-beside_"] {{ min-width: 270px; }}
    [data-testid="stLayoutWrapper"]:has(> [class*="st-key-beside_"]) {{ align-self: flex-start; }}
    table.lab-units td:last-child span {{ color: {TEXT_MUTED}; display: inline-block; min-width: 3.2em; text-align: left; }}
    table.lab-place th:first-child {{ text-align: left; padding-left: 0 !important; }}
    table.lab-checks td.yes {{ color: #5bb98b; }}
    table.lab-checks td.no {{ color: #e5a54b; }}
    .st-key-download_list [data-testid="stDownloadButton"] button {{
        min-height: 30px !important; padding: 0 8px !important; justify-content: flex-start; background: transparent !important;
        border-color: transparent !important; box-shadow: none !important;
    }}
    .st-key-download_list [data-testid="stDownloadButton"] button:hover {{ background: {BG_RAISED} !important; }}

    /* A figure and its settings: one surface, no boxes around it */
    [data-testid="stPlotlyChart"] {{ border-radius: 8px; overflow: hidden; }}
    [class*="st-key-fs_"] [data-testid="stExpander"] details,
    [class*="st-key-quiet_"] details {{ background: transparent !important; border: none !important; }}
    [class*="st-key-fs_"] [data-testid="stExpander"] summary,
    [class*="st-key-quiet_"] summary {{ background: transparent !important; }}
    [class*="st-key-fs_"] summary p, [class*="st-key-quiet_"] summary p {{ font-size: 0.875rem; color: {TEXT_SECONDARY}; }}
    [class*="st-key-fs_"] summary:hover p, [class*="st-key-quiet_"] summary:hover p {{ color: {TEXT_PRIMARY}; }}
    [class*="st-key-fs_"] [data-testid="stExpander"] {{ margin-top: 6px; }}
    [class*="st-key-fs_"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
    [class*="st-key-fs_"] summary *, [class*="st-key-quiet_"] summary * {{ opacity: 1 !important; }}
    .stButton > button[kind="tertiary"] {{
        background: transparent !important; border-color: transparent !important; box-shadow: none !important;
        padding: 0 4px !important; color: {TEXT_SECONDARY} !important;
    }}
    .stButton > button[kind="tertiary"]:hover {{ color: {TEXT_PRIMARY} !important; }}
    [class*="st-key-fs_"] [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {{ gap: 0.4rem; }}
    [class*="st-key-fs_"] [data-testid="stWidgetLabel"] p {{ font-size: 0.8125rem; color: {TEXT_SECONDARY}; }}
    /* Plasma parameters: every row is a button that plots the parameter */
    [class*="st-key-pp_rows"] {{ gap: 0 !important; margin-bottom: 8px; }}
    [class*="st-key-pp_rows"] [data-testid="stHorizontalBlock"] {{
        border-bottom: 1px solid {HAIRLINE}; min-height: 28px; align-items: center;
    }}
    [class*="st-key-pp_rows"] button {{ min-height: 1.6rem !important; padding: 0 0.45rem !important; text-align: left; }}
    [class*="st-key-pp_rows"] button[kind="tertiary"]:hover {{ text-decoration: underline; }}
    [class*="st-key-pp_rows"] button p {{ font-size: 0.8125rem; white-space: nowrap; overflow: visible; }}
    [class*="st-key-pp_rows"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
    .pp-value {{ white-space: nowrap; font-family: {MONO}; font-size: 0.8125rem; color: {TEXT_PRIMARY}; text-align: right; }}
    .pp-value span {{ color: {TEXT_MUTED}; display: inline-block; min-width: 3.2em; text-align: left; }}
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 0.45rem; }}
    section[data-testid="stSidebar"] .stButton button {{ min-height: 2.1rem; padding: 0.2rem 0.6rem; }}
    [data-testid="stSidebarNav"] {{ padding-top: 0.25rem; }}
    [data-testid="stSidebarNavItems"] {{ padding-bottom: 0.25rem; }}
    [data-testid="stNavSectionHeader"] {{
        font-size: 0.6875rem !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {TEXT_MUTED} !important;
        margin-top: 0.35rem !important;
        padding-top: 0 !important;
    }}
    [data-testid="stSidebarNavLink"] {{ min-height: 1.9rem; padding-top: 0.1rem; padding-bottom: 0.1rem; }}
    [data-testid="stSidebarNavLink"] span {{ font-size: 0.875rem; }}
    [data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {ACCENT_WASH} !important; }}

    /* Banner on the data form when data are already loaded */
    .loaded-banner {{
        font-size: 0.875rem;
        color: {TEXT_SECONDARY};
        padding: 8px 12px;
        border: 1px solid {HAIRLINE};
        border-left: 3px solid {ACCENT};
        border-radius: 8px;
        background: {BG_CARD};
    }}
    .loaded-banner span {{ color: {ACCENT_INK}; font-weight: 600; margin-right: 6px; }}

    /* Group headers in statistics tables */
    table.lab-stats tr.grp td {{
        color: {TEXT_MUTED} !important;
        font-family: inherit !important;
        text-align: left !important;
        font-size: 0.6875rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding-top: 12px !important;
        border-top: none !important;
    }}

    /* ======================================================================
       MISSION INFO DIALOG
       ====================================================================== */
    .mission-lede {{
        max-width: 48rem;
        font-size: 1rem;
        line-height: 1.6;
        color: {TEXT_SECONDARY};
        margin: 0 0 24px 0;
    }}
    .mission-lede strong {{
        color: {TEXT_PRIMARY};
        font-weight: 500;
    }}

    .mission-figure {{
        background: {BG_CARD};
        border: 1px solid {HAIRLINE};
        border-radius: 12px;
        padding: 16px 20px;
        height: 100%;
    }}
    .mission-figure .value {{
        font-family: {MONO};
        font-variant-numeric: tabular-nums;
        font-size: 1.75rem;
        line-height: 1;
        font-weight: 500;
        color: {TEXT_PRIMARY};
        margin-bottom: 8px;
    }}
    .mission-figure .value .unit {{
        font-size: 1rem;
        color: {TEXT_SECONDARY};
        margin-left: 4px;
    }}
    .mission-figure .label {{
        font-size: 0.8125rem;
        line-height: 1.4;
        color: {TEXT_SECONDARY};
    }}

    .mission-section {{
        background: {BG_CARD};
        border: 1px solid {HAIRLINE};
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }}
    .mission-section h4 {{
        font-size: 0.9375rem !important;
        font-weight: 500 !important;
        color: {TEXT_PRIMARY} !important;
        margin: 0 0 12px 0 !important;
        padding: 0 !important;
    }}
    .mission-section ul {{
        list-style: none;
        margin: 0;
        padding: 0;
    }}
    .mission-section li {{
        font-size: 0.875rem;
        line-height: 1.5;
        color: {TEXT_SECONDARY};
        padding: 8px 0;
        margin: 0;
        border-top: 1px solid {HAIRLINE};
    }}
    .mission-section li:first-child {{
        border-top: none;
        padding-top: 0;
    }}
    .mission-section li strong {{
        color: {TEXT_PRIMARY};
        font-weight: 500;
    }}
    .mission-section li a {{
        display: block;
        margin-top: 4px;
        font-family: {MONO};
        font-size: 0.75rem;
        color: {TEXT_MUTED} !important;
    }}
    .mission-section li a:hover {{
        color: {ACCENT_INK} !important;
    }}
    .mission-section .grid-2 {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        column-gap: 24px;
    }}
    .mission-section .grid-2 li:nth-child(-n+2) {{
        border-top: none;
        padding-top: 0;
    }}

    .mission-diagrams {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 16px;
        margin: 16px 0 0 0;
    }}
    .mission-diagrams figure {{
        margin: 0 0 16px 0;
        display: flex;
        flex-direction: column;
    }}
    .mission-svg {{
        width: 100%;
        height: auto;
        display: block;
        font-family: inherit;
    }}
    .mission-section figcaption {{
        margin-top: 12px;
        font-size: 0.8125rem;
        line-height: 1.5;
        color: {TEXT_MUTED};
    }}
    .mission-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
    }}
    .mission-table th {{
        text-align: left;
        font-weight: 500;
        font-size: 0.8125rem;
        color: {TEXT_MUTED};
        padding: 0 12px 8px 0;
        border-bottom: 1px solid {HAIRLINE_STRONG};
    }}
    .mission-table td {{
        padding: 8px 12px 8px 0;
        color: {TEXT_SECONDARY};
        border-bottom: 1px solid {HAIRLINE};
        vertical-align: top;
    }}
    .mission-table tr:last-child td {{
        border-bottom: none;
    }}
    .mission-table td:first-child {{
        color: {TEXT_PRIMARY};
        font-weight: 500;
        white-space: nowrap;
    }}
    .mission-table td:nth-child(3),
    .mission-table td:nth-child(4) {{
        font-family: {MONO};
        font-size: 0.8125rem;
        white-space: nowrap;
    }}
    @media (max-width: 720px) {{
        .mission-diagrams, .mission-section .grid-2 {{
            grid-template-columns: 1fr;
        }}
    }}

    [data-testid="stImageCaption"],
    [data-testid="caption"] {{
        color: {TEXT_MUTED} !important;
        font-size: 0.8125rem !important;
    }}
    </style>
    """


def apply_custom_css():
    """Apply the theme to the page."""
    st.markdown(_get_cached_css(), unsafe_allow_html=True)

