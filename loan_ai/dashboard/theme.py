"""Visual identity: brand colors, injected CSS, and the matching Plotly template.

Streamlit does not expose a reliable, version-stable API for reading the
viewer's active light/dark theme, so this module implements its own
explicit toggle (``st.session_state.theme_mode``, set from the sidebar) --
every card, chart, and gauge in this dashboard reads from that single flag,
so the whole UI (custom CSS *and* Plotly figures) stays consistent, even
though it is independent of Streamlit's own native theme switch.

Palette: a deep navy (trust, stability) paired with a single teal accent
(calls to action, highlights) on neutral slate surfaces, with color used
functionally -- red reserved for rejection/errors, green for approval/
success -- per common fintech UI conventions. ``.streamlit/config.toml``
mirrors the accent as Streamlit's native ``primaryColor`` so built-in
widgets (buttons, toggles, sliders) match the custom CSS below. The light
canvas is a visibly toned slate, not `#FFFFFF` -- a stark white page (with
white cards on top) reads as flat/clinical and was a specific complaint;
2026 dashboard UI guidance likewise moves away from clinical pure white
toward soft, toned neutrals for exactly this reason.
"""

from __future__ import annotations

LIGHT = "light"
DARK = "dark"

BRAND_COLORS = {
    "primary": "#0B2E4E",  # deep navy -- headings, primary chart series
    "primary_light": "#1E5F8C",  # lighter navy -- secondary accents, hover states
    "accent": "#0E9488",  # teal -- calls to action, highlights (matches config.toml)
    "success": "#15803D",
    "warning": "#B45309",
    "danger": "#B91C1C",
    "neutral": "#64748B",
    "info": "#1D4ED8",
}

_STATE_COLORS = {
    "Automatic Approval": BRAND_COLORS["success"],
    "Automatic Rejection": BRAND_COLORS["danger"],
    "Human Review": BRAND_COLORS["warning"],
    "Senior Expert Review": "#6D28D9",
    "Approved": BRAND_COLORS["success"],
    "Rejected": BRAND_COLORS["danger"],
}


def decision_color(label: str) -> str:
    """Consistent color for a prediction/decision-state label across the whole app."""
    return _STATE_COLORS.get(label, BRAND_COLORS["neutral"])


def plotly_template(theme_mode: str) -> str:
    """The Plotly built-in template name matching the current theme mode."""
    return "plotly_dark" if theme_mode == DARK else "plotly_white"


def _css(theme_mode: str) -> str:
    if theme_mode == DARK:
        bg = "#0B1220"
        card_bg = "#141B2D"
        text = "#E5E9F0"
        subtext = "#94A3B8"
        border = "#243049"
    else:
        # A visibly toned slate canvas, not stark/clinical white -- cards (pure white)
        # read as distinct surfaces against it instead of the whole page blending flat.
        bg = "#EBF0F6"
        card_bg = "#FFFFFF"
        text = "#0F172A"
        subtext = "#64748B"
        border = "#D7E0EA"

    return f"""
<style>
:root {{
    --lds-bg: {bg};
    --lds-card-bg: {card_bg};
    --lds-text: {text};
    --lds-subtext: {subtext};
    --lds-border: {border};
    --lds-primary: {BRAND_COLORS["primary"]};
    --lds-accent: {BRAND_COLORS["accent"]};
}}
.stApp {{
    background-color: var(--lds-bg);
    color: var(--lds-text);
}}
/* Streamlit's own free-floating text (markdown, captions, widget labels,
   metrics) doesn't inherit our custom theme automatically -- it keeps
   Streamlit's default (light-theme) text color, which goes invisible
   against a dark .stApp background. Force it to follow our toggle
   explicitly -- but ONLY these specific containers, never a generic
   p/span/label tag selector: those also match text *inside* native widgets
   (buttons, etc.) that keep their own fixed-light background regardless of
   this toggle, which previously made button labels unreadable too. */
[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {{
    color: var(--lds-text) !important;
}}
/* st.dataframe renders its cells via a canvas-based grid component that
   reads Streamlit's static native theme (always light here), not this
   injected CSS -- its text stays dark no matter what. Keep its container on
   a light background always, so that always-dark text stays legible instead
   of turning into dark-on-dark when the page around it goes dark. */
[data-testid="stDataFrame"] {{
    background-color: #FFFFFF;
    border-radius: 8px;
}}
/* The sidebar keeps Streamlit's own native (always-light) background
   regardless of our dark/light toggle -- it is not part of .stApp's
   background override above. The broad text-color rule still applies
   inside it, though, so in dark mode it was forcing near-white text onto
   that still-light background (invisible). Pin the sidebar's text back to
   a fixed dark color, independent of theme_mode. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] label {{
    color: #0F172A !important;
}}
/* st.info/success/warning/error alert boxes: same category of risk -- their
   tinted background comes from Streamlit's fixed native theme, not this
   toggle, so it stays light regardless of dark mode. Pin their text dark
   too, pre-emptively (same bug class already found in the sidebar and
   buttons). */
[data-testid="stAlertContainer"],
[data-testid="stAlertContainer"] p,
[data-testid="stAlertContainer"] span {{
    color: #0F172A !important;
}}
h1, h2, h3, h4 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue",
        Arial, sans-serif;
    color: var(--lds-text);
    letter-spacing: -0.01em;
}}
.lds-card {{
    background-color: var(--lds-card-bg);
    border: 1px solid var(--lds-border);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
    transition: box-shadow 0.15s ease, border-color 0.15s ease;
}}
.lds-card:hover {{
    border-color: var(--lds-accent);
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.10);
}}
.lds-metric-label {{
    font-size: 0.80rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--lds-subtext);
    margin-bottom: 0.2rem;
}}
.lds-metric-value {{
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--lds-text);
}}
.lds-metric-caption {{
    font-size: 0.82rem;
    color: var(--lds-subtext);
}}
.lds-badge {{
    display: inline-block;
    padding: 0.28rem 0.85rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.9rem;
    letter-spacing: 0.01em;
    color: white;
}}
.lds-section-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--lds-text);
    margin: 0.4rem 0 0.6rem 0;
    border-left: 4px solid var(--lds-accent);
    padding-left: 0.6rem;
}}
.lds-chat-bubble-user {{
    background-color: var(--lds-primary);
    color: white;
    padding: 0.6rem 0.9rem;
    border-radius: 14px 14px 2px 14px;
    margin: 0.3rem 0;
    max-width: 80%;
    margin-left: auto;
}}
.lds-chat-bubble-assistant {{
    background-color: var(--lds-card-bg);
    border: 1px solid var(--lds-border);
    color: var(--lds-text);
    padding: 0.6rem 0.9rem;
    border-radius: 14px 14px 14px 2px;
    margin: 0.3rem 0;
    max-width: 80%;
}}
</style>
"""


def inject_css(theme_mode: str) -> str:
    """Return the CSS block for the given theme mode (caller renders it with st.markdown)."""
    return _css(theme_mode)
