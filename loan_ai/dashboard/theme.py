"""Visual identity: brand colors, injected CSS, and the matching Plotly template.

Streamlit does not expose a reliable, version-stable API for reading the
viewer's active light/dark theme, so this module implements its own
explicit toggle (``st.session_state.theme_mode``, set from the sidebar) --
every card, chart, and gauge in this dashboard reads from that single flag,
so the whole UI (custom CSS *and* Plotly figures) stays consistent, even
though it is independent of Streamlit's own native theme switch.
"""

from __future__ import annotations

LIGHT = "light"
DARK = "dark"

BRAND_COLORS = {
    "primary": "#1f4e8c",
    "primary_light": "#3b6fb0",
    "success": "#1e8e5a",
    "warning": "#c98a1d",
    "danger": "#c0392b",
    "neutral": "#6b7280",
    "info": "#2563a8",
}

_STATE_COLORS = {
    "Automatic Approval": BRAND_COLORS["success"],
    "Automatic Rejection": BRAND_COLORS["danger"],
    "Human Review": BRAND_COLORS["warning"],
    "Senior Expert Review": "#8e44ad",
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
        bg = "#111827"
        card_bg = "#1c2536"
        text = "#e5e7eb"
        subtext = "#9ca3af"
        border = "#2d3748"
    else:
        bg = "#f7f9fc"
        card_bg = "#ffffff"
        text = "#1a202c"
        subtext = "#5b6472"
        border = "#e5e9f0"

    return f"""
<style>
:root {{
    --lds-bg: {bg};
    --lds-card-bg: {card_bg};
    --lds-text: {text};
    --lds-subtext: {subtext};
    --lds-border: {border};
    --lds-primary: {BRAND_COLORS["primary"]};
}}
.stApp {{
    background-color: var(--lds-bg);
}}
h1, h2, h3, h4 {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: var(--lds-text);
    letter-spacing: -0.01em;
}}
.lds-card {{
    background-color: var(--lds-card-bg);
    border: 1px solid var(--lds-border);
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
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
    color: white;
}}
.lds-section-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--lds-text);
    margin: 0.4rem 0 0.6rem 0;
    border-left: 4px solid var(--lds-primary);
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
