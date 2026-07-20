from __future__ import annotations

from loan_ai.dashboard.theme import DARK, LIGHT, decision_color, inject_css, plotly_template


def test_plotly_template_matches_theme_mode() -> None:
    assert plotly_template(LIGHT) == "plotly_white"
    assert plotly_template(DARK) == "plotly_dark"


def test_decision_color_known_labels_are_distinct() -> None:
    approval = decision_color("Automatic Approval")
    rejection = decision_color("Automatic Rejection")
    human = decision_color("Human Review")
    senior = decision_color("Senior Expert Review")

    assert len({approval, rejection, human, senior}) == 4


def test_decision_color_unknown_label_falls_back_to_neutral() -> None:
    from loan_ai.dashboard.theme import BRAND_COLORS

    assert decision_color("Something Unexpected") == BRAND_COLORS["neutral"]


def test_inject_css_returns_theme_specific_style_block() -> None:
    light_css = inject_css(LIGHT)
    dark_css = inject_css(DARK)

    assert "<style>" in light_css
    assert light_css != dark_css
