"""The disclaimer, the data-mode badge, and the page header every page uses.

``render_disclaimer()`` is called at the top of **every** page. No exceptions,
and a test greps for it: ``grep -L "render_disclaimer" app/pages/*.py`` must
return nothing.

The text is read from ``docs/disclaimer.md`` through
:attr:`mypgx.config.Config.disclaimer`, the same single source the README and
every API response read, so the wording cannot drift between surfaces.
"""

from __future__ import annotations

import streamlit as st

from mypgx.config import Config

__all__ = [
    "SAMPLE_BANNER",
    "page_header",
    "render_disclaimer",
    "render_imputation_notice",
    "render_sidebar_badge",
]

#: The red banner shown on every page while ``data_mode`` is ``sample``.
SAMPLE_BANNER = (
    "SYNTHETIC SAMPLE DATA — figures are illustrative, not real population "
    "estimates."
)


def render_disclaimer(cfg: Config, *, expanded: bool = False) -> None:
    """Render the mandatory research disclaimer.

    Parameters
    ----------
    cfg : Config
        Active configuration, from which the text is read.
    expanded : bool, optional
        Show the text open rather than in a collapsed expander. The Methods
        page passes True; everywhere else a collapsed banner keeps the page
        usable while still putting the text one click away on every screen.

    Notes
    -----
    Called first on every page. The collapsed form still renders a visible
    warning line, so no page can be screenshotted without its qualification.
    """
    st.warning(
        "**Research prototype — not medical advice.** "
        "Population-level statistical estimates only; never an individual "
        "genetic diagnosis.",
        icon="⚠️",
    )
    if expanded:
        st.markdown(f"> {cfg.disclaimer}")
    else:
        with st.expander("Read the full research disclaimer"):
            st.markdown(f"> {cfg.disclaimer}")


def render_sidebar_badge(cfg: Config) -> None:
    """Render the persistent sidebar badge naming the data mode.

    Parameters
    ----------
    cfg : Config
        Active configuration.

    Notes
    -----
    In sample mode this is a red banner, not a grey caption. A reader who
    scrolls past the disclaimer still cannot miss that every number on the
    screen is synthetic.
    """
    with st.sidebar:
        if cfg.data_mode == "sample":
            st.error(f"**{SAMPLE_BANNER}**", icon="🧪")
        else:
            st.success(f"**data_mode: {cfg.data_mode}** — real sourced data.", icon="✅")
        st.caption(
            f"seed {cfg.seed} · config {cfg.hash[:12]} · v{cfg.version}"
        )


def page_header(cfg: Config, title: str, subtitle: str = "") -> None:
    """Render a page's title, subtitle and the persistent sidebar badge.

    Parameters
    ----------
    cfg : Config
        Active configuration.
    title : str
        Page title.
    subtitle : str, optional
        One line below it.

    Notes
    -----
    This deliberately does **not** render the disclaimer. Every page calls
    :func:`render_disclaimer` itself, by name, so that
    ``grep -L "render_disclaimer" app/pages/*.py`` is a real check rather than
    one satisfied by a helper three files away. A test runs that grep.
    """
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    render_sidebar_badge(cfg)


def render_imputation_notice(caption: str) -> None:
    """Render the proxy caption beside a chart that used an imputed frequency.

    Parameters
    ----------
    caption : str
        Output of :func:`mypgx.viz.charts.imputation_caption`. Nothing is
        rendered for an empty string.

    Notes
    -----
    The marker on the series says *that* a proxy was used; this says *which*.
    Both are required by the Phase 8 rules, and the second is the one a reader
    needs in order to judge how far to trust the chart.
    """
    if caption.strip():
        st.caption(f":orange[{caption}]")
