"""Design system for the Streamlit frontend: light/dark tokens, global CSS, the appearance
switcher and chart colours.

Base colours (backgrounds, text, widgets, chart series) live in `.streamlit/config.toml`
under `[theme.light]` and `[theme.dark]`, so Streamlit itself renders both modes. This module
adds what config can't express (cards, hero banners, pills, hover states) using the same
tokens, picked by the viewer's active theme (`st.context.theme.type`).

Streamlit remembers the chosen theme in the browser's localStorage under
`stActiveTheme-<page path>-v2` with the value "Light", "Dark" or "System". The sidebar switcher
writes that key for every page and reloads, which is the same thing the built-in
⋮ > Settings menu does, but visible and applied to all pages at once.
"""

import html
import json
from typing import Any, Literal

import streamlit as st

Mode = Literal["light", "dark"]

PALETTES: dict[Mode, dict[str, str]] = {
    "light": {
        "brand": "#4f46e5",
        "brand_2": "#7c3aed",
        "brand_soft": "#c7d2fe",
        "brand_fill": "rgba(79,70,229,0.14)",
        "brand_tint": "rgba(79,70,229,0.08)",
        "accent": "#06b6d4",
        "good": "#16a34a",
        "bad": "#dc2626",
        "warn": "#d97706",
        "muted": "#94a3b8",
        "neutral": "#cbd5e1",
        "ink": "#172033",
        "bg": "#f8fafc",
        "surface": "#ffffff",
        "surface_alt": "#f8f9fd",
        "border": "#e2e8f0",
        "text": "#172033",
        "subtext": "#64748b",
        "shadow": "0 1px 2px rgba(15,23,42,0.04), 0 6px 20px rgba(15,23,42,0.06)",
        "shadow_hover": "0 2px 4px rgba(15,23,42,0.06), 0 12px 28px rgba(79,70,229,0.14)",
        "pill_data_bg": "#e7f6ec",
        "pill_data_fg": "#166534",
        "pill_ai_bg": "#eef0ff",
        "pill_ai_fg": "#3730a3",
        "pill_warn_bg": "#fff4e0",
        "pill_warn_fg": "#8a5300",
        "hero": "#4f46e5",
        "button": "#4f46e5",
    },
    "dark": {
        "brand": "#8b8dff",
        "brand_2": "#a78bfa",
        "brand_soft": "#3b3f8f",
        "brand_fill": "rgba(139,141,255,0.20)",
        "brand_tint": "rgba(139,141,255,0.12)",
        "accent": "#22d3ee",
        "good": "#4ade80",
        "bad": "#f87171",
        "warn": "#fbbf24",
        "muted": "#7c869e",
        "neutral": "#3a4560",
        "ink": "#e6e9f2",
        "bg": "#0b1020",
        "surface": "#121933",
        "surface_alt": "#0f1529",
        "border": "#252e48",
        "text": "#e6e9f2",
        "subtext": "#9aa3b8",
        "shadow": "0 1px 2px rgba(0,0,0,0.35), 0 8px 24px rgba(0,0,0,0.30)",
        "shadow_hover": "0 2px 6px rgba(0,0,0,0.4), 0 14px 32px rgba(139,141,255,0.18)",
        "pill_data_bg": "rgba(74,222,128,0.14)",
        "pill_data_fg": "#86efac",
        "pill_ai_bg": "rgba(139,141,255,0.18)",
        "pill_ai_fg": "#c7d2fe",
        "pill_warn_bg": "rgba(251,191,36,0.15)",
        "pill_warn_fg": "#fcd34d",
        "hero": "#25244c",
        "button": "#5b5bf0",
    },
}


def mode() -> Mode:
    """The viewer's active theme; light when it can't be read (e.g. in tests)."""
    try:
        kind = st.context.theme.type
    except Exception:
        kind = None
    return "dark" if kind == "dark" else "light"


class _Colors:
    """Theme-aware colours: `C.brand` is resolved for the current viewer at render time."""

    def __getattr__(self, name: str) -> str:
        try:
            return PALETTES[mode()][name]
        except KeyError:
            raise AttributeError(name) from None


C = _Colors()


# --- Global CSS ------------------------------------------------------------------------

_CSS = """
<style>
/* Layout */
[data-testid="stMainBlockContainer"] { padding-top: 3rem; padding-bottom: 4rem; max-width: 1320px; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"] { display: none; }
h1, h2, h3, h4 { letter-spacing: -0.02em; }
hr { border-color: {border} !important; opacity: 1; }

/* Page header */
.rp-head { display: flex; gap: 1rem; align-items: center; margin: 0 0 1.1rem 0; }
.rp-head-icon {
  flex: none; width: 3.1rem; height: 3.1rem; border-radius: 0.9rem; display: grid; place-items: center;
  font-size: 1.55rem; background: {hero}; box-shadow: 0 8px 22px rgba(79,70,229,0.28);
}
.rp-head h1 { font-size: clamp(1.5rem, 3vw, 1.85rem); line-height: 1.15; margin: 0; padding: 0; font-weight: 800; }
.rp-head p { margin: 0.3rem 0 0 0; color: {subtext}; font-size: 0.95rem; line-height: 1.45; max-width: 980px; }
.rp-eyebrow { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: {brand}; }

/* Hero (home) */
.rp-hero {
  position: relative; overflow: hidden; border-radius: 0.875rem; padding: 1.8rem 2rem; margin-bottom: 1.4rem;
  background: {hero}; color: #fff; box-shadow: {shadow};
}

.rp-hero h1 { color: #fff; font-size: clamp(1.65rem, 3.5vw, 2.15rem); line-height: 1.12; margin: 0.6rem 0 0.5rem 0; font-weight: 800; max-width: 820px; }
.rp-hero p { color: rgba(255,255,255,0.86); font-size: 1.02rem; margin: 0; max-width: 820px; }
.rp-hero-tag {
  display: inline-block; padding: 0.28rem 0.75rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
  background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.28); color: #fff;
}
.rp-hero-stats { display: flex; gap: 2.2rem; flex-wrap: wrap; margin-top: 1.4rem; }
.rp-hero-stats b { display: block; font-size: 1.45rem; font-weight: 800; color: #fff; }
.rp-hero-stats span { font-size: 0.8rem; color: rgba(255,255,255,0.78); }

/* Section titles */
.rp-section { display: flex; align-items: baseline; gap: 0.6rem; margin: 1.6rem 0 0.6rem 0; }
.rp-section h3 { margin: 0; padding: 0; font-size: 1.2rem; font-weight: 700; }
.rp-section span { color: {subtext}; font-size: 0.88rem; }

/* Metric cards */
[data-testid="stMetric"] {
  background: {surface}; border: 1px solid {border}; border-radius: 0.875rem; padding: 0.95rem 1.1rem;
  box-shadow: {shadow}; transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: {shadow_hover}; border-color: {brand_fill}; }
[data-testid="stMetricLabel"] p { font-size: 0.8rem; font-weight: 600; color: {subtext}; }
[data-testid="stMetricLabel"] .stMarkdownEllipsis, [data-testid="stMetricLabel"] .stMarkdownEllipsis p {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.3;
}
.rp-boxed { background: {surface}; box-shadow: {shadow}; border-color: {border} !important; border-radius: 0.875rem !important; }
[data-testid="stMetricValue"] { letter-spacing: -0.02em; font-size: clamp(1.3rem, 1.75vw, 1.85rem) !important; }
[data-testid="stMetricValue"] > div { overflow: visible !important; text-overflow: clip !important; }
[data-testid="stMetricDelta"] { background: {brand_tint} !important; color: {subtext} !important; border-radius: 999px; padding: 0.05rem 0.55rem; }
[data-testid="stMetricDelta"] div { color: {subtext} !important; }

/* Bordered containers, expanders, forms, alerts, tables, charts */
[data-testid="stExpander"] details {
  border-radius: 0.9rem !important; border-color: {border} !important; background: {surface};
}
[data-testid="stExpander"] summary:hover { color: {brand}; }
[data-testid="stForm"] {
  border-radius: 0.875rem; border-color: {border}; background: {surface}; box-shadow: {shadow}; padding: 1.2rem 1.3rem;
}
[data-testid="stAlert"] > div { border-radius: 0.9rem; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 0.9rem; overflow: hidden; }
[data-testid="stPlotlyChart"] {
  background: {surface}; border: 1px solid {border}; border-radius: 0.875rem; padding: 0.4rem 0.5rem; box-shadow: {shadow};
}
[data-testid="stPlotlyChart"] .main-svg { background: transparent !important; }

/* Tabs as pills */
[data-testid="stTabs"] [role="tablist"] {
  gap: 0.35rem; padding: 0.3rem; border-radius: 0.9rem; background: {surface}; border: 1px solid {border};
  box-shadow: {shadow}; width: fit-content; max-width: 100%;
}
[data-testid="stTabs"] [role="tablist"] > div[aria-hidden="true"],
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
[data-testid="stTab"] { border-radius: 0.65rem; padding: 0.35rem 0.85rem; height: auto; border: none; }
[data-testid="stTab"]:hover { background: {brand_tint}; }
[data-testid="stTab"][aria-selected="true"] { background: {brand_fill}; }
[data-testid="stTab"][aria-selected="true"] p { color: {brand}; font-weight: 650; }

/* Buttons */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: {button}; border: none; color: #fff;
  box-shadow: 0 2px 6px rgba(79,70,229,0.18); transition: transform .12s ease, filter .12s ease;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  filter: brightness(1.08); transform: translateY(-1px); color: #fff;
}
[data-testid="stBaseButton-secondary"]:hover { border-color: {brand}; color: {brand}; }
[data-testid="stPageLink"] a { border-radius: 0.6rem; }
[data-testid="stPageLink"] a:hover { background: {brand_tint}; }

/* Sidebar */
[data-testid="stSidebar"] [data-testid="stButtonGroup"] > div { flex-wrap: nowrap; }
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button { min-width: 0; padding-left: 0.35rem; padding-right: 0.35rem; flex: 1 1 0; }
[data-testid="stSidebarNavLink"] { border-radius: 0.6rem; margin: 1px 0; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: {brand_fill}; }
[data-testid="stSidebarNavLink"][aria-current="page"] span { color: {brand}; font-weight: 650; }
[data-testid="stNavSectionHeader"] { text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.7rem; font-weight: 700; color: {subtext}; }

/* Cards and pills used by pages */
.rp-card {
  border: 1px solid {border}; border-radius: 0.875rem; padding: 1rem 1.1rem; background: {surface};
  box-shadow: {shadow}; margin-bottom: 0.6rem;
}
.rp-feature {
  border: 1px solid {border}; border-radius: 0.875rem; padding: 1.05rem 1.15rem 0.6rem 1.15rem; background: {surface};
  box-shadow: {shadow}; height: 100%; transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease;
}
.rp-feature:hover { transform: translateY(-2px); box-shadow: {shadow_hover}; border-color: {brand_fill}; }
.rp-feature .rp-ico {
  width: 2.4rem; height: 2.4rem; border-radius: 0.75rem; display: grid; place-items: center; font-size: 1.2rem;
  background: {brand_tint}; margin-bottom: 0.6rem;
}
.rp-feature h4 { margin: 0 0 0.25rem 0; padding: 0; font-size: 1.02rem; font-weight: 700; }
.rp-feature p { margin: 0; color: {subtext}; font-size: 0.88rem; line-height: 1.45; }
.rp-spotlight {
  border-radius: 1.2rem; padding: 1.3rem 1.5rem; margin: 0.4rem 0 1rem 0; background: {surface};
  border: 1px solid {brand_fill}; box-shadow: {shadow_hover}; position: relative; overflow: hidden;
}
.rp-spotlight::before { content: ""; position: absolute; inset: 0 auto 0 0; width: 5px; background: {hero}; }
.rp-spotlight h3 { margin: 0.2rem 0 0.35rem 0; padding: 0; font-size: 1.3rem; font-weight: 800; }
.rp-spotlight p { margin: 0; color: {subtext}; }
.rp-spotlight q { font-style: italic; color: {text}; }
.rp-pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; margin-right: 4px; }
.rp-data { background: {pill_data_bg}; color: {pill_data_fg}; }
.rp-ai { background: {pill_ai_bg}; color: {pill_ai_fg}; }
.rp-warn { background: {pill_warn_bg}; color: {pill_warn_fg}; }
.rp-legend { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.2rem 0 0.8rem 0; }
.rp-chip {
  display: inline-flex; gap: 0.35rem; align-items: center; padding: 0.22rem 0.65rem; border-radius: 999px;
  font-size: 0.76rem; border: 1px solid {border}; background: {surface}; color: {subtext};
}
.rp-chip b { color: {text}; font-weight: 600; }

@media (max-width: 768px) {
  [data-testid="stMainBlockContainer"] { padding: 3rem 1rem 2rem; }
  .rp-hero { padding: 1.25rem; }
  .rp-hero-stats { gap: 1rem 1.5rem; }
  .rp-section { align-items: start; flex-direction: column; gap: 0.2rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: min(100%, 15rem); }
  [data-testid="stMetric"] { min-width: 0; }
}
@media (prefers-reduced-motion: reduce) {
  [data-testid="stMetric"], .rp-feature, [data-testid="stBaseButton-primary"] { transition: none; }
}
</style>
"""


def css(palette: dict[str, str]) -> str:
    out = _CSS
    for key, value in palette.items():
        out = out.replace("{" + key + "}", value)
    return out


# Bordered `st.container`s have no stable selector, so tag them by their computed border and
# style them as cards. Runs once per browser tab and follows later reruns.
_BOX_SCRIPT = """
<script>
(() => {
  if (window.__rpBoxed) return;
  window.__rpBoxed = true;
  const tag = () => document.querySelectorAll('[data-testid=stMain] [data-testid=stVerticalBlock]')
    .forEach((el) => {
      const s = getComputedStyle(el);
      const boxed = s.borderTopStyle !== 'none' && parseFloat(s.borderTopWidth) > 0;
      el.classList.toggle('rp-boxed', boxed);
    });
  let queued = false;
  new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; tag(); });
  }).observe(document.body, { childList: true, subtree: true });
  tag();
})();
</script>
"""


def apply() -> None:
    """Inject the stylesheet for the viewer's current theme (call once per run)."""
    st.markdown(css(PALETTES[mode()]), unsafe_allow_html=True)
    with st.sidebar:
        st.html(_BOX_SCRIPT, unsafe_allow_javascript=True)


# --- Page building blocks -----------------------------------------------------------------


def page_header(title: str, icon: str, caption: str, eyebrow: str | None = None) -> None:
    eyebrow_html = f"<div class='rp-eyebrow'>{html.escape(eyebrow)}</div>" if eyebrow else ""
    st.markdown(
        f"<div class='rp-head'><div>{eyebrow_html}"
        f"<h1>{html.escape(title)}</h1><p>{html.escape(caption)}</p></div></div>",
        unsafe_allow_html=True,
    )


def section(title: str, note: str = "") -> None:
    note_html = f"<span>{html.escape(note)}</span>" if note else ""
    st.markdown(
        f"<div class='rp-section'><h3>{html.escape(title)}</h3>{note_html}</div>",
        unsafe_allow_html=True,
    )


def feature_card(icon: str, title: str, text: str) -> None:
    st.markdown(
        f"<div class='rp-feature'><h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>",
        unsafe_allow_html=True,
    )


# --- Appearance switcher --------------------------------------------------------------------

_CHOICES = {"light": "Light", "dark": "Dark", "system": "Auto"}
_STORED = {"light": "Light", "dark": "Dark", "system": None}

_SCRIPT = """
<script>
(() => {
  const choice = %(choice)s;
  const pages = %(pages)s;
  const current = %(current)s;
  let base = window.location.pathname;
  if (current && base.endsWith("/" + current)) base = base.slice(0, -current.length);
  if (!base.endsWith("/")) base += "/";
  const keys = new Set(pages.map((p) => `stActiveTheme-${base}${p}-v2`));
  keys.add(`stActiveTheme-${window.location.pathname}-v2`);
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (k && k.startsWith("stActiveTheme-")) keys.add(k);
  }
  keys.forEach((k) => {
    if (choice === null) localStorage.removeItem(k);
    else localStorage.setItem(k, JSON.stringify(choice));
  });
  window.location.reload();
})();
</script>
"""


def _queue_switch() -> None:
    st.session_state["_rp_theme_pending"] = st.session_state.get("rp_theme")


def theme_switcher(page_paths: list[str], current_path: str) -> None:
    """Sidebar Light / Dark / Auto control. Applies to every page and survives reloads."""
    if "rp_theme" not in st.session_state:
        st.session_state["rp_theme"] = mode()
    st.sidebar.segmented_control(
        "Appearance",
        list(_CHOICES),
        format_func=_CHOICES.__getitem__,
        key="rp_theme",
        required=True,
        on_change=_queue_switch,
        width="stretch",
    )
    pending = st.session_state.pop("_rp_theme_pending", None)
    if pending:
        script = _SCRIPT % {
            "choice": json.dumps(_STORED[pending]),
            "pages": json.dumps(page_paths),
            "current": json.dumps(current_path),
        }
        with st.sidebar:
            st.html(script, unsafe_allow_javascript=True)


def plotly_colors() -> dict[str, Any]:
    """Semantic colours for Plotly traces in the current theme."""
    p = PALETTES[mode()]
    return {k: p[k] for k in ("brand", "accent", "good", "bad", "warn", "muted", "neutral", "ink")}
