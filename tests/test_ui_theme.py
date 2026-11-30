"""Design tokens and stylesheet for the light and dark themes."""

import re
import tomllib
from pathlib import Path

import pytest

from revpilot.ui import theme

ROOT = Path(__file__).resolve().parent.parent


def test_both_palettes_define_the_same_tokens() -> None:
    assert theme.PALETTES["light"].keys() == theme.PALETTES["dark"].keys()


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_stylesheet_has_no_unfilled_tokens(mode: str) -> None:
    css = theme.css(theme.PALETTES[mode])  # type: ignore[index]
    tokens = set(re.findall(r"\{([a-z_0-9]+)\}", theme._CSS))
    assert tokens <= theme.PALETTES[mode].keys()  # type: ignore[index]
    assert not re.search(r"\{[a-z_0-9]+\}", css)


def test_config_defines_light_and_dark_themes_matching_the_palettes() -> None:
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    for mode in ("light", "dark"):
        section = config["theme"][mode]
        palette = theme.PALETTES[mode]  # type: ignore[index]
        assert section["primaryColor"] == palette["brand"]
        assert section["backgroundColor"] == palette["bg"]
        assert section["textColor"] == palette["text"]
        assert len(section["chartSequentialColors"]) == 10


def test_mode_defaults_to_light_outside_a_browser() -> None:
    assert theme.mode() == "light"
    assert theme.C.brand == theme.PALETTES["light"]["brand"]
    with pytest.raises(AttributeError):
        _ = theme.C.not_a_token


def test_logo_assets_exist() -> None:
    for name in ("logo_light.svg", "logo_dark.svg", "icon.svg"):
        assert (ROOT / "frontend" / "assets" / name).stat().st_size > 0
