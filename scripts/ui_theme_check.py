"""Check the sidebar Appearance switcher in a real headless browser.

    python scripts/ui_theme_check.py [--base-url http://localhost:8501]

Clicks Dark, then Light, then Auto, and checks that the app background changes, that the
choice carries over to another page and that Auto clears the saved choice.
"""

import argparse
import asyncio
import sys

from ui_screenshots import PORT, WIDTH, Page, launch  # type: ignore[import-not-found]

BG = "getComputedStyle(document.querySelector('[data-testid=stApp]')).backgroundColor"
DARK_BG, LIGHT_BG = "rgb(11, 16, 32)", "rgb(248, 250, 252)"


async def click_choice(page: Page, label: str) -> None:
    await page.js(
        "[...document.querySelectorAll('[data-testid=stSidebar] button')]"
        f".find(b => b.innerText.trim().endsWith({label!r})).click()"
    )
    await asyncio.sleep(1.5)
    await page.wait_ready()


async def run(base: str) -> int:
    failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
        failures += 0 if ok else 1

    async with launch() as page:
        await page.call("Page.navigate", url=f"{base}/")
        await page.wait_ready()
        await page.js("localStorage.clear()")
        await page.call("Page.reload")
        await page.wait_ready()
        start = await page.js(BG)
        check("app loads with a theme background", start in (DARK_BG, LIGHT_BG), start)

        await click_choice(page, "Dark")
        check("Dark applies", await page.js(BG) == DARK_BG, await page.js(BG))
        await page.call("Page.navigate", url=f"{base}/revenue")
        await page.wait_ready()
        check("Dark carries over to another page", await page.js(BG) == DARK_BG)

        await click_choice(page, "Light")
        check("Light applies", await page.js(BG) == LIGHT_BG, await page.js(BG))
        await page.call("Page.navigate", url=f"{base}/goal_planner")
        await page.wait_ready()
        check("Light carries over to another page", await page.js(BG) == LIGHT_BG)

        await click_choice(page, "Auto")
        # Streamlit may re-save "System" itself; either way nothing forces light or dark.
        forced = await page.js(
            "Object.keys(localStorage).filter(k => k.startsWith('stActiveTheme-'))"
            ".map(k => localStorage.getItem(k)).filter(v => v !== JSON.stringify('System'))"
        )
        check("Auto follows the operating system", forced == [], f"forced: {forced}")
    print(f"\n{'Theme switcher works' if not failures else f'{failures} failure(s)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8501")
    args = parser.parse_args()
    _ = (PORT, WIDTH)
    sys.exit(asyncio.run(run(args.base_url.rstrip("/"))))
