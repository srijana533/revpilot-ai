"""Screenshot RevPilot pages in light and dark mode with headless Chrome/Edge (no extra deps).

    python scripts/ui_screenshots.py --out artifacts/screens [--pages home goal_planner ...]

Drives the browser over the DevTools protocol using `websockets` (already installed with
Streamlit's dependencies). The theme is forced the same way the sidebar switcher does it,
through Streamlit's `stActiveTheme-*` localStorage key.
"""

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from websockets.asyncio.client import connect

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/usr/bin/chromium",
    "/usr/bin/google-chrome",
]
PORT = 9334
WIDTH = 1480


class Page:
    def __init__(self, ws):  # type: ignore[no-untyped-def]
        self.ws, self.n = ws, 0

    async def call(self, method: str, **params):  # type: ignore[no-untyped-def]
        self.n += 1
        mid = self.n
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    async def js(self, expr: str):  # type: ignore[no-untyped-def]
        r = await self.call(
            "Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True
        )
        return r.get("result", {}).get("value")

    async def size(self, height: int) -> None:
        await self.call(
            "Emulation.setDeviceMetricsOverride",
            width=WIDTH,
            height=height,
            deviceScaleFactor=1,
            mobile=False,
        )

    async def wait_ready(self, timeout: float = 90) -> None:
        """Wait until Streamlit has finished running the script and charts have drawn."""
        end = time.time() + timeout
        await asyncio.sleep(2)
        while time.time() < end:
            busy = await self.js(
                "!!document.querySelector('[data-testid=stStatusWidget]') || "
                "!document.querySelector('[data-testid=stMainBlockContainer] "
                "[data-testid=stElementContainer]')"
            )
            if not busy:
                break
            await asyncio.sleep(0.5)
        await asyncio.sleep(3)

    async def shot(self, path: Path, height: int) -> None:
        await self.size(height)
        await asyncio.sleep(2.5)
        data = await self.call("Page.captureScreenshot", format="png")
        path.write_bytes(base64.b64decode(data["data"]))
        print("saved", path)


@asynccontextmanager
async def launch() -> AsyncIterator[Page]:
    """A headless browser tab, closed on exit."""
    browser = next((b for b in BROWSERS if os.path.exists(b)), None) or shutil.which("chromium")
    if not browser:
        raise SystemExit("No Chrome/Edge found")
    profile = tempfile.mkdtemp(prefix="rp_shots_")
    proc = subprocess.Popen(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--remote-debugging-port={PORT}",
            f"--user-data-dir={profile}",
            f"--window-size={WIDTH},1000",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        target = None
        for _ in range(60):
            try:
                target = next(
                    t
                    for t in httpx.get(f"http://127.0.0.1:{PORT}/json").json()
                    if t["type"] == "page"
                )
                break
            except Exception:  # browser still starting
                time.sleep(0.5)
        assert target is not None
        async with connect(target["webSocketDebuggerUrl"], max_size=200 * 1024 * 1024) as ws:
            page = Page(ws)
            await page.call("Page.enable")
            await page.size(1000)
            yield page
    finally:
        proc.terminate()
        shutil.rmtree(profile, ignore_errors=True)


async def run(base: str, pages: list[str], out: Path, height: int) -> None:
    async with launch() as page:
        for mode in ("light", "dark"):
            for name in pages:
                path = "" if name == "home" else name
                await page.call("Page.navigate", url=f"{base}/{path}")
                await asyncio.sleep(1.5)
                value = json.dumps("Light" if mode == "light" else "Dark")
                await page.js(
                    "for (const p of ['/', location.pathname]) "
                    f"localStorage.setItem(`stActiveTheme-${{p}}-v2`, {json.dumps(value)});"
                )
                await page.call("Page.reload")
                await page.wait_ready()
                await page.shot(out / f"{name}_{mode}.png", height)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8501")
    parser.add_argument("--out", default="artifacts/screens")
    parser.add_argument("--height", type=int, default=1500)
    parser.add_argument("--pages", nargs="+", default=["home", "goal_planner"])
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args.base_url.rstrip("/"), args.pages, out, args.height))


if __name__ == "__main__":
    main()
