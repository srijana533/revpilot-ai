"""Render every Streamlit page headlessly against a running API and report exceptions.

Usage (API must be running; uses API_BASE_URL from the environment / .env):
    python scripts/ui_smoke_test.py
    docker compose exec frontend python scripts/ui_smoke_test.py
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
ENTRY = ROOT / "frontend" / "Home.py"
VIEWS = sorted(
    p.relative_to(ROOT / "frontend").as_posix() for p in (ROOT / "frontend" / "views").glob("*.py")
)


def problems(app: AppTest) -> list[str]:
    return [str(e.value) for e in app.exception] + [str(e.value) for e in app.error]


def report(name: str, app: AppTest, extra_ok: bool = True) -> int:
    found = problems(app)
    ok = not found and extra_ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    for p in found:
        print(f"      {p[:600]}")
    return 0 if ok else 1


def main() -> int:
    failures = 0
    for view in VIEWS:
        app = AppTest.from_file(str(ENTRY), default_timeout=180).run()
        app.switch_page(view).run()
        failures += report(view, app)

    # Interactions that exercise the main code paths.
    app = AppTest.from_file(str(ENTRY), default_timeout=180).run()
    app.switch_page("views/segmentation.py").run()
    app.button[0].click().run()
    failures += report("segmentation: run", app, any(m.label == "Segments" for m in app.metric))

    app = AppTest.from_file(str(ENTRY), default_timeout=180).run()
    app.switch_page("views/budget.py").run()
    failures += report(
        "budget: default optimisation", app, any("Projected leads" in m.label for m in app.metric)
    )

    app = AppTest.from_file(str(ENTRY), default_timeout=180).run()
    app.switch_page("views/marketing.py").run()
    app.text_area[0].input(
        "A marketplace that helps small Brazilian shops sell online without a website."
    )
    app.text_input[0].input("Small retailers")
    next(b for b in app.button if "Preview" in str(b.label)).click().run()
    failures += report(
        "marketing: preview facts", app, any("Optimized budget" in s.value for s in app.subheader)
    )

    print(f"\n{'All pages rendered' if not failures else f'{failures} failure(s)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
