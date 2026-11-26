"""Render every Streamlit page headlessly against a running API and report exceptions.

Usage (API must be running; uses API_BASE_URL from the environment / .env):
    python scripts/ui_smoke_test.py
    docker compose exec frontend python scripts/ui_smoke_test.py
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "frontend" / "Home.py", *sorted((ROOT / "frontend" / "pages").glob("*.py"))]


def main() -> int:
    failures = 0
    for page in PAGES:
        app = AppTest.from_file(str(page), default_timeout=120).run()
        problems = [str(e.value) for e in app.exception] + [str(e.value) for e in app.error]
        status = "FAIL" if problems else "PASS"
        failures += bool(problems)
        print(f"{status}  {page.relative_to(ROOT)}")
        for problem in problems:
            print(f"      {problem[:500]}")

    # One interaction per data page, to exercise the main code paths.
    seg = AppTest.from_file(
        str(ROOT / "frontend/pages/2_Customer_Segmentation.py"), default_timeout=120
    ).run()
    seg.button[0].click().run()
    ok = not seg.exception and any(m.label == "Segments" for m in seg.metric)
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  segmentation run")

    print(f"\n{'All pages rendered' if not failures else f'{failures} failure(s)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
