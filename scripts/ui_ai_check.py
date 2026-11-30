"""Render the AI pages with real saved reports, and ask the AI Analyst one question.

Run where the API is reachable (e.g. `docker compose exec frontend python scripts/ui_ai_check.py`).
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ENTRY = str(Path(__file__).resolve().parent.parent / "frontend" / "Home.py")


def open_saved(view: str, label_hint: str) -> int:
    app = AppTest.from_file(ENTRY, default_timeout=300).run()
    app.switch_page(view).run()
    saved = [b for b in app.sidebar.button if label_hint.lower() in str(b.label).lower()]
    if not saved:
        print(f"FAIL  {view}: no saved report matching '{label_hint}'")
        return 1
    saved[0].click().run()
    problems = [str(e.value)[:300] for e in app.exception]
    headings = [h.value for h in app.subheader][:4]
    downloads = len(app.get("download_button"))
    ok = not problems and downloads >= 2
    print(f"{'PASS' if ok else 'FAIL'}  {view}: {headings} downloads={downloads}")
    for p in problems:
        print("      ", p)
    return 0 if ok else 1


def ask_analyst() -> int:
    app = AppTest.from_file(ENTRY, default_timeout=300).run()
    app.switch_page("views/analyst.py").run()
    app.chat_input[0].set_value("How much monthly revenue is at risk from Telco churn?").run()
    problems = [str(e.value)[:300] for e in app.exception] + [str(e.value)[:300] for e in app.error]
    answers = [m for m in app.chat_message if m.name == "assistant"]
    expanders = [e.label for e in app.expander]
    ok = not problems and bool(answers) and any("Calculated from" in x for x in expanders)
    print(f"{'PASS' if ok else 'FAIL'}  analyst chat: answers={len(answers)} trace={expanders[:1]}")
    for p in problems:
        print("      ", p)
    return 0 if ok else 1


if __name__ == "__main__":
    failures = (
        open_saved("views/market_research.py", "Zoho")
        + open_saved("views/gtm_strategy.py", "AI meeting")
        + open_saved("views/marketing.py", "marketplace")
        + ask_analyst()
    )
    print("All AI pages OK" if not failures else f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
