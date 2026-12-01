"""Test a QA instance with Playwright. Requires playwright and a Chromium browser."""

import argparse
import os
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright


def run(base: str) -> None:
    expect.set_options(timeout=60_000)
    with sync_playwright() as driver:
        executable = os.environ.get("CHROMIUM_EXECUTABLE")
        browser = driver.chromium.launch(executable_path=executable)
        desktop = browser.new_page(viewport={"width": 1360, "height": 950})
        desktop.set_default_timeout(60_000)
        desktop.goto(base + "/settings", wait_until="domcontentloaded")
        desktop.get_by_text("Register", exact=True).first.click()
        desktop.get_by_role("textbox", name="Email").fill(f"{uuid4().hex}@qa.example.test")
        desktop.get_by_label("Password", exact=True).fill("workspace-qa-only-password")
        desktop.get_by_role("button", name="Register", exact=True).click()
        desktop.get_by_role("textbox", name="Company name").first.fill("Browser QA")
        desktop.get_by_role("button", name="Create workspace", exact=True).click()
        expect(desktop.get_by_text("Step 2 of 5", exact=False).first).to_be_visible(timeout=60_000)
        desktop.get_by_role("button", name="Save and continue").click()
        expect(desktop.get_by_text("Step 3 of 5", exact=False).first).to_be_visible(timeout=60_000)
        desktop.get_by_role("link", name="Connect data", exact=True).click()
        expect(
            desktop.get_by_role("heading", name="Data & Integrations", exact=True)
        ).to_be_visible()
        desktop.get_by_role("combobox", name="Dataset type").click()
        desktop.get_by_role("option", name="Revenue", exact=True).click()
        desktop.locator("input[type=file]").set_input_files(
            {
                "name": "browser-revenue.csv",
                "mimeType": "text/csv",
                "buffer": b"id,date,amount,customer_id\nr1,2026-02-01,321.00,c1\n",
            }
        )
        desktop.get_by_role("button", name="Validate and preview").click(timeout=60_000)
        expect(desktop.get_by_text("1 accepted", exact=False).first).to_be_visible()
        desktop.get_by_role("button", name="Confirm import", exact=True).click()
        expect(desktop.get_by_text("Imported 1 rows", exact=False).first).to_be_visible()
        desktop.get_by_role("link", name="Revenue Analytics", exact=True).first.click()
        expect(desktop.get_by_text("$321.00", exact=True).first).to_be_visible(timeout=60_000)
        assert not desktop.get_by_test_id("stException").count()
        for width in (390, 768):
            mobile = browser.new_page(viewport={"width": width, "height": 844}, is_mobile=True)
            mobile.goto(base + "/", wait_until="domcontentloaded")
            expect(
                mobile.get_by_role("heading", name="Revenue intelligence for go-to-market teams")
            ).to_be_visible(timeout=60_000)
            assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
            mobile.close()
        print("PASS browser sign-up, onboarding, upload and analytics, plus 390/768px layouts")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8501")
    parser.add_argument("--qa-only", action="store_true", required=True)
    run(parser.parse_args().base_url.rstrip("/"))
