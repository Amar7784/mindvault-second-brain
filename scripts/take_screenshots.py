"""Regenerate docs/screenshots/ against a running server with fresh data (default http://localhost:8000).

    pip install playwright && playwright install chromium
    DATA_DIR=/tmp/mindvault-shots uvicorn app.main:app   # copy data/vaults there first for a clean memory
    python scripts/take_screenshots.py [base_url] [out_dir]
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/screenshots")
OUT.mkdir(parents=True, exist_ok=True)

SCENES = [
    ("01-answer-from-screenshot.png", "travel", ["When does my flight to Lisbon depart?", "And when does it land?"]),
    ("02-scanned-pdf.png", "product-team", ["What is the first response time for P1 incidents?", "Who owns offline mode?"]),
    ("03-memory.png", "travel", ["Remember that Sam is allergic to peanuts", "What is Sam allergic to?"]),
    ("04-refusals.png", "travel", ["Do I need a visa for Portugal?", "How much does the Team plan cost?"]),
]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 960}, device_scale_factor=1)
    page.goto(BASE)
    page.wait_for_selector("#vaults li")
    for name, vault, questions in SCENES:
        page.locator("#vaults li", has_text=vault).first.click()
        page.wait_for_function(f"document.getElementById('vault-title').textContent === '{vault}'")
        page.click("#new-chat")
        for i, q in enumerate(questions, start=1):
            page.fill("#question", q)
            page.click("#ask button")
            page.wait_for_function(f"document.querySelectorAll('.msg.bot').length >= {i}")
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / name))
        print("saved", OUT / name)
    browser.close()
