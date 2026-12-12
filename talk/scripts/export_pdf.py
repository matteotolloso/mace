#!/usr/bin/env python3
"""Export talk/index.html to talk/slides.pdf: one page per slide, every animation in its final state.
Also writes talk/slides_main.pdf: only the timed main slides (no "More results" and backup).

Needs Playwright with Chromium (not in the mace env), e.g.
    PLAYWRIGHT_BROWSERS_PATH=<browsers> <venv>/bin/python talk/scripts/export_pdf.py
"""
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

TALK = Path(__file__).resolve().parents[1]


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.goto((TALK / "index.html").as_uri() + "?print-pdf")
        await page.wait_for_timeout(3000)
        await page.pdf(path=str(TALK / "slides.pdf"), width="1600px", height="900px", print_background=True)
        # main slides = the timed ones (data-timing), which come first; extras and backup are untimed
        timed = await page.evaluate("[...document.querySelectorAll('.reveal .slides section')].filter(s => !s.parentElement.closest('section')).map(s => s.hasAttribute('data-timing'))")
        n_main = timed.index(False)
        assert not any(timed[n_main:]), "timed slide after the first untimed one"
        pages = await page.evaluate("document.querySelectorAll('.pdf-page').length")
        assert pages == len(timed), f"{pages} PDF pages vs {len(timed)} slides: page ranges would be off"
        await page.pdf(path=str(TALK / "slides_main.pdf"), width="1600px", height="900px", print_background=True,
                       page_ranges=f"1-{n_main}")
        await browser.close()
    print("wrote", TALK / "slides.pdf", "and", TALK / "slides_main.pdf", f"({n_main} main slides)")


asyncio.run(main())
