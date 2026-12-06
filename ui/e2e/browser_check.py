#!/usr/bin/env python3
"""Real-browser check of the React dashboard (/ui): waits for every panel to load, asserts that no card shows an error, that every chart canvas actually
contains drawn pixels (not blank) and that the SVG map has its routes, then writes full-page screenshots.

    python ui/e2e/browser_check.py http://127.0.0.1:8080/ui/ [--browser firefox|chrome] [--out ui/e2e/out]

Needs: pip install selenium pillow, and Firefox+geckodriver or Chrome+chromedriver on PATH (Selenium Manager downloads drivers on a normal machine).
Env FIREFOX_BIN / GECKODRIVER override the binaries (used in the sandbox where Firefox came from conda-forge).
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import time
from pathlib import Path

from PIL import Image
from selenium import webdriver
from selenium.webdriver.firefox.service import Service as FxService
from selenium.webdriver.support.ui import WebDriverWait

JS_CANVAS = """
return Array.from(document.querySelectorAll('canvas')).map(c => {
  const g = c.getContext('2d'); if (!g || !c.width || !c.height) return {label: c.getAttribute('aria-label'), w: c.width, h: c.height, ink: 0};
  const d = g.getImageData(0, 0, c.width, c.height).data; let ink = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 0) ink++;
  return {label: c.getAttribute('aria-label'), w: c.width, h: c.height, ink: ink / (c.width * c.height)};
});
"""


def make_driver(kind: str, width: int, height: int):
    if kind == "chrome":
        from selenium.webdriver.chrome.options import Options
        o = Options(); o.add_argument("--headless=new"); o.add_argument(f"--window-size={width},{height}")
        return webdriver.Chrome(options=o)
    from selenium.webdriver.firefox.options import Options
    o = Options(); o.add_argument("-headless")
    if os.environ.get("FIREFOX_BIN"):
        o.binary_location = os.environ["FIREFOX_BIN"]
    svc = FxService(executable_path=os.environ["GECKODRIVER"]) if os.environ.get("GECKODRIVER") else FxService()
    d = webdriver.Firefox(options=o, service=svc)
    d.set_window_size(width, height)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("--browser", default="firefox"); ap.add_argument("--out", default="ui/e2e/out")
    ap.add_argument("--width", type=int, default=1400); ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--min-charts", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = make_driver(a.browser, a.width, a.height)
    problems: list[str] = []
    try:
        d.get(a.url)
        WebDriverWait(d, 90).until(lambda x: x.execute_script("return document.querySelectorAll('.card').length") >= 15)
        WebDriverWait(d, 120).until(lambda x: x.execute_script("return Array.from(document.querySelectorAll('.card .legend')).filter(e=>e.textContent==='loading…').length") == 0)
        time.sleep(1.0)                                              # ResizeObserver redraws
        errs = d.execute_script("return Array.from(document.querySelectorAll('[role=alert]')).map(e=>e.textContent)")
        problems += [f"error line: {e}" for e in errs]
        charts = d.execute_script(JS_CANVAS)
        blank = [c for c in charts if c["ink"] < 0.002]
        problems += [f"blank canvas: {c['label']} ({c['w']}x{c['h']})" for c in blank]
        if len(charts) < a.min_charts:
            problems.append(f"only {len(charts)} charts rendered (expected >= {a.min_charts})")
        svg_routes = d.execute_script("return document.querySelectorAll('svg[aria-label=\"cross-border routes\"] line').length")
        if svg_routes < 1:
            problems.append("cross-border SVG map has no routes")
        overflow = d.execute_script("return document.documentElement.scrollWidth > document.documentElement.clientWidth + 2")
        if overflow:
            problems.append("page scrolls horizontally")
        # full page screenshot (Firefox: native; Chrome: via CDP-less fallback = viewport tiles)
        png = d.get_full_page_screenshot_as_png() if hasattr(d, "get_full_page_screenshot_as_png") else d.get_screenshot_as_png()
        (out / f"dashboard_{a.browser}.png").write_bytes(png)
        # act highlighting: click the last demo act and check exactly one card is highlighted
        btns = d.find_elements("css selector", "#demobar button")
        if len(btns) >= 2:
            btns[-3].click() if len(btns) >= 3 else btns[0].click()
            time.sleep(0.8)
            n_active = d.execute_script("return document.querySelectorAll('.card.active').length")
            if n_active != 1:
                problems.append(f"demo act highlights {n_active} cards (expected 1)")
        (out / f"dashboard_{a.browser}_act.png").write_bytes(d.get_screenshot_as_png())
        print(f"browser={a.browser} charts={len(charts)} min_ink={min((c['ink'] for c in charts), default=0):.4f} svg_routes={svg_routes} screenshots -> {out}")
    finally:
        d.quit()
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print("OK: dashboard renders in a real browser")
    return 0


if __name__ == "__main__":
    sys.exit(main())
