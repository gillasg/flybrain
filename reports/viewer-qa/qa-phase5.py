#!/usr/bin/env python3
"""Headless QA for the LoopScope Phase-5 frontier scene (fifth viewer scene).

Serves the workspace root, drives the shared zero-build viewer in headless
Chromium via Playwright, screenshots all five scenes and the Phase-5 controls,
and asserts that the numbers rendered into the DOM match
`loopscope/reports/phase5-frontier-frames.json` (parsed here, not hard-coded).
Asserts zero console errors, page errors and failed requests.

Usage: python3 qa-phase5.py [base_url] [out_dir]
"""
import json
import sys
import threading
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent  # flybrain/
WORKSPACE = REPO.parent
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE
BASE_OVERRIDE = sys.argv[1] if len(sys.argv) > 1 else None


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *a):  # noqa: D102
        pass


def load_json(path):
    return json.loads(Path(path).read_text())


def has(haystack, needle):
    return str(needle) in str(haystack)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = BASE_OVERRIDE
    if base is None:
        httpd = ThreadingHTTPServer(("127.0.0.1", 8902),
                                    lambda *a, **kw: QuietHandler(*a, directory=str(WORKSPACE), **kw))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = "http://127.0.0.1:8902/flybrain/web/"
        print(f"serving {WORKSPACE} at {base}", flush=True)

    p5 = load_json(WORKSPACE / "loopscope/reports/phase5-frontier-frames.json")
    wall = p5["wall"]
    stock2 = next(c for c in wall if c["name"] == "stock2")
    stock3 = next(c for c in wall if c["name"] == "lra3_b10")

    console_errors, page_errors, failed = [], [], []
    result = {"url": base, "frontier": {"halt": p5.get("halt")}}
    checks = {}

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=[
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
            "--no-sandbox", "--disable-dev-shm-usage",
        ])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("requestfailed", lambda r: failed.append(f"{r.url} -> {r.failure}"))

        page.goto(base, wait_until="domcontentloaded", timeout=180000)
        page.wait_for_function("() => window.mechViewer && window.mechViewer.ready", timeout=180000)
        page.wait_for_function(
            "() => window.mechViewer.state().frontierLoaded"
            " && window.mechViewer.state().loopLoaded"
            " && window.mechViewer.state().slmLoaded", timeout=240000)
        page.wait_for_timeout(1200)

        def shot(name):
            page.screenshot(path=str(OUT / name), timeout=120000)

        result["webgl"] = page.evaluate("""() => {
          const c = document.createElement('canvas');
          const gl = c.getContext('webgl2') || c.getContext('webgl');
          if (!gl) return null;
          const ext = gl.getExtension('WEBGL_debug_renderer_info');
          return { renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'n/a' };
        }""")
        result["sceneButtons"] = page.locator("#scenes button").count()
        checks["five_scenes_listed"] = result["sceneButtons"] == 5

        key_states = {}
        for key, scene in [("2", "twins"), ("3", "loop"), ("5", "loop5"),
                           ("4", "slm"), ("1", "flybrain")]:
            page.keyboard.press(key)
            page.wait_for_timeout(650)
            key_states[scene] = page.evaluate("() => window.mechViewer.state().active")
        result["keys"] = key_states
        checks["keys_1_5"] = key_states == {"twins": "twins", "loop": "loop",
                                            "loop5": "loop5", "slm": "slm",
                                            "flybrain": "flybrain"}
        btn_states = {}
        for scene in ("flybrain", "twins", "loop", "loop5", "slm"):
            page.locator(f'#scenes button[data-scene="{scene}"]').click()
            page.wait_for_timeout(500)
            btn_states[scene] = page.evaluate("() => window.mechViewer.state().active")
        result["buttons"] = btn_states
        checks["buttons_all_scenes"] = btn_states == {s: s for s in
                                                      ("flybrain", "twins", "loop",
                                                       "loop5", "slm")}

        page.evaluate("() => window.mechViewer.setScene('flybrain')")
        page.wait_for_timeout(600)
        result["flybrain"] = page.evaluate(
            "() => ({regions: document.querySelectorAll('#region-list .region-row').length})")
        shot("scene-flybrain.png")
        checks["flybrain_renders"] = result["flybrain"]["regions"] > 0

        page.evaluate("() => window.mechViewer.setScene('twins')")
        page.wait_for_timeout(700)
        result["twins"] = page.evaluate(
            "() => document.getElementById('metrics-table').textContent")
        shot("scene-twins.png")
        checks["twins_renders"] = has(result["twins"], "Qwen3.5-2B")

        page.evaluate("() => window.mechViewer.setScene('loop')")
        page.wait_for_timeout(700)
        result["loop"] = page.evaluate("""() => ({
          nodes: window.mechViewer.loop.nodes.length,
          prompts: document.querySelectorAll('#loop-prompt-list .prompt-row').length,
          phase4: window.mechViewer.state().loopPhase4,
        })""")
        shot("scene-loopscope.png")
        checks["loop_phase4_intact"] = (result["loop"]["phase4"] is True
                                        and result["loop"]["nodes"] == 66
                                        and result["loop"]["prompts"] == 24)

        page.evaluate("() => window.mechViewer.setScene('slm')")
        page.wait_for_timeout(900)
        result["slm"] = page.evaluate(
            "() => ({episodes: document.querySelectorAll('#slm-episode-list .episode-row').length})")
        shot("scene-slm.png")
        checks["slm_renders"] = result["slm"]["episodes"] > 0

        page.evaluate("() => window.mechViewer.setScene('loop5')")
        page.wait_for_timeout(1000)
        result["frontierScreen"] = page.evaluate("""() => ({
          state: window.mechViewer.state(),
          meta: document.getElementById('p5-meta').textContent,
          wallRows: document.querySelectorAll('#p5-wall tbody tr').length,
          wallText: document.getElementById('p5-wall').textContent,
          haltText: document.getElementById('p5-halt').textContent,
          caveat: document.getElementById('p5-caveat').textContent,
          dock: document.getElementById('p5-dock-readout').textContent,
          stat: document.getElementById('stat-frame').textContent,
          source: document.getElementById('source-line').textContent,
          legend: document.getElementById('scene-legend').textContent,
          dockShown: !document.getElementById('p5-dock').hidden,
          wallBars: window.mechViewer.frontier.wall.length,
        })""")
        shot("scene-loopscope-p5-frontier.png")
        f = result["frontierScreen"]
        checks["frontier_loaded"] = f["state"]["frontierLoaded"] is True
        checks["frontier_wall_rows"] = f["wallRows"] == len(wall)
        checks["frontier_wall_bars"] = f["wallBars"] == len(wall)
        checks["frontier_stock2_value"] = has(f["wallText"], f"{stock2['contains'] * 100:.0f}%")
        checks["frontier_collapse_value"] = has(f["wallText"], f"{stock3['contains'] * 100:.0f}%")
        checks["frontier_dock_visible"] = f["dockShown"] is True
        checks["frontier_stat_line"] = f["stat"] == "held-out n=100"
        checks["frontier_source_line"] = has(f["source"], "phase5-frontier-frames.json")
        checks["frontier_caveat"] = len(f["caveat"]) > 10
        checks["frontier_legend_wall"] = has(f["legend"], "loop 3 beats loop 2")
        checks["frontier_no_halt_claim"] = (has(f["caveat"], "not")
                                            or has(f["caveat"], "No"))

        # controls must not crash when there is no halting sweep
        page.locator('#p5-policy button[data-policy="H3"]').click()
        page.wait_for_timeout(400)
        h3 = page.evaluate("""() => ({
          policy: window.mechViewer.state().frontierPolicy,
          dock: document.getElementById('p5-dock-readout').textContent,
        })""")
        page.evaluate("() => window.mechViewer.setFrontierTau(3)")
        page.wait_for_timeout(300)
        tau = page.evaluate("() => document.getElementById('p5-dock-readout').textContent")
        shot("scene-loopscope-p5-controls.png")
        result["controls"] = {"h3": h3, "tau": tau}
        checks["controls_survive_empty_sweep"] = (h3["policy"] == "H3"
                                                  and "no threshold rows" in h3["dock"])

        page.evaluate("() => { window.mechViewer.setFrontierPolicy('H2');"
                      " window.mechViewer.setFrontierTau(0); }")
        page.wait_for_timeout(500)
        shot("scene-loopscope-p5-h2.png")
        browser.close()

    checks["no_console_errors"] = not console_errors
    checks["no_page_errors"] = not page_errors
    checks["no_failed_requests"] = not failed
    result["console_errors"] = console_errors
    result["page_errors"] = page_errors
    result["failed_requests"] = failed
    result["checks"] = checks
    result["passed"] = all(checks.values())
    (OUT / "qa-phase5-result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"passed": result["passed"], "checks": checks}, indent=1))
    for name in ("console_errors", "page_errors", "failed_requests"):
        if result[name]:
            print(name, result[name][:8])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
