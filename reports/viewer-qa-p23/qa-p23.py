#!/usr/bin/env python3
"""Headless QA for the LoopScope + Continuous-SLM viewer scenes (Linux host only).

Serves the workspace root, drives the shared viewer in headless Chromium via
Playwright, screenshots every new scene and toggle, checks the real numbers
rendered into the HUD, verifies the two shipped scenes still work, and
asserts zero console errors / page errors / failed requests.

Usage: python3 qa-p23.py [base_url] [out_dir]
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    server = None
    base = BASE_OVERRIDE
    if base is None:
        httpd = ThreadingHTTPServer(("127.0.0.1", 8901),
                                    lambda *a, **kw: QuietHandler(*a, directory=str(WORKSPACE), **kw))
        server = httpd
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = "http://127.0.0.1:8901/flybrain/web/"
        print(f"serving {WORKSPACE} at {base}", flush=True)

    from playwright.sync_api import sync_playwright

    console_errors, page_errors, failed = [], [], []
    result = {"url": base}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=[
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
            "--no-sandbox", "--disable-dev-shm-usage",
        ])
        page = browser.new_page(viewport={"width": 1500, "height": 950})
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on("requestfailed", lambda r: failed.append(f"{r.url} -> {r.failure}"))

        page.goto(base, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_function("() => window.mechViewer && window.mechViewer.ready", timeout=90000)
        page.wait_for_function(
            "() => window.mechViewer.state().loopLoaded && window.mechViewer.state().slmLoaded",
            timeout=90000)
        page.wait_for_timeout(700)

        result["webgl"] = page.evaluate("""() => {
          const c = document.createElement('canvas');
          const gl = c.getContext('webgl2') || c.getContext('webgl');
          if (!gl) return null;
          const ext = gl.getExtension('WEBGL_debug_renderer_info');
          return { renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'n/a' };
        }""")
        result["sceneButtons"] = page.locator("#scenes button").count()
        result["initial"] = page.evaluate("() => window.mechViewer.state()")

        # ---- existing scenes still work ----
        page.evaluate("() => window.mechViewer.setScene('flybrain')")
        page.wait_for_timeout(500)
        result["flybrain"] = page.evaluate("""() => ({
          frame: document.getElementById('frame-readout').textContent,
          regions: document.querySelectorAll('#region-list .region-row').length,
          state: window.mechViewer.state().active,
        })""")
        page.screenshot(path=str(OUT / "00-flybrain-unchanged.png"))

        page.evaluate("() => window.mechViewer.setScene('twins')")
        page.wait_for_timeout(700)
        result["twins"] = page.evaluate("""() => ({
          rows: document.querySelectorAll('#metrics-table tbody tr').length,
          state: window.mechViewer.state().active,
        })""")

        # ---- LoopScope ----
        page.evaluate("() => window.mechViewer.setScene('loop')")
        page.wait_for_timeout(900)
        result["loopInitial"] = page.evaluate("""() => ({
          state: window.mechViewer.state(),
          prompts: document.querySelectorAll('#loop-prompt-list .prompt-row').length,
          top5: document.querySelectorAll('#loop-top5 .top5-row').length,
          nodes: window.mechViewer.loop.nodes.length,
          normRows: document.querySelectorAll('#loop-neurons tbody tr').length,
          metricRows: document.querySelectorAll('#loop-metrics tbody tr').length,
          boundary: document.getElementById('loop-boundary').textContent,
          final: document.getElementById('loop-final').textContent,
          prompt: document.getElementById('loop-prompt-kicker').textContent,
        })""")
        page.screenshot(path=str(OUT / "01-loopscope-default.png"))

        page.click("#loop-disco")
        page.wait_for_timeout(1200)
        result["loopDisco"] = page.evaluate("""() => ({
          disco: window.mechViewer.state().loopDisco,
          pressed: document.getElementById('loop-disco').getAttribute('aria-pressed'),
          label: document.getElementById('loop-disco').textContent,
        })""")
        page.screenshot(path=str(OUT / "02-loopscope-discoloop.png"))

        page.click("#loop-steer")
        page.wait_for_timeout(600)
        result["loopSteer"] = page.evaluate("""() => ({
          steer: window.mechViewer.state().loopSteer,
          pressed: document.getElementById('loop-steer').getAttribute('aria-pressed'),
          steerVisible: window.mechViewer.loop.steerGroup.visible,
        })""")
        page.screenshot(path=str(OUT / "03-loopscope-steer19.png"))

        page.click("#loop-heal")
        page.wait_for_timeout(700)
        result["loopHeal"] = page.evaluate("""() => ({
          heal: window.mechViewer.state().loopHeal,
          visible: window.mechViewer.loop.healGroup.visible,
        })""")
        page.screenshot(path=str(OUT / "04-loopscope-selfhealing.png"))
        page.click("#loop-heal")
        page.wait_for_timeout(400)

        # pick a hard logic prompt and scrub into the Loop-3 extension
        page.locator("#loop-prompt-list .prompt-row").nth(10).click()
        page.wait_for_timeout(400)
        page.evaluate("() => window.mechViewer.setLoopVisit(45)")
        page.wait_for_timeout(500)
        result["loopScrub"] = page.evaluate("""() => ({
          prompt: document.getElementById('loop-prompt-kicker').textContent,
          visit: document.getElementById('loop-visit-line').textContent,
          norm: document.getElementById('loop-norm').textContent,
          dock: document.getElementById('loop-dock-readout').textContent,
          top5: document.querySelectorAll('#loop-top5 .top5-row').length,
          caveat: document.getElementById('loop-caveat').textContent,
        })""")
        page.screenshot(path=str(OUT / "05-loopscope-loop3-entry.png"))

        # ---- Continuous-SLM ----
        page.evaluate("() => window.mechViewer.setScene('slm')")
        page.wait_for_timeout(900)
        result["slmInitial"] = page.evaluate("""() => ({
          state: window.mechViewer.state(),
          episodes: document.querySelectorAll('#slm-episode-list .episode-row').length,
          streamAcc: document.getElementById('slm-stream-acc').textContent,
          pollAcc: document.getElementById('slm-poll-acc').textContent,
          latencyInt: document.getElementById('slm-latency-int').textContent,
          latencyEmit: document.getElementById('slm-latency-emit').textContent,
          probeCurrent: document.getElementById('slm-probe-current').textContent,
          probePivot: document.getElementById('slm-probe-pivot').textContent,
          scrubMax: document.getElementById('slm-scrub').max,
          note: document.getElementById('slm-probe-note').textContent,
          caveat: document.getElementById('slm-caveat').textContent,
        })""")
        page.screenshot(path=str(OUT / "06-slm-default.png"))

        # first post-pivot slot in episode 500012 is tick 8 (polling stale)
        page.evaluate("() => window.mechViewer.setSlmTick(8)")
        page.wait_for_timeout(500)
        result["slmSlotStale"] = page.evaluate("""() => ({
          tick: window.mechViewer.state().slmTick,
          poll: document.getElementById('slm-live-poll').textContent,
          choice: document.getElementById('slm-live-choice').textContent,
          dock: document.getElementById('slm-dock-readout').textContent,
        })""")
        page.screenshot(path=str(OUT / "07-slm-stale-poll-slot.png"))

        page.evaluate("() => window.mechViewer.setSlmTick(16)")
        page.wait_for_timeout(500)
        result["slmSlotKnown"] = page.evaluate("""() => ({
          tick: window.mechViewer.state().slmTick,
          poll: document.getElementById('slm-live-poll').textContent,
          dock: document.getElementById('slm-dock-readout').textContent,
        })""")
        page.screenshot(path=str(OUT / "08-slm-poll-knows.png"))

        # switch episode to a different pivot and confirm the scene rebuilds
        page.locator("#slm-episode-list .episode-row").nth(1).click()
        page.wait_for_timeout(800)
        result["slmEpisodeSwitch"] = page.evaluate("""() => ({
          seed: window.mechViewer.state().slmSeed,
          ticks: window.mechViewer.slm.maxTick,
          scrubMax: document.getElementById('slm-scrub').max,
          meta: document.getElementById('slm-meta').textContent,
          beads: window.mechViewer.slm.beads.length,
        })""")
        page.screenshot(path=str(OUT / "09-slm-episode-switch.png"))

        browser.close()

    result["consoleErrors"] = console_errors
    result["pageErrors"] = page_errors
    result["failedRequests"] = failed
    result["consoleErrorCount"] = len(console_errors)
    result["pageErrorCount"] = len(page_errors)
    result["failedRequestCount"] = len(failed)
    result["assertZeroErrors"] = (len(console_errors) == 0 and len(page_errors) == 0 and len(failed) == 0)

    loop_state = result.get("loopInitial", {}).get("state", {})
    slm_state = result.get("slmInitial", {}).get("state", {})
    checks = {
        "four_scenes": result.get("sceneButtons") == 4,
        "flybrain_unchanged": (result.get("flybrain", {}).get("state") == "flybrain"
                               and (result.get("flybrain", {}).get("regions") or 0) > 0),
        "twins_unchanged": (result.get("twins", {}).get("state") == "twins"
                            and (result.get("twins", {}).get("rows") or 0) > 0),
        "loop_loaded": loop_state.get("loopLoaded") is True,
        "loop_66_nodes": result.get("loopInitial", {}).get("nodes") == 66,
        "loop_24_prompts": result.get("loopInitial", {}).get("prompts") == 24,
        "loop_top5_rows": (result.get("loopInitial", {}).get("top5") or 0) == 5,
        "loop_tables": ((result.get("loopInitial", {}).get("normRows") or 0) >= 4
                        and (result.get("loopInitial", {}).get("metricRows") or 0) == 5),
        "loop_disco_toggle": (result.get("loopDisco", {}).get("disco") is True
                              and result.get("loopDisco", {}).get("pressed") == "true"),
        "loop_steer_visible": (result.get("loopSteer", {}).get("steer") is True
                               and result.get("loopSteer", {}).get("steerVisible") is True),
        "loop_heal_visible": (result.get("loopHeal", {}).get("heal") is True
                              and result.get("loopHeal", {}).get("visible") is True),
        "loop_scrub_loop3": "Loop-3 extension" in (result.get("loopScrub", {}).get("visit") or ""),
        "loop_caveat": ("in-sample" in (result.get("loopScrub", {}).get("caveat") or "")),
        "slm_loaded": slm_state.get("slmLoaded") is True,
        "slm_default_episode": slm_state.get("slmSeed") == 500012,
        "slm_32_episodes": result.get("slmInitial", {}).get("episodes") == 32,
        "slm_headline_numbers": (result.get("slmInitial", {}).get("streamAcc") == "110/110"
                                 and result.get("slmInitial", {}).get("pollAcc") == "62/110"),
        "slm_latencies": ("0.36" in (result.get("slmInitial", {}).get("latencyInt") or "")
                          and "3.6" in (result.get("slmInitial", {}).get("latencyEmit") or "")),
        "slm_probes": ((result.get("slmInitial", {}).get("probeCurrent") or "").startswith("97.2")
                       and "3.81" in (result.get("slmInitial", {}).get("note") or "")),
        "slm_caveat": ("off-distribution" in (result.get("slmInitial", {}).get("caveat") or "")),
        "slm_stale_poll": ("stale" in (result.get("slmSlotStale", {}).get("poll") or "")
                           or "✗" in (result.get("slmSlotStale", {}).get("poll") or "")),
        "slm_poll_knows": ("✓" in (result.get("slmSlotKnown", {}).get("poll") or "")),
        "slm_episode_switch": (result.get("slmEpisodeSwitch", {}).get("seed") != 500012
                               and (result.get("slmEpisodeSwitch", {}).get("beads") or 0) > 0),
        "zero_errors": result["assertZeroErrors"] is True,
    }
    result["checks"] = checks
    result["allPass"] = all(checks.values())
    (OUT / "qa-result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({"checks": checks, "allPass": result["allPass"],
                      "consoleErrors": len(console_errors), "pageErrors": len(page_errors),
                      "failed": len(failed)}, indent=2))
    if server is not None:
        server.shutdown()
    return 0 if result["allPass"] else 1


if __name__ == "__main__":
    sys.exit(main())
