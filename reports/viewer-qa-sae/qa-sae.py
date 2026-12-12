#!/usr/bin/env python3
"""Headless QA for the Flybrain Viewer SAE upgrade (Linux host only).

Serves the workspace root over a local HTTP server, drives the viewer in
headless Chromium via Playwright, exercises both colour modes (Anatomical
Regions and SAE Functional Assemblies), the neuron inspector (region +
SAE feature/loading in both modes), and the mute-by-feature smoke, and
asserts zero console errors / page errors / failed requests.

Usage: python3 qa-sae.py [base_url] [out_dir]
Defaults: http://127.0.0.1:8899/{workspace}/flybrain/web/ and
reports/viewer-qa-sae/ next to this script's parent repo.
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
        httpd = ThreadingHTTPServer(("127.0.0.1", 8899),
                                    lambda *a, **kw: QuietHandler(*a, directory=str(WORKSPACE), **kw))
        server = httpd
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = "http://127.0.0.1:8899/flybrain/web/"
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
        # SAE loads after the cloud builds; wait for it (or its graceful absence).
        try:
            page.wait_for_function("() => window.mechViewer.state().saeLoaded", timeout=60000)
            result["sae_loaded"] = True
        except Exception:
            result["sae_loaded"] = False
            # diagnostic: was the fetch even attempted / what does the page say
            result["sae_diag"] = page.evaluate("""() => ({
              disabled: document.getElementById('color-mode-sae').disabled,
              title: document.getElementById('color-mode-sae').title,
              source: document.getElementById('source-line').textContent,
            })""")
        page.wait_for_timeout(600)

        result["webgl"] = page.evaluate("""() => {
          const c = document.createElement('canvas');
          const gl = c.getContext('webgl2') || c.getContext('webgl');
          if (!gl) return null;
          const ext = gl.getExtension('WEBGL_debug_renderer_info');
          return { renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'n/a',
                   vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : 'n/a' };
        }""")
        result["initial"] = page.evaluate("() => window.mechViewer.state()")

        # busy frame = densest spikes (mirrors the shipped viewer QA)
        busy = page.evaluate("""() => {
          const f = window.mechViewer.fly;
          let bi = 0, bs = -1;
          f.data.frames.forEach((fr, i) => { if (fr.n_spikes_step > bs) { bs = fr.n_spikes_step; bi = i; } });
          return { index: bi, spikes: bs, step: f.data.frames[bi].step };
        }""")
        result["busyFrame"] = busy
        page.evaluate("(i) => window.mechViewer.setFrame(i)", busy["index"])
        page.wait_for_timeout(500)

        # sanity: colours really differ per F0 neuron in intensity mode
        before = page.evaluate("""() => {
          const f = window.mechViewer.fly;
          const idx = f.sae.perNeuron.findIndex(p => p && p.featureId === 0);
          return Array.from(f.colors.slice(idx * 3, idx * 3 + 3));
        }""") if result["sae_loaded"] else None
        result["preToggleColorF0"] = before

        # --- anatomical screenshot (default mode) ---
        page.screenshot(path=str(OUT / "01-regions.png"))
        result["regionsVisible"] = page.evaluate(
            "() => getComputedStyle(document.getElementById('regions-body')).display !== 'none'")

        # --- switch to SAE mode via the real toggle button ---
        page.click("button[data-color-mode='sae']")
        page.wait_for_timeout(700)
        result["saeState"] = page.evaluate("() => window.mechViewer.state()")
        result["saeBodyVisible"] = page.evaluate(
            "() => !document.getElementById('sae-body').hidden")
        result["saeRows"] = page.locator("#sae-list .sae-row").count()
        result["saeLegendTop"] = page.locator("#sae-list .sae-row").first.inner_text()
        after = page.evaluate("""() => {
          const f = window.mechViewer.fly;
          const idx = f.sae.perNeuron.findIndex(p => p && p.featureId === 0);
          const idx2 = f.sae.perNeuron.findIndex(p => p && p.featureId === 2009);
          const rgb = (i) => Array.from(f.colors.slice(i * 3, i * 3 + 3));
          return { f0: [0.36, 0.39, 0.45], actual: rgb(idx), other: rgb(idx2),
                   matchesGrey: rgb(idx).every((v, k) => Math.abs(v - [0.36,0.39,0.45][k]) < 0.01) };
        }""") if result["sae_loaded"] else None
        result["saeColors"] = after
        page.screenshot(path=str(OUT / "02-sae-assemblies.png"))

        # --- inspector in SAE mode: pick a known labelled-feature neuron ---
        # Deterministic labelled pick: raycast probe at the chosen neuron's
        # projected centre, widening the search until the cloud pick returns
        # a labelled (feature 2009) neuron — never a silent wrong-neighbour.
        page.evaluate("() => window.mechViewer.setColorMode('sae')")
        pt = None
        for fid in (2009, 1747, 3145):
            cand = page.evaluate("""(fid) => {
              const f = window.mechViewer.fly;
              const hits = [];
              for (let i = 0; i < f.n; i += 1) {
                const p = f.sae.perNeuron[i];
                if (p && p.featureId === fid) hits.push(i);
              }
              return hits;
            }""", fid)
            found = None
            for idx_i in cand[:60]:
                q = page.evaluate("(i) => window.mechViewer.projectNeuron(i)", idx_i)
                page.mouse.click(q["x"], q["y"])
                page.wait_for_timeout(120)
                got = page.evaluate("() => window.mechViewer.fly.selected")
                if got is not None and got >= 0:
                    info = page.evaluate("() => window.mechViewer.fly.neuronInfo()")
                    if info and info.get("sae") and info["sae"].get("labelled"):
                        found = got
                        break
            if found is not None:
                pt = found
                break
        result["pickIndex"] = pt
        page.wait_for_timeout(300)
        insp = page.evaluate("""() => ({
          root: document.getElementById('insp-root').textContent,
          region: document.getElementById('insp-region').textContent,
          saeId: document.getElementById('insp-sae-id').textContent,
          loading: document.getElementById('insp-sae-loading').textContent,
          saeRegion: document.getElementById('insp-sae-region').textContent,
          celltype: document.getElementById('insp-sae-celltype').textContent,
          purity: document.getElementById('insp-sae-purity').textContent,
          info: window.mechViewer.fly.neuronInfo(),
        })""")
        result["inspectorSae"] = insp
        page.screenshot(path=str(OUT / "03-inspector-sae.png"))

        # --- inspector in regions mode still shows SAE fields ---
        page.click("button[data-color-mode='regions']")
        page.wait_for_timeout(400)
        insp2 = page.evaluate("""() => ({
          saeHidden: document.getElementById('insp-sae').hidden,
          saeId: document.getElementById('insp-sae-id').textContent,
          loading: document.getElementById('insp-sae-loading').textContent,
          featBtnHidden: document.getElementById('insp-mute-feature').hidden,
        })""")
        result["inspectorRegionsMode"] = insp2
        page.screenshot(path=str(OUT / "04-inspector-regions.png"))

        # --- mute-by-feature smoke (SAE mode) ---
        page.click("button[data-color-mode='sae']")
        page.wait_for_timeout(300)
        before_count = page.evaluate("() => window.mechViewer.fly.featureCounts.get(2009)")
        page.locator("#sae-list .sae-row[data-feature='2009']").click()
        page.wait_for_timeout(400)
        smoke = page.evaluate("""() => ({
          mutedFeatures: window.mechViewer.state().mutedFeatures,
          line: document.getElementById('muted-line').textContent,
          rows: document.querySelectorAll("#sae-list .sae-row.muted").length,
        })""")
        smoke["feature2009Count"] = before_count
        result["muteFeatureSmoke"] = smoke
        result["muteFeaturePass"] = (
            2009 in smoke["mutedFeatures"] and smoke["rows"] == 1
            and f"{before_count:,}" in smoke["line"] and smoke["line"].startswith("muted "))
        # inspector mute buttons reachable (not hidden behind the arena):
        # measured in SAE mode with a labelled neuron selected.
        page.evaluate("() => window.mechViewer.selectNeuron(window.mechViewer.fly.selected)")
        page.wait_for_timeout(250)
        result["inspButtons"] = page.evaluate("""() => {
          const vis = (id) => { const el = document.getElementById(id);
            if (!el || el.offsetParent === null) return false;
            const r = el.getBoundingClientRect();
            return r.bottom <= window.innerHeight && r.top >= 0; };
          return { mute: vis('insp-mute'), feat: vis('insp-mute-feature') };
        }""")
        page.screenshot(path=str(OUT / "05-sae-muted-feature.png"))

        # --- back to regions: feature mute persists, region mute works ---
        page.click("button[data-color-mode='regions']")
        page.wait_for_timeout(300)
        page.click("#unmute-all")  # no region mutes yet; harmless
        page.wait_for_timeout(200)
        region_mute = page.evaluate("""() => {
          const f = window.mechViewer.fly;
          return { mutedFeatures: window.mechViewer.state().mutedFeatures,
                   regionsRows: document.querySelectorAll('#region-list .region-row').length };
        }""")
        result["persistAcrossModes"] = region_mute
        page.screenshot(path=str(OUT / "06-regions-after-toggle.png"))

        browser.close()

    result["consoleErrors"] = console_errors
    result["pageErrors"] = page_errors
    result["failedRequests"] = failed
    result["consoleErrorCount"] = len(console_errors)
    result["pageErrorCount"] = len(page_errors)
    result["failedRequestCount"] = len(failed)
    result["assertZeroErrors"] = (len(console_errors) == 0 and len(page_errors) == 0 and len(failed) == 0)

    checks = {
        "sae_loaded": result.get("sae_loaded") is True,
        "sae_state_mode": (result.get("saeState") or {}).get("colorMode") == "sae",
        "sae_rows_positive": (result.get("saeRows") or 0) > 0,
        "sae_body_visible": result.get("saeBodyVisible") is True,
        "sae_f0_grey": ((result.get("saeColors") or {}).get("matchesGrey") is True),
        "inspector_sae_labelled": ((result.get("inspectorSae") or {}).get("celltype") not in (None, "", "unlabelled")),
        "inspector_sae_loading_numeric": _is_num((result.get("inspectorSae") or {}).get("loading")),
        "inspector_regions_mode_shows_sae": (
            (result.get("inspectorRegionsMode") or {}).get("saeHidden") is False
            and (result.get("inspectorRegionsMode") or {}).get("featBtnHidden") is True),
        "mute_feature_smoke": result.get("muteFeaturePass") is True,
        "zero_errors": result["assertZeroErrors"] is True,
        "insp_buttons_visible": ((result.get("inspButtons") or {}).get("mute") is True
                                 and (result.get("inspButtons") or {}).get("feat") is True),
    }
    result["checks"] = checks
    result["allPass"] = all(checks.values())
    (OUT / "qa-result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({"checks": checks, "allPass": result["allPass"],
                      "consoleErrors": len(console_errors), "pageErrors": len(page_errors),
                      "failed": len(failed), "saeRows": result.get("saeRows"),
                      "matched": (result.get("initial") or {}).get("saeMatched")}, indent=2))
    if server is not None:
        server.shutdown()
    return 0 if result["allPass"] else 1


def _is_num(s):
    try:
        float(s)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    sys.exit(main())
