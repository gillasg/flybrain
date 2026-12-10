#!/usr/bin/env python3
"""Headless QA for the Phase-4 viewer upgrade (Flybrain / Neural Twins Run 5 /
LoopScope Phase 4 / Continuous-SLM Phase 4).

Serves the workspace root, drives the shared zero-build viewer in headless
Chromium via Playwright, screenshots all four scenes and the new toggles, and
asserts that the numbers rendered into the DOM match the source metrics files
(parsed here, not hard-coded). Asserts zero console errors, page errors and
failed requests.

Usage: python3 qa-phase4.py [base_url] [out_dir]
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


def text(page, selector):
    return page.eval_on_selector(selector, "e => e.textContent")


def has(haystack, needle):
    return str(needle) in str(haystack)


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

    # ---- source numbers (the only source of truth for the assertions) ----
    loop_p4 = load_json(WORKSPACE / "loopscope/reports/phase4-metrics.json")
    slm_p4 = load_json(WORKSPACE / "continuous-slm/reports/metrics-phase4-openended.json")
    slm_replay = load_json(WORKSPACE / "continuous-slm/reports/replay-phase4-openended.json")

    def episode(cat, seed):
        return next(e for e in slm_replay["episodes"] if e["category"] == cat and e["seed"] == seed)

    twins5 = load_json(WORKSPACE / "neural-twins/reports/l4-run5/metrics.json")

    lp = loop_p4["d1_decode"]["per_visit"][16]  # visit 17, L16, Loop 1
    lens_logit = loop_p4["d1_decode"]["lenses"]["logit"]
    lens_patch = loop_p4["d1_decode"]["lenses"]["patchscope"]
    l3 = loop_p4["d2_heldout"]["loop3"]
    steer_pair = loop_p4["d2_heldout"]["steering"]["paired_vs_pooled_random"]["steer_b035_gen__mathlogic"]
    disco_pair = l3["paired_vs_random_entry"]["disco_rel10__all100"]
    slm_st = slm_p4["results_by_mode"]["streaming"]
    slm_probes = slm_p4["brain_monitor_probes"]["test"]
    cat = slm_p4["streaming_scores_by_category"]

    def cat_total(prefix):
        rows = [v for k, v in cat.items() if k == prefix or k.startswith(prefix + "/")]
        return sum(r["pass"] for r in rows), sum(r["n"] for r in rows)

    fact_pass, fact_n = cat_total("fact_update")
    barge_pass, barge_n = cat_total("barge_in")
    mon_pass, mon_n = cat_total("silent_monitor")
    dist_pass, dist_n = cat_total("distractor")
    lead = slm_probes["interruption_lead_time"]
    s2 = twins5["stage2a_benchmark"]
    align = s2["alignment_sensitivity"]

    console_errors, page_errors, failed = [], [], []
    result = {"url": base}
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
            "() => window.mechViewer.state().twinsLoaded && window.mechViewer.state().loopLoaded"
            " && window.mechViewer.state().slmLoaded", timeout=240000)
        page.wait_for_timeout(1200)

        result["webgl"] = page.evaluate("""() => {
          const c = document.createElement('canvas');
          const gl = c.getContext('webgl2') || c.getContext('webgl');
          if (!gl) return null;
          const ext = gl.getExtension('WEBGL_debug_renderer_info');
          return { renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'n/a' };
        }""")
        result["sceneButtons"] = page.locator("#scenes button").count()
        result["initial"] = page.evaluate("() => window.mechViewer.state()")

        def shot(name, timeout=120000):
            page.screenshot(path=str(OUT / name), timeout=timeout)

        # ---- keys 1-4 still switch scenes ----
        key_states = {}
        for key, scene in [("2", "twins"), ("3", "loop"), ("4", "slm"), ("1", "flybrain")]:
            page.keyboard.press(key)
            page.wait_for_timeout(700)
            key_states[scene] = page.evaluate("() => window.mechViewer.state().active")
        result["keys"] = key_states
        checks["keys_1_4"] = key_states == {"twins": "twins", "loop": "loop", "slm": "slm", "flybrain": "flybrain"}
        checks["four_scenes"] = result["sceneButtons"] == 4

        # ---- Flybrain unchanged ----
        page.evaluate("() => window.mechViewer.setScene('flybrain')")
        page.wait_for_timeout(500)
        result["flybrain"] = page.evaluate("""() => ({
          frame: document.getElementById('frame-readout').textContent,
          regions: document.querySelectorAll('#region-list .region-row').length,
          points: window.mechViewer.state().flyLoaded,
        })""")
        shot("scene-flybrain.png")
        checks["flybrain_unchanged"] = (result["flybrain"]["points"] is True
                                       and result["flybrain"]["regions"] > 0)

        # ---- Neural Twins: Run 5 default + Stage 2A ----
        page.evaluate("() => window.mechViewer.setScene('twins')")
        page.wait_for_timeout(900)
        result["twinsRun5"] = page.evaluate("""() => ({
          run: window.mechViewer.state().run,
          title: document.getElementById('twins-table-title').textContent,
          table: document.getElementById('metrics-table').textContent,
          stage2a: document.getElementById('twins-stage2a').textContent,
          stage2aShown: !document.getElementById('twins-stage2a-wrap').hidden,
          bridge: document.getElementById('bridge-state-line').textContent,
        })""")
        shot("scene-twins-run5.png")
        tv_n = align["neuralese_bridge"]["tv_distance_mean"]
        tv_e = align["english_text"]["tv_distance_mean"]
        flip_n = align["neuralese_bridge"]["argmax_flip_rate"]
        flip_e = align["english_text"]["argmax_flip_rate"]
        kl = twins5["text_preservation_check"]["post_training"]["mean_kl_base_to_adapted"]
        checks["twins_run5_default"] = result["twinsRun5"]["run"] == "run5"
        checks["twins_stage2a_shown"] = result["twinsRun5"]["stage2aShown"] is True
        checks["twins_stage2a_numbers"] = (
            has(result["twinsRun5"]["stage2a"], f"{tv_n:.3f}")
            and has(result["twinsRun5"]["stage2a"], f"{tv_e:.3f}")
            and has(result["twinsRun5"]["stage2a"], f"{flip_n:.3f}")
            and has(result["twinsRun5"]["stage2a"], f"{flip_e:.3f}")
            and has(result["twinsRun5"]["stage2a"], f"{kl:.4f}")
            and has(result["twinsRun5"]["stage2a"], f"{align['sensitivity_ratio_tv_neural_over_english']:.1f}×")
        )
        checks["twins_run5_table"] = (
            has(result["twinsRun5"]["title"], "Run 3 vs Run 5")
            and has(result["twinsRun5"]["table"], "Qwen3.5-2B")
            and has(result["twinsRun5"]["table"], "15, 19")
        )

        # bridge states report the selected run's real suite numbers
        page.click("#cut-link")
        page.wait_for_timeout(500)
        cut_state = page.evaluate("""() => ({
          title: document.getElementById('bridge-state-title').textContent,
          line: document.getElementById('bridge-state-line').textContent,
        })""")
        page.click("#donor-swap")
        page.wait_for_timeout(500)
        donor_state = page.evaluate("""() => ({
          title: document.getElementById('bridge-state-title').textContent,
          line: document.getElementById('bridge-state-line').textContent,
        })""")
        page.click("#restore-link")
        page.wait_for_timeout(300)
        checks["twins_cut_donor"] = (
            cut_state["title"] == "CUT LINK" and "cut_link" in cut_state["line"]
            and donor_state["title"] == "DONOR-SWAP" and "donor" in donor_state["line"]
        )

        # switch back to Run 3: table/title and scene must follow the artifact
        page.locator('#run-toggle button[data-run="run3"]').click()
        page.wait_for_timeout(900)
        result["twinsRun3"] = page.evaluate("""() => ({
          run: window.mechViewer.state().run,
          title: document.getElementById('twins-table-title').textContent,
          stage2aShown: !document.getElementById('twins-stage2a-wrap').hidden,
        })""")
        checks["twins_run3_switch"] = (result["twinsRun3"]["run"] == "run3"
                                       and "Run 2 vs Run 3" in result["twinsRun3"]["title"]
                                       and result["twinsRun3"]["stage2aShown"] is False)

        # ---- LoopScope: default visit 17 + decode + null ----
        page.evaluate("() => window.mechViewer.setScene('loop')")
        page.wait_for_timeout(900)
        result["loop"] = page.evaluate("""() => ({
          visit: window.mechViewer.state().loopVisit,
          logit: document.getElementById('loop-lens-logit').textContent,
          patch: document.getElementById('loop-lens-patch').textContent,
          decode: document.getElementById('loop-decode').textContent,
          heldout: document.getElementById('loop-heldout').textContent,
          caveat: document.getElementById('loop-caveat').textContent,
          nodes: window.mechViewer.loop.nodes.length,
          prompts: document.querySelectorAll('#loop-prompt-list .prompt-row').length,
          phase4: window.mechViewer.state().loopPhase4,
        })""")
        shot("scene-loopscope.png")
        checks["loop_phase4_loaded"] = result["loop"]["phase4"] is True
        checks["loop_66_nodes"] = result["loop"]["nodes"] == 66
        checks["loop_24_prompts"] = result["loop"]["prompts"] == 24
        checks["loop_visit17_decode"] = (
            result["loop"]["visit"] == 16
            and result["loop"]["logit"].endswith(f"{lp['logit_top1']:.3f}")
            and result["loop"]["patch"].endswith(f"{lp['patchscope_top1']:.3f}")
        )
        checks["loop_lens_deltas"] = (
            has(result["loop"]["decode"], f"{lens_logit['loop2_minus_loop1_mean']:+.3f}")
            and has(result["loop"]["decode"], f"{lens_patch['loop2_minus_loop1_mean']:+.3f}")
            and has(result["loop"]["decode"], f"{lens_logit['loop2_minus_loop1_ci95'][0]:.3f}")
            and has(result["loop"]["decode"], f"{lens_patch['loop2_minus_loop1_ci95'][1]:.3f}")
        )
        checks["loop_disco_numbers"] = (
            has(result["loop"]["heldout"], f"{l3['disco_rel10_loop3_gen']['all100'] * 100:.1f}%")
            and has(result["loop"]["heldout"], f"{disco_pair['diff']:+.3f}")
            and has(result["loop"]["heldout"], f"{disco_pair['ci95'][0]:.3f}")
            and has(result["loop"]["heldout"], f"{disco_pair['ci95'][1]:.3f}")
        )
        checks["loop_steer_null"] = (
            "NULL" in result["loop"]["heldout"]
            and has(result["loop"]["heldout"], f"{steer_pair['diff']:+.3f}")
            and has(result["loop"]["heldout"], f"{steer_pair['ci95'][0]:.3f}")
            and has(result["loop"]["heldout"], f"{steer_pair['ci95'][1]:.3f}")
        )
        checks["loop_caveats"] = (
            "NULL" in result["loop"]["caveat"]
            and "LoopMax" in result["loop"]["caveat"]
            and "anchors" in result["loop"]["caveat"]
            and "in-sample" in result["loop"]["caveat"]
        )

        page.click("#loop-lens")
        page.wait_for_timeout(700)
        result["loopLens"] = page.evaluate("""() => ({
          on: window.mechViewer.state().loopLens,
          visible: window.mechViewer.loop.lensGroup.visible,
        })""")
        shot("scene-loopscope-decode.png")
        page.click("#loop-lens")
        page.wait_for_timeout(400)

        page.click("#loop-steer")
        page.wait_for_timeout(700)
        result["loopSteer"] = page.evaluate("""() => ({
          on: window.mechViewer.state().loopSteer,
          visible: window.mechViewer.loop.steerGroup.visible,
          pressed: document.getElementById('loop-steer').getAttribute('aria-pressed'),
        })""")
        shot("scene-loopscope-steer-null.png")

        page.click("#loop-disco")
        page.wait_for_timeout(1100)
        result["loopDisco"] = page.evaluate("""() => ({
          on: window.mechViewer.state().loopDisco,
          visible: window.mechViewer.loop.discoGroup.visible,
          radiusMix: Number(window.mechViewer.loop.discoMix.toFixed(3)),
        })""")
        shot("scene-loopscope-discoloop.png")
        page.click("#loop-disco")
        page.click("#loop-steer")
        page.wait_for_timeout(400)

        page.click("#loop-heal")
        page.wait_for_timeout(700)
        result["loopHeal"] = page.evaluate("""() => ({
          on: window.mechViewer.state().loopHeal,
          visible: window.mechViewer.loop.healGroup.visible,
        })""")
        checks["loop_heal_visible"] = (result["loopHeal"]["on"] is True
                                       and result["loopHeal"]["visible"] is True)
        page.click("#loop-heal")
        page.wait_for_timeout(400)

        # ---- Continuous-SLM Phase 4 ----
        page.evaluate("() => window.mechViewer.setScene('slm')")
        page.wait_for_timeout(1000)
        result["slm"] = page.evaluate("""() => ({
          key: window.mechViewer.state().slmKey,
          category: window.mechViewer.state().slmCategory,
          episodes: document.querySelectorAll('#slm-episode-list .episode-row').length,
          fact: document.getElementById('slm-cat-fact').textContent,
          barge: document.getElementById('slm-cat-barge').textContent,
          monitor: document.getElementById('slm-cat-monitor').textContent,
          distract: document.getElementById('slm-cat-distract').textContent,
          latency: document.getElementById('slm-latency').textContent,
          lead: document.getElementById('slm-probe-lead').textContent,
          cross: document.getElementById('slm-probe-cross').textContent,
          alarms: document.getElementById('slm-false-alarm').textContent,
          long: document.getElementById('slm-long').textContent,
          caveat: document.getElementById('slm-caveat').textContent,
          beads: window.mechViewer.slm.beads.length,
        })""")
        shot("scene-continuous-slm.png")
        checks["slm_episodes"] = result["slm"]["episodes"] == 26
        checks["slm_cards"] = (
            result["slm"]["fact"] == f"{fact_pass}/{fact_n}"
            and result["slm"]["barge"] == f"{barge_pass}/{barge_n}"
            and result["slm"]["monitor"] == f"{mon_pass}/{mon_n}"
            and result["slm"]["distract"] == f"{dist_pass}/{dist_n}"
        )
        checks["slm_latency"] = has(result["slm"]["latency"], f"{slm_st['fact_update']['post_event_latency_ticks']['mean']:.1f}")
        checks["slm_lead"] = has(result["slm"]["lead"], f"{lead['lead_before_emitted_pivot_ticks']['mean']:.1f}")
        checks["slm_crossing"] = (has(result["slm"]["cross"], "100%")
                                  and has(result["slm"]["cross"], f"{lead['latency_from_mid_event_start_ticks']['mean']:.1f}"))
        checks["slm_zero_alarms"] = (result["slm"]["alarms"].startswith("0 "))

        # fact-update episode: the first post-event emission is a real GEN tick
        page.evaluate("() => window.mechViewer.setSlmTick(63)")
        page.wait_for_timeout(500)
        result["slmTick"] = page.evaluate("""() => ({
          tick: window.mechViewer.state().slmTick,
          channel: document.getElementById('slm-live-channel').textContent,
          emit: document.getElementById('slm-live-emit').textContent,
          gen: document.getElementById('slm-live-gen').textContent.slice(0, 40),
          dock: document.getElementById('slm-dock-readout').textContent,
        })""")
        checks["slm_gen_tick"] = ("GEN" in result["slmTick"]["channel"]
                                  and result["slmTick"]["emit"].startswith('"'))

        # barge-in episode (same seed 900000, different category key)
        page.evaluate("() => window.mechViewer.setSlmEpisode('barge_in:900000')")
        page.wait_for_timeout(800)
        result["slmBarge"] = page.evaluate("""() => ({
          key: window.mechViewer.state().slmKey,
          category: window.mechViewer.state().slmCategory,
          ticks: window.mechViewer.slm.maxTick,
        })""")
        page.evaluate("() => window.mechViewer.setSlmTick(62)")
        page.wait_for_timeout(400)
        shot("scene-continuous-slm-bargein.png")
        checks["slm_barge_switch"] = (result["slmBarge"]["category"] == "barge_in"
                                      and result["slmBarge"]["ticks"] > 60)

        # silent-monitor anomaly episode
        page.evaluate("() => window.mechViewer.setSlmEpisode('silent_monitor:900000')")
        page.wait_for_timeout(800)
        result["slmMonitor"] = page.evaluate("""() => ({
          key: window.mechViewer.state().slmKey,
          ticks: window.mechViewer.slm.maxTick,
          firstPost: window.mechViewer.slm.notes.firstPost,
          lead: window.mechViewer.slm.notes.eventLead,
          alarmsHere: window.mechViewer.slm.notes.falseAlarms.length,
        })""")
        shot("scene-continuous-slm-monitor.png")
        mon_ep = episode("silent_monitor", 900000)
        checks["slm_monitor_episode"] = (
            result["slmMonitor"]["alarmsHere"] == 0
            and result["slmMonitor"]["lead"] == mon_ep["first_post_event_emission_tick"] - mon_ep["arrival_tick"]
        )

        # long-horizon episode: real 1,239 ticks and the 1,050 false-alarm band
        page.evaluate("() => window.mechViewer.setSlmEpisode('long_horizon:900000')")
        page.wait_for_timeout(1200)
        result["slmLong"] = page.evaluate("""() => ({
          key: window.mechViewer.state().slmKey,
          ticks: window.mechViewer.slm.steps.length,
          scrubMax: window.mechViewer.slm.maxTick,
          lead: window.mechViewer.slm.notes.eventLead,
          falseAlarms: window.mechViewer.slm.notes.falseAlarms.length,
          long: document.getElementById('slm-long').textContent,
          caveat: document.getElementById('slm-caveat').textContent,
        })""")
        shot("scene-continuous-slm-longhorizon.png")
        lh = slm_p4["long_horizon"]["900000"]
        long_ep = episode("long_horizon", 900000)
        checks["slm_long_horizon"] = (
            result["slmLong"]["ticks"] == lh["ticks_fed"]
            and result["slmLong"]["lead"] == long_ep["first_post_event_emission_tick"] - long_ep["arrival_tick"]
            and result["slmLong"]["falseAlarms"] == 1050
            and has(result["slmLong"]["long"], f"{lh['ticks_fed']:,}")
            and has(result["slmLong"]["long"], f"{lh['ms_per_tick']['ratio_last_first']:.3f}")
        )
        checks["slm_polling_caveat"] = (
            "Polling wall-clock is lower" in result["slmLong"]["caveat"]
            and "positions" in result["slmLong"]["caveat"]
            and "3.3×" in result["slmLong"]["caveat"]
            and "7.3×" in result["slmLong"]["caveat"]
        )
        checks["slm_bistability_caveat"] = ("memorization regime" in result["slmLong"]["caveat"]
                                            and "0/40" in result["slmLong"]["caveat"])

        browser.close()

    result["consoleErrors"] = console_errors
    result["pageErrors"] = page_errors
    result["failedRequests"] = failed
    result["consoleErrorCount"] = len(console_errors)
    result["pageErrorCount"] = len(page_errors)
    result["failedRequestCount"] = len(failed)
    checks["zero_errors"] = not console_errors and not page_errors and not failed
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
