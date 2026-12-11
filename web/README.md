# Mech-Interp Viewer

Shared, build-free 3D viewer for four real datasets:

- **Flybrain (139k Connectome)** — 5,000-neuron subsample of the FlyWire
  FAFB v783 run in `reports/sample-frames.json`: 38 timeline frames with
  real `root_id`, soma xyz, cell type and per-frame LIF intensity, plus
  the closed-loop arena state.
- **Neural Twins (Run 5)** — the latest locked pair `Qwen/Qwen3.5-2B` ×
  `google/gemma-4-E4B-it` from
  `neural-twins/reports/l4-run5/metrics.json` (Run 2 and Run 3 remain
  selectable). Shows routed layers `[15, 19]`, real gates, Δmargin,
  probe and recovery numbers, plus the Stage 2A neuralese-vs-English
  table: alignment TV 0.890 vs 0.040, argmax flip 0.969 vs 0.000,
  22× steerability, held-out text KL 0.0095, donor transfer +16.90.
- **LoopScope (Phase 4)** — Nanbeige4.3-3B (22 layers × 2 loops = 44
  visits). The helix geometry is driven by
  `loopscope/reports/loopscope-frames-p23.json` +
  `phase23-metrics.json`; the Phase-4 held-out results
  (`phase4-metrics.json`) supply the logit-lens vs Patchscope decode
  (visit-17 0.05 → 0.35; Loop-2 minus Loop-1 +0.133 vs +0.020), the
  DiscoLoop cure (0.01 → 0.68, CI +0.59..+0.77), and the layer-19
  steering **null** (+0.007, CI −0.060..+0.075), drawn as a dashed
  zero-effect marker rather than a gain.
- **LoopScope P5 (Frontier)** — the fifth scene. Reads
  `loopscope/reports/phase5-frontier-frames.json` +
  `phase5-metrics.json`: the loop-count wall (selection-set n=100 contains per
  LRA/DR/PLB condition with the stock Loop-2 reference), a halting panel that
  states the sweep was not run, the measured held-out baselines
  (stock Loop 1 0.20, stock Loop 2 0.77), and a caveat HUD. The
  `H2 / H3 · 1→3` dock controls drive the threshold cursor once a sweep exists;
  with no sweep they report that and change nothing.
- **Continuous-SLM (Open Duplex)** — the Phase-4 open-ended full-duplex
  replay (`replay-phase4-openended.json`) + held-out metrics
  (`metrics-phase4-openended.json`): per-tick EVENT/GEN lanes for 26
  real episodes, category scores (fact update 35/40, barge-in 48/48,
  silent monitor 40/40 with 0 false alarms, distractor 38/40, long
  horizon 2/2), post-event latency, the 31.5-tick interruption-probe
  lead, and the 1,050-tick silence-failure band on the long episodes.

Everything displayed is read from those files at runtime. There are no
fabricated or placeholder metrics; schematic geometry (helix layout,
disco rescue radius, probe step) is labelled in the HUD. Each scene
carries a compact legend strip above the dock; the source line names
the exact JSON files.

## Run it (no build step)

Three.js r160 is loaded from jsDelivr through an import map in
`index.html` (`three` + `three/addons/`). jsDelivr is pinned to the exact
version and serves immutable ESM files; this mirrors the astronomy
viewer's CDN choice. A network connection is needed on first load; there
is no bundler, npm install or build output.

**Recommended — serve the workspace root** so both repositories resolve:

```bash
cd /home/dev/code
python3 -m http.server 8765 --bind 127.0.0.1
# open http://127.0.0.1:8765/flybrain/web/
```

`../reports/sample-frames.json` resolves inside flybrain, and
`../../neural-twins/reports/l4-run{2,3,5}/metrics.json` resolves to the
sibling repo.

**Flybrain-only serve** (Twins needs local copies of its metrics):

```bash
cd /home/dev/code/flybrain
python3 -m http.server 8765 --bind 127.0.0.1
# open http://127.0.0.1:8765/web/
```

For the Twins scene in that layout, copy the real artifacts where the
loader also looks:

```bash
mkdir -p reports/twins
cp ../neural-twins/reports/l4-run2/metrics.json reports/twins/l4-run2.json
cp ../neural-twins/reports/l4-run3/metrics.json reports/twins/l4-run3.json
cp ../neural-twins/reports/l4-run5/metrics.json reports/twins/l4-run5.json
```

The loader tries the sibling-repo path first, then `reports/twins/`, then
`web/data/`, and shows a readable error panel instead of failing blank if
none resolve.

The LoopScope and Continuous-SLM scenes use the same pattern. For a
Flybrain-only serve, copy their real artifacts into the repo:

```bash
mkdir -p reports/loopscope reports/continuous-slm
cp ../loopscope/reports/loopscope-frames-p23.json reports/loopscope/
cp ../loopscope/reports/phase23-metrics.json reports/loopscope/
cp ../loopscope/reports/phase4-metrics.json reports/loopscope/
cp ../continuous-slm/reports/replay-phase4-openended.json reports/continuous-slm/
cp ../continuous-slm/reports/metrics-phase4-openended.json reports/continuous-slm/
```

The LoopScope Phase-4 metrics are optional: the helix still renders from
the Phase-2–3 artifacts, with the decode/NULL rows showing "not loaded".

## Controls

- Scene switcher: **Flybrain (139k Connectome)** / **Neural Twins (Run 5)**
  / **LoopScope (Phase 4)** / **Continuous-SLM (Open Duplex)**. A compact
  legend strip above the dock states each scene's encoding and the
  headline real numbers.
- Camera: Reset / Top / Side / Front; drag to orbit, wheel to zoom.
  Damping is on. `R` resets, `1` / `2` / `3` / `4` switch scenes.
- Flybrain: play/pause (`Space`) and the frame scrubber drive the point
  intensity, the FPS/frame HUD and the 2D arena inset together. Click a
  point to inspect its real `root_id`, region and intensity. Mute a region
  from the inspector or the region list to lesion its points; muted counts
  and currently-spiking muted neurons are shown.
- Flybrain colour mode (left panel): **Anatomical Regions** (intensity
  ramp, the default) ↔ **SAE Functional Assemblies**. The SAE mode loads
  `reports/sae-features.json` (Track 5, `flybrain.track5_sae_features.v1`),
  joins the 5,000-neuron subsample on exact `root_id`, and colours each
  point statically by its top SAE feature (muted categorical palette).
  The legend lists each feature present in the subsample with its count
  and, from the Track 5 metadata, its dominant cell type / super-class and
  purity; features with no dominant label (including feature 0, the
  unengaged majority) are grey and labelled "unlabelled in metadata".
  Mute works by region in both modes and by SAE feature in SAE mode
  (legend rows or the inspector's feature button); mutes persist across
  mode switches. The inspector shows SAE feature + loading + anatomical
  region in both modes whenever the neuron has an assignment. If the SAE
  artifact is missing or does not join, the toggle is disabled and the
  anatomical mode is unaffected.
- Neural Twins: switch **Run 2 / Run 3 / Run 5** (Run 5 is the default).
  **Cut Link** fades/crosses the bridge arcs and reports the selected
  run's real `cut_link` numbers; **Donor-Swap** swaps the arc lanes and
  reports the real donor metrics; **Restore Link** returns to `link_on`.
  The table compares the selected run with the previous one; the Stage 2A
  block (Run 5 only) carries the neuralese-vs-English headline.
- LoopScope: click a prompt to re-light the 44-visit helix with that
  prompt's logit-lens correct probability; scrub or play the timeline.
  **Phase-4 decode** draws per-visit top-1 spokes (amber logit lens, teal
  Patchscope) and labels the informative visits. **DiscoLoop cure** draws
  the real Loop-2-exit → Loop-3-entry rescue (held-out 0.01 → 0.68).
  **Layer-19 steering (NULL)** draws the held-out null as a dashed
  zero-effect marker with its CI. **Self-healing (p2–3)** keeps the
  Phase-2–3 γ1.0 trajectories.
- Continuous-SLM: pick any of the 26 Phase-4 replay episodes (fact update,
  barge-in, silent monitor, distractor, long horizon) — seeds repeat across
  categories, so episodes are keyed by category + seed. Scrub or play the
  10 Hz tick lanes. EVENT beads are the real input tokens; GEN beads are
  the real emissions (`<idle>` dimmed); the bracket and probe track show
  the mid-event start and the reported interruption crossing.

## Data and display notes

- `root_id` values exceed `Number.MAX_SAFE_INTEGER`, so the loader reads
  the digit strings out of the raw JSON before parsing; IDs are exact.
- Neuron positions are the real Springer soma xyz (native nm), centred and
  scaled to a unit view volume. The vertical axis is exaggerated ×8 for
  legibility and labelled in the source line; no coordinates are invented.
- Point colour is the real `export_frame` intensity mapped through a
  slate → amber → white scientific ramp (gamma 1.35).
- Arena layout (10×10, goal (9,5) r0.5, obstacles (5,3)/(5,7) r0.7, three
  odor sources) is the documented `VirtualArena` default. Position,
  heading, sensory channels, episode, reward and looming flag come from
  each exported frame.
- Twins layer counts come from `load_info.n_layers_a/b`; routed layers
  from `bridge.routed_layers`; gates from `gates_final`; arc thickness
  from `mean_delta_margin_last50`; readouts from `suite4_readability`,
  `recovery_post_training` and `suite1_coercion`. Run 5 numbers come from
  `stage2a_benchmark` (`alignment_sensitivity`, `performance`, `speed`)
  and `text_preservation_check.post_training`. Run 2 Twin B is
  Phi-4-mini-instruct; Run 3 is Gemma-3-4B + LoRA; Run 5 is Gemma-4-E4B-it
  (4-bit NF4) + LoRA. Cross-run changes are directional only.
- LoopScope radius/colour come from
  `loop3_diagnosis.aggregate.per_layer_mean_resid_norm` (66 values, 3 loops
  × 22 layers); node brightness from each prompt's `correct_prob`; the
  neuron table from `neuron_discovery.top_flip_z`. Phase-4 rows come from
  `d1_decode.per_visit` (logit/Patchscope top-1 per visit),
  `d1_decode.lenses` (paired Loop2−Loop1 deltas + CIs),
  `d2_heldout.steering` (β0.35 null), `d2_heldout.loop3` (DiscoLoop) and
  `deliverable_status` (LoopMax not run). The steering toggle is a null by
  design: the dashed marker is the honest zero effect, not a gain.
- Continuous-SLM lane beads are the real `channel`/`role`/`input_text`/
  `emitted_text` per tick from `replay-phase4-openended.json`. Category
  scores aggregate `streaming_scores_by_category`; latency, probes, the
  polling/turn-based baselines and long-horizon numbers come from
  `metrics-phase4-openended.json`. The caveat states the cat-5 silence
  failure, the polling wall-clock artefact (parallel re-forwards, not fewer
  positions), and the single-seed bistability.

## QA

`reports/viewer-qa/qa-phase4.py` drives the Phase-4 build: it serves the
workspace root, switches all four scenes by click and by keys 1–4,
exercises every new toggle and episode, parses `phase4-metrics.json`,
`metrics-phase4-openended.json` and `l4-run5/metrics.json`, and asserts the
rendered DOM strings match those files. Screenshots are named by scene
(`scene-flybrain.png`, `scene-twins-run5.png`, `scene-loopscope*.png`,
`scene-continuous-slm*.png`). `viewer-qa-p23/` and `viewer-qa-sae/` keep the
earlier Phase-2–3 / SAE passes.

## Files

```
web/
  index.html
  css/viewer.css
  js/app.js               shared renderer, scene switch, timers, HUD wiring
  js/flybrain-scene.js    point cloud, picking, region mute
  js/twins-scene.js       towers, layer slabs, routed Bezier arcs, states
  js/loopscope-scene.js   visit helix, Loop-3 extension, P4 decode, null steering
  js/slm-scene.js         Phase-4 event/gen tick lanes, pivot + probe marks
  js/arena.js             2D arena inset
  js/colors.js            intensity + SAE ramps
  js/scene-util.js        shared sprites, textures, norm ramp
  js/data.js              runtime loaders + exact root_id parsing
  README.md
```

QA screenshots for the shipped build live in `reports/viewer-qa/`.
They were captured by a headless Chromium/Playwright run on the Contabo
VPS (SwiftShader WebGL), with zero console errors, zero page errors and
zero failed requests. `qa-result.json` in that folder records the
renderer string and the interaction checks.
