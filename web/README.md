# Mech-Interp Viewer

Shared, build-free 3D viewer for two real datasets:

- **Flybrain (139k Connectome)** — 5,000-neuron subsample of the FlyWire
  FAFB v783 run in `reports/sample-frames.json`: 38 timeline frames with
  real `root_id`, soma xyz, cell type and per-frame LIF intensity, plus
  the closed-loop arena state.
- **Neural Twins (Wiretap)** — the Qwen3-4B ↔ Phi-4-mini (Run 2) and
  Qwen3-4B ↔ Gemma-3-4B + LoRA (Run 3) latent-bridge runs from
  `neural-twins/reports/l4-run{2,3}/metrics.json`: layer counts, routed
  layers `[21, 27]`, gates, Δmargin, probe and recovery numbers.

Everything displayed is read from those files at runtime. There are no
fabricated or placeholder metrics.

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
`../../neural-twins/reports/l4-run{2,3}/metrics.json` resolves to the
sibling repo.

**Flybrain-only serve** (Twins needs local copies of its metrics):

```bash
cd /home/dev/code/flybrain
python3 -m http.server 8765 --bind 127.0.0.1
# open http://127.0.0.1:8765/web/
```

For the Twins scene in that layout, copy the two real artifacts where
the loader also looks:

```bash
mkdir -p reports/twins
cp ../neural-twins/reports/l4-run2/metrics.json reports/twins/l4-run2.json
cp ../neural-twins/reports/l4-run3/metrics.json reports/twins/l4-run3.json
```

The loader tries the sibling-repo path first, then `reports/twins/`, then
`web/data/`, and shows a readable error panel instead of failing blank if
none resolve.

## Controls

- Scene switcher: **Flybrain (139k Connectome)** / **Neural Twins (Wiretap)**.
- Camera: Reset / Top / Side / Front; drag to orbit, wheel to zoom.
  Damping is on. `R` resets, `1` / `2` switch scenes.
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
- Neural Twins: switch **Run 2 / Run 3**; **Cut Link** fades/crosses the
  bridge arcs and reports the real `cut_link` suite numbers; **Donor-Swap**
  swaps the arc lanes and reports the real donor metrics; **Restore Link**
  returns to `link_on`.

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
- Layer counts come from `load_info.n_layers_a/b`; routed layers from
  `bridge.routed_layers`; arc opacity from `gates_final`; arc thickness
  from `mean_delta_margin_last50`; the readouts use `suite4_readability`,
  `recovery_post_training` and `suite1_coercion.donor_swap_delta_margin`.
  If a metrics file lacks layer counts, the documented architecture is
  used and labelled in the panel.
- Run 2 Twin B is Phi-4-mini-instruct (Gemma was gated without an HF
  token); Run 3 is Gemma-3-4B plus rank-16 LoRA on layers 21–33. The
  table states both runs side by side; cross-run comparisons are
  directional only.

## Files

```
web/
  index.html
  css/viewer.css
  js/app.js             shared renderer, scene switch, timeline, HUD wiring
  js/flybrain-scene.js  point cloud, picking, region mute
  js/twins-scene.js     towers, layer slabs, routed Bezier arcs, states
  js/arena.js           2D arena inset
  js/colors.js          intensity ramp
  js/data.js            runtime loaders + exact root_id parsing
  README.md
```

QA screenshots for the shipped build live in `reports/viewer-qa/`.
They were captured by a headless Chromium/Playwright run on the Contabo
VPS (SwiftShader WebGL), with zero console errors, zero page errors and
zero failed requests. `qa-result.json` in that folder records the
renderer string and the interaction checks.
