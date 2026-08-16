# AI Tell — Self-Audit

Upload an image you already know is AI-generated (or AI-assisted). Get back
a scored breakdown of exactly which **generic AI tells** it's carrying —
default accent colors, uncanny symmetry, uniform grids, dead-center
composition, stock-photo blandness — plus a concrete fix for each one.

This is **not** an "is this AI or real?" detector. That's a much harder,
much less reliable problem (published benchmarks put general-purpose vision
models at ~55-62% accuracy on that task with generic prompts). This tool
assumes you already know the image is AI-made and instead answers: *does it
look generic, and specifically why?* That's a compositional/aesthetic
critique task, which is tractable to score deterministically.

## What actually runs (no API key required)

The default and only-required path is a **local heuristic engine**
(`analysis.py`) built on Pillow + numpy:

1. **Default accent color** — samples pixels for proximity to Tailwind/shadcn
   default hues (violet-500, indigo-500, blue-500/600, purple-600).
2. **Mirror symmetry** — flips the image and measures left/right pixel
   similarity; near-perfect symmetry is a common AI-face and AI-hero tell.
3. **Grid uniformity** — scans a 4×4 grid and measures cell-to-cell color
   variance; low variance reads as an equal-weight card grid with no
   hierarchy.
4. **Dead-center composition** — computes the centroid of visual "edge
   energy" in the frame; a centroid near the exact middle flags the
   centered-hero-then-button default.
5. **Stock-photo blandness** — measures saturation and luminance spread;
   both low reads as flat, shadowless, generic lighting.

Every check returns a 0–100 score, whether it triggered, a plain-language
detail line, and a specific fix. No model weights, no training data, no
network call — it's a statistical proxy for the checklist, which is honest
about being a proxy rather than a black-box "AI score."

### Optional enhancement (needs a key)

`llm_critique.py` will call Claude's vision model for a short qualitative
critique **if and only if** `ANTHROPIC_API_KEY` is set (see
`.env.example`). Without it, that section simply doesn't appear — the
heuristic scorecard is the whole demo.

## Run it

```bash
pip install -r requirements.txt

# Path A — zero server, 30-second demo, prints scores for two bundled samples
python demo.py

# Path B — the actual app, upload your own image in a browser
python app.py
# then open http://127.0.0.1:5050
```

There's also a JSON API for scripting:

```bash
curl -s -X POST -F "image=@samples/ai-slop-example.png" \
  -H "Accept: application/json" \
  http://127.0.0.1:5050/analyze
```

## 30-second demo path

1. `python demo.py` — scores the two bundled synthetic samples
   (`samples/ai-slop-example.png`, an obvious default-purple uniform grid,
   vs. `samples/directed-example.png`, an asymmetric off-center composition)
   and prints both scorecards to the terminal. No setup beyond `pip install`.
2. Or: `python app.py`, open the browser, drag in any screenshot or
   AI-generated image, click "Run the audit," read the scorecard.

## What works

- Full pipeline: upload → heuristic scoring → rendered scorecard with
  per-check fixes, both as an HTML page and as JSON (`/analyze`,
  `/api/analyze`).
- Deterministic, explainable scores — every number traces to a specific
  pixel-level computation, documented above.
- Zero external dependencies at runtime beyond Pillow/numpy/Flask; zero
  API keys required for the default path.
- Input validation (file type, corrupt-image handling, 10MB upload cap).

## What's missing / cut for scope

- **No persistence.** Nothing is saved to disk or a database — each request
  is scored in memory and discarded. Fine for a single-user demo; a real
  product would want history/comparison across uploads.
- **No batch upload.** One image at a time, by design (see validation.md
  in the parent god-mode folder — batch was explicitly cut from night-one
  scope).
- **Grid-uniformity and symmetry checks are proxies, not perfect
  detectors.** They're tuned against synthetic test cases (see `demo.py`
  output) and behave sensibly there, but haven't been validated against a
  large labeled set of real AI-slop vs. real photography. A production
  version would want that validation pass.
- **LLM enhancement layer is untested against a live key** — `llm_critique.py`
  is written and wired in, but the demo environment has no
  `ANTHROPIC_API_KEY`, so that code path has not been exercised end-to-end
  (only its "key absent" branch has been run, which is the default and only
  required path).
- No auth, no rate limiting, no production WSGI server (Flask dev server
  only) — not needed for a local demo, would be needed to deploy publicly.

## What a human needs to do to ship this

1. Decide if the heuristic thresholds (all the `ACCENT_MATCH_DISTANCE`,
   `>= 65`, `/ 900`-style constants in `analysis.py`) need calibration
   against real examples — right now they're tuned against hand-built
   synthetic test cases, not a labeled dataset.
2. If shipping the LLM-enhanced mode: get an Anthropic API key, set it in
   `.env` (copy from `.env.example`), and actually run a request through
   `llm_critique.py` to confirm the live call works (untested in this
   build).
3. Put a production WSGI server (gunicorn/waitress) in front of it and add
   basic rate limiting before exposing it publicly — the Flask dev server
   used here says so itself on startup.
4. Decide on image size/storage policy if this grows beyond a stateless
   single-request tool.

## Repo

- Path: `~/projects/godmode-builds/ai-tell-self-audit`
- Branch: `godmode/2026-08-16-job1`
