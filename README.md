# img2bez

Trace bitmap glyph images to bezier contours and insert them directly into UFO font sources.

Designed for agentic AI type design pipelines — takes scanned or rendered letterforms and produces cubic outlines ready for editing or compilation into fonts. The tracer aims for production-quality type design structure: points at extrema with H/V handles, straight segments as lines, points at inflections, G2-harmonized smooth joins, and the minimum number of points needed to render the shape (see [docs/autotracing-research.md](docs/autotracing-research.md) for the research and design rationale).

Built on the [Linebender](https://linebender.org) ecosystem: [kurbo](https://crates.io/crates/kurbo) for bezier curve math and optimal curve fitting via [`fit_to_bezpath_opt`](https://docs.rs/kurbo/latest/kurbo/fn.fit_to_bezpath_opt.html), and [norad](https://crates.io/crates/norad) for UFO reading/writing.

![Autoresearch specimen for "a": the reference outline structure, rendered preview, and debug overlay (top row) next to the traced output (bottom row)](docs/images/specimen_stress_a.png)

*An autoresearch specimen: the reference outlines (top row) against the traced
output (bottom row), with point structure, rendered previews, and overlay
diffs. Generated with `./render-specimen.sh --text a`.*

## Installation

```bash
cargo install --git https://github.com/eliheuer/img2bez
```

### Autoresearch visualizations (optional)

The autoresearch loop uses a repo-local Python venv and the
[`eliheuer/drawbot-skia`](https://github.com/eliheuer/drawbot-skia) fork to
render glyphs and specimen images. The venv is created at
`./.venv-autoresearch`:

```bash
./autoresearch/setup.sh
```

The trace stress gate writes a 2048x2048 specimen image with two rows
(`input/reference` and `output/trace`) and three columns (`outline structure`,
`rendered preview`, and `red overlay`):

```bash
./render-specimen.sh
./render-specimen.sh --text aRE
./render-specimen.sh --chars "ش"
./render-specimen.sh --text "&" -- --accuracy 4 --alphamax 0.8
```

Edit `autoresearch/render_specimen.py` to tune the DrawBot layout, grid,
colors, typography, and technical footer.

Or to use as a library, add to your `Cargo.toml`:

```toml
[dependencies]
img2bez = { git = "https://github.com/eliheuer/img2bez" }
```

## Quick start

```bash
# Basic usage: trace a glyph image and insert it into a UFO source
img2bez --input glyph.png \
  --output MyFont.ufo \    # target UFO (must already exist)
  --name A \               # glyph name in the UFO
  --unicode 0041           # Unicode codepoint in hex

# With font metrics: scale and position the outline to match your UPM
img2bez --input glyph.png \
  --output MyFont.ufo \
  --name A \
  --unicode 0041 \
  --target-height 1024 \    # ascender - descender in font units
  --y-offset -256 \         # shift down by the descender value
  --grid 2                  # snap coordinates to a 2-unit grid

# Compare the traced output against a reference glyph
img2bez --input glyph.png \
  --output MyFont.ufo \
  --name A \
  --unicode 0041 \
  --reference MyFont.ufo/glyphs/A_.glif
```

## CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `-i, --input` | required | Input image (PNG, JPEG, BMP) |
| `-o, --output` | required | Output UFO path |
| `-n, --name` | required | Glyph name |
| `-u, --unicode` | — | Unicode codepoint (hex, e.g. `0041`) |
| `-w, --width` | auto | Advance width (auto-computed from bbox if omitted) |
| `--target-height` | 1000 | Target height in font units (ascender - descender) |
| `--y-offset` | 0 | Y offset after scaling (typically the descender) |
| `--grid` | 0 | Grid size for coordinate snapping (0 = off) |
| `--accuracy` | 2.0 | Curve fitting accuracy in font units (smaller = tighter) |
| `--alphamax` | 1.0 | Corner detection (0.6-0.8 for geometric type, 1.0 for organic) |
| `--smooth` | 0 | Polygon smoothing iterations (0 = off) |
| `--chamfer` | 0 | Chamfer size (0 = off) |
| `--threshold` | Otsu | Fixed brightness threshold (0-255), overrides Otsu |
| `--invert` | false | Invert image before tracing |
| `--smooth-only` | false | Use experimental extrema-only smooth curve fitting (legacy pipeline) |
| `--global-fit` | false | Use global curve fitting for better visual silhouette fidelity (legacy pipeline) |
| `--legacy-fit` | false | Force the legacy binary-threshold pipeline instead of the sub-pixel default |
| `--reference` | — | Reference `.glif` for quality evaluation |

## Library usage

```rust
use img2bez::{trace, TracingConfig};
use std::path::Path;

let config = TracingConfig {
    target_height: 1088.0,
    y_offset: -256.0,
    grid: 2,
    ..TracingConfig::default()
};

let result = trace(Path::new("glyph.png"), &config)?;
// result.paths: Vec<kurbo::BezPath>
// result.advance_width: f64
// result.contour_types: Vec<ContourType>
```

## Pipeline overview

The default pipeline traces the grayscale image directly, using the
anti-aliasing for sub-pixel boundary accuracy. Aliased or 1-bit sources are
detected automatically and routed through the legacy binary pipeline
(also available explicitly via `--legacy-fit`).

```
 Input image (grayscale)
      |
 0. Routing ─── lib.rs
      ├── nearest-upscaled sources downscaled to true resolution
      └── no anti-aliasing at the ink boundary → legacy pipeline
      |
 Default: sub-pixel typefit            Legacy: binary potrace-style
      |                                     |
 1. Marching-squares iso-contours      1. Threshold (Otsu or fixed)
    at the threshold level                ─── bitmap.rs
    ─── vectorize/subpixel.rs          2. Pixel-edge contour extraction
 2. Resample + adaptive smoothing         ─── vectorize/decompose.rs
 3. Curvature features: corners,       3. Optimal polygon approximation
    straights, tangent points,            ─── vectorize/polygon.rs
    extrema, inflections, chamfers     4. Alpha-based corner detection
 4. Constrained cubic fitting             + curve fitting
    (H/V tangents at extrema;             ─── vectorize/curve.rs
    inflection split; kurbo fallback)
 5. Corner reconstruction, G1 align,
    G2 harmonization
    ─── vectorize/typefit.rs
      |
 6. Post-processing ─── cleanup/
      ├── Contour direction (CCW outer, CW counter)
      ├── Grid snapping
      ├── H/V handle correction
      └── Optional chamfer insertion
      |
 7. Reposition + advance width ─── metrics.rs
      |
 8. UFO output ─── ufo.rs
```

## Tracing quality

Structural scores from the autoresearch stress gate (clean renders of the
reference font, traced and compared against the reference UFO outlines:
point count and placement, line/curve structure, H/V handles, matched
reference points). Updated 2026-06-09.

| Glyph | Score | Structure (trace vs reference) | Matched ref points |
|-------|-------|-------------------------------|--------------------|
| o | 1.000 | 8c+0l vs 8c+0l | 8/8 |
| O | 1.000 | 8c+0l vs 8c+0l | 8/8 |
| w | 0.993 | 1c+27l vs 0c+28l | 28/28 |
| v | 0.984 | 0c+15l vs 0c+16l | 16/16 |
| q | 0.975 | 8c+11l vs 8c+11l | 19/19 |
| a | 0.968 | 13c+14l vs 12c+15l | 26/27 |
| c | 0.963 | 8c+8l vs 8c+8l | 16/16 |
| e | 0.954 | 8c+9l vs 8c+10l | 17/18 |
| g | 0.950 | 12c+11l vs 12c+12l | 23/24 |
| G | 0.950 | 11c+15l vs 8c+18l | 26/26 |
| 3 | 0.946 | 14c+12l vs 12c+14l | 25/26 |
| s | 0.943 | 13c+10l vs 12c+10l | 19/22 |
| d | 0.939 | 10c+9l vs 8c+11l | 19/19 |
| p | 0.939 | 10c+9l vs 8c+11l | 19/19 |
| u | 0.936 | 5c+14l vs 4c+15l | 18/19 |
| R | 0.933 | 8c+19l vs 6c+20l | 24/26 |
| b | 0.925 | 11c+9l vs 8c+11l | 19/19 |
| B | 0.915 | 10c+15l vs 8c+16l | 21/24 |
| 0 | 0.915 | 8c+1l vs 8c+0l | 7/8 |
| Q | 0.913 | 13c+11l vs 10c+14l | 24/24 |
| C | 0.908 | 10c+8l vs 8c+8l | 16/16 |
| n | 0.906 | 5c+15l vs 4c+15l | 15/19 |
| 8 | 0.905 | 20c+0l vs 16c+2l | 18/18 |
| m | 0.891 | 12c+18l vs 8c+21l | 26/29 |

### Full basic Latin sweep

All of a–z, A–Z, 0–9 traced individually against the reference UFO
(2026-06-09). Mean **0.955**, 10 glyphs at a perfect 1.000; 61/62 pass
the stress gate ("2" is a marginal point-count fail).

| Glyph | Score | Glyph | Score | Glyph | Score | Glyph | Score |
|-------|-------|-------|-------|-------|-------|-------|-------|
| 1 | 1.000 | J | 0.982 | Z | 0.950 | R | 0.933 |
| E | 1.000 | t | 0.982 | g | 0.950 | n | 0.932 |
| F | 1.000 | w | 0.982 | 9 | 0.949 | Q | 0.927 |
| H | 1.000 | 4 | 0.981 | 3 | 0.946 | N | 0.925 |
| I | 1.000 | x | 0.981 | D | 0.946 | 0 | 0.915 |
| L | 1.000 | q | 0.975 | 6 | 0.944 | B | 0.915 |
| O | 1.000 | z | 0.972 | s | 0.943 | r | 0.912 |
| T | 1.000 | M | 0.971 | G | 0.942 | C | 0.908 |
| i | 1.000 | a | 0.968 | p | 0.941 | 8 | 0.905 |
| o | 1.000 | K | 0.967 | b | 0.939 | m | 0.891 |
| A | 0.990 | k | 0.967 | d | 0.939 | S | 0.884 |
| j | 0.987 | c | 0.963 | U | 0.937 | 7 | 0.852 |
| P | 0.986 | X | 0.958 | h | 0.936 | y | 0.841 |
| V | 0.984 | Y | 0.958 | u | 0.936 |  |  |
| f | 0.984 | W | 0.955 | 5 | 0.934 |  |  |
| v | 0.984 | e | 0.954 | l | 0.934 |  |  |


Mean over the core a/c/e/g/s/v/R/B/n/o sweep: **0.952** (legacy
pipeline: 0.878). Regenerate any row with:

```bash
./render-specimen.sh --no-build --no-open --text "o" -w /tmp/sweep-o
grep stress_ /tmp/sweep-o/structural_summary.txt
```

## Features

- **Sub-pixel boundary extraction**: marching squares on the grayscale at
  the threshold iso-level keeps the ~0.1px accuracy that anti-aliasing
  carries, instead of quantizing to binary first
- **Type-design structure detection**: on-curve points are placed where a
  designer puts them — extrema (H/V handles), tangent points, inflections,
  corners, chamfers — and nowhere else
- **Constrained cubic fitting**: tangent directions are fixed (exactly H/V
  at extrema) and only handle lengths are solved; kurbo's near-optimal
  `fit_to_bezpath_opt` handles sections that genuinely need subdivision
- **G2 harmonization**: smooth joins get the Glyphs/FontLab equal-curvature
  treatment after G1 alignment
- **Corner reconstruction**: rasterization-rounded corners between straight
  edges are rebuilt as sharp line intersections
- **Grid snapping**: on-curve points snap to an integer grid while off-curve
  handles preserve curve accuracy
- **Rayon parallelism**: contours are fitted in parallel
- **Raster IoU evaluation**: compare traced output against a reference with
  pixel-level accuracy

## Cargo features

| Feature | Default | Description |
|---------|---------|-------------|
| `ufo` | yes | UFO output via norad |
| `cli` | yes | Command-line binary (implies `ufo`) |

## Debug environment variables

Prefix your command with `VAR=1` to enable debug output for a single run:

```bash
IMG2BEZ_DEBUG_SPLITS=1 img2bez --input glyph.png --output MyFont.ufo --name A
```

| Variable | Effect |
|----------|--------|
| `IMG2BEZ_DEBUG_BITMAP` | Save thresholded bitmap as `debug_threshold.png` |
| `IMG2BEZ_DEBUG_PIXELS` | Print raw pixel contour stats |
| `IMG2BEZ_DEBUG_RAW_CONTOUR` | Skip polygon optimization, use raw pixel points |
| `IMG2BEZ_DEBUG_NO_ADJUST` | Skip sub-pixel vertex refinement |
| `IMG2BEZ_DEBUG_POLYGON` | Output polygon as straight lines (no curve fitting) |
| `IMG2BEZ_DEBUG_SPLITS` | Print split-point analysis per contour |
| `IMG2BEZ_DEBUG_FIT` | Print per-section curve fitting details |
| `IMG2BEZ_DEBUG_TYPEFIT` | Print sub-pixel pipeline splits, line sections, and fit errors |
| `IMG2BEZ_DEBUG_NO_CLEANUP` | Skip all post-processing |
| `IMG2BEZ_DEBUG_PIXELDIFF` | Save 1:1 pixel diff image |

## Autoresearch

An overnight research loop that autonomously improves img2bez by tracing
hand-drawn reference glyphs and comparing raster + vector quality metrics.
Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

### How it works

```
reference.ufo (hand-drawn glyphs)
      |
render_glyph.py  →  glyph.png   (drawbot-skia renders each .glif to bitmap)
      |
img2bez          →  traced.glif  (trace the bitmap back to bezier outlines)
      |
--reference flag →  metrics     (raster IoU + weighted vector quality score)
      |
agent loop       →  keep/discard  (Claude proposes changes, keeps if mean_iou improves)
```

### Running a session

```bash
# 1. Create a research branch
git checkout -b autoresearch/$(date +%b%d | tr A-Z a-z)

# 2. Prepare the repo-local Python venv
./autoresearch/setup.sh

# 3. Run the experiment harness
./autoresearch/run_experiment.sh

# 4. Tell Claude to follow the instructions and run overnight
# "Follow autoresearch/program.md and improve img2bez"
```

The autoresearch scripts create and reuse `./.venv-autoresearch` by default.
Dependencies are installed from `autoresearch/requirements.txt`, including
`drawbot-skia` from `eliheuer/drawbot-skia`. Override the venv location with
`IMG2BEZ_AUTORESEARCH_VENV=/path/to/venv` if needed.

### Current baseline

Reference font: **Virtua Grotesk Regular** (`autoresearch/reference.ufo` →
symlink to `~/GH/repos/virtua-grotesk/sources/VirtuaGrotesk-Regular.ufo`)

Glyphs tested: A–Z + a–z (52 glyphs, all with real hand-drawn outlines)

| Metric | Baseline |
|--------|----------|
| mean_iou | 90.39% |
| mean_score | 0.804 |
| glyphs_ok | 51/52 |

Established on commit `82acffa` (2026-03-20). Results logged to
`autoresearch/results.tsv` (gitignored).

### Switching reference fonts

```bash
# Point at a different UFO
ln -sf /path/to/other.ufo autoresearch/reference.ufo

# Or override per-run without changing the symlink
REFERENCE_UFO=/path/to/other.ufo ./autoresearch/run_experiment.sh

# Run a focused subset of glyphs
GLYPHS_FILTER="O S G" ./autoresearch/run_experiment.sh
```

### Files

| File | Purpose |
|------|---------|
| `autoresearch/program.md` | Full instructions for Claude to follow as the research agent |
| `autoresearch/ensure_venv.sh` | Repo-local Python venv bootstrap for autoresearch scripts |
| `autoresearch/requirements.txt` | Python dependencies for rendering and reports |
| `autoresearch/run_experiment.sh` | Experiment harness: render → trace → evaluate → report |
| `autoresearch/render_glyph.py` | Render a `.glif` to PNG via drawbot-skia |
| `autoresearch/render_specimen.py` | Render 2048x2048 DrawBot specimen/debug sheets |
| `autoresearch/run_trace_stress_gate.sh` | Composite glyph stress gate and specimen generator |
| `autoresearch/setup.sh` | One-time setup check |
| `autoresearch/results.tsv` | Experiment log (gitignored, maintained by the agent) |
| `autoresearch/reference.ufo` | Symlink to reference UFO (gitignored) |
| `render-specimen.sh` | Root-level wrapper for rendering and opening specimen sheets |

## License

MIT
