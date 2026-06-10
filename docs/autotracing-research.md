# Autotracing for type design: research notes and pipeline design

*June 2026. Background research and design rationale for the img2bez
sub-pixel ("typefit") tracing pipeline.*

## Goal

Produce production-ready type design outlines from glyph images:
outlines that need minimal manual editing, stay as close as possible to
the source shapes, and follow professional drawing conventions. The
quality bar is what you would see in a well-drawn font source (e.g.
Virtua Grotesk), evaluated with `./render-specimen.sh` against
reference UFOs.

## Research

### Drawing conventions (Ohno Type, "Drawing Vectors")

<https://ohnotype.co/blog/drawing-vectors> gives the rules a designer
follows; the tracer should produce structure that already obeys them:

- **Minimum points.** Use as few points as the shape needs; extra
  points make editing painful.
- **Points at extrema.** Anchor points sit at the highest, lowest,
  leftmost, and rightmost positions of every curve, with handles
  leaving exactly horizontally or vertically.
- **Points at inflections.** Where a curve changes directional bias
  (an `s` spine, a bowl flowing into a leg), place a point with
  handles extending in opposite directions.
- **Corners may have angled handles**; everything else should be H/V.
- **Balanced tension.** The line connecting two on-curve points often
  parallels the line connecting their handles.

### Near-optimal cubic fitting (Raph Levien / kurbo)

<https://raphlinus.github.io/curves/2021/03/11/bezier-fitting.html>

Kurbo's `fit_to_bezpath_opt` implements a near-optimal cubic fit:
endpoint tangents are taken from the source, and the two free handle
lengths are solved by matching the signed area (Green's theorem) and
first moment of the source curve, reducing the search to a quartic
whose roots cover all candidate cubics — no local-minimum traps. The
`_opt` variant also chooses globally optimal subdivision points,
giving the minimum number of segments for a target accuracy. img2bez
uses this as the fallback fitter; sources implement the
`ParamCurveFit` trait.

### G2 continuity / harmonization (Glyphs, FontLab, Simon Cozens)

<https://gist.github.com/simoncozens/3c5d304ae2c14894393c6284df91be5b>

Font editors "harmonize" a smooth join between two cubics
(`a0 a1 a2 a3` and `b0 b1 b2 b3`, `a3 = b0`) for equal curvature
(G2) on both sides:

1. Intersect the handle lines `a1–a2` and `b1–b2` at `d`.
2. `p0 = |a1a2| / |a2d|`, `p1 = |db1| / |b1b2|`, `p = sqrt(p0 · p1)`.
3. Move the on-curve point to `t = p / (p + 1)` of the way along
   `a2 → b1`.

This is the curvature-comb-equalizing rule used by the Harmonize
tools in Glyphs and FontLab. img2bez applies it (with a displacement
cap) at every smooth join after G1 alignment.

### Why potrace-style pipelines fall short for type

img2bez's legacy pipeline is potrace-shaped: threshold to binary,
trace pixel edges, approximate with a polygon, classify corners with
the *alpha* parameter, fit curves per section. Two structural
problems:

1. **Thresholding discards the anti-aliasing.** AA carries ~0.1 px of
   boundary position information; binary pixel data quantizes it to
   ±0.5 px. Every downstream decision (straight vs. curve, corner
   vs. smooth, extremum location) then needs noise-tolerant
   heuristics that are fragile precisely at the places type cares
   about (flat extrema, shallow joins, overshoot regions).
2. **Alpha conflates deviation with sharpness.** Potrace's alpha
   measures how far a polygon vertex deviates from its neighbors'
   chord; on a large smooth arc with long polygon facets this is
   large even though the turn is shallow, producing false corners at
   the flattest part of an `o` — exactly where a designer wants a
   single smooth extremum point.

## The typefit pipeline

Implemented in `src/vectorize/subpixel.rs` and
`src/vectorize/typefit.rs`; routed from `src/lib.rs`. The legacy
pipeline remains for aliased sources and behind `--legacy-fit`.

### 1. Sub-pixel boundary extraction (`subpixel.rs`)

Marching squares over the *grayscale* image at the threshold
iso-level, with linear interpolation along grid edges. Saddle cells
are disambiguated with the center average. Crossings are chained into
closed loops via edge keys; keys are sorted so extraction is fully
deterministic (a contour's start point must not depend on hash
order — sub-pixel shifts flip marginal classifications). Verified
accuracy on a synthetic AA disk: < 0.35 px.

Routing guards in `lib.rs`:

- `downscale_if_blocked`: nearest-neighbor-upscaled sources quantize
  the AA into uniform 2×2 blocks; the image is downscaled back to its
  true resolution first. The detector requires essentially *all*
  blocks uniform — a normal render's flat background already makes
  most blocks uniform.
- `has_antialiased_boundary`: if the ink edge has no gradient pixels
  (1-bit scans, aliased renders), fall back to the legacy pipeline,
  whose staircase handling was built for that input class.

### 2. Resampling and adaptive smoothing

The boundary is resampled at 1 px arc-length spacing and smoothed
with a small Gaussian (σ = 1.2 samples). If the smoothed boundary
still looks noisy — mean |turn| per sample above 0.10 rad, or a
corner detected more often than once per 30 samples (impossible for
real type) — σ escalates ×1.8 up to four times. Clean AA renders
never escalate; degraded sources get progressively stronger
smoothing.

### 3. Curvature-based structure detection

All features come from the turn-angle signal of the smoothed
polyline, mirroring where a designer puts points:

- **Corners**: turn concentrated in a ±1-sample window (≥ 12°) that
  also dominates the surrounding ±5-sample window (≥ 55%). This
  separates a sharp 20° serif join (impulse) from a tight smooth arc
  (distributed turn).
- **Straight runs**: maximal runs whose chord deviation stays under
  `max(0.15 px, 0.005 × chord)`. A line's deviation is flat noise; an
  arc's grows quadratically with chord length, so a *linear* envelope
  separates them at every scale. Runs start scanning from a corner so
  a run wrapping the array seam isn't split. Run ends snap to nearby
  splits (nearest within 8 samples — the corner-rounding zone that
  smoothing creates).
- **Tangent points**: straight-run endpoints; the adjacent curve's
  end tangent is constrained to the line direction.
- **Extrema**: derivative sign changes of x/y with plateau collapsing,
  ≥ 1 px prominence (a scan that runs into a structural boundary
  while still receding counts as prominent), localized by a
  least-squares parabola vertex over ±14 samples and clamped clear of
  the standoff zones. Extrema may sit close to corners (5 samples) —
  real designs put bowl extrema within ~10 px of crossbar corners —
  but not close to straight runs (8 samples), where they would be
  edge noise on the line itself.
- **Inflections**: persistent sign changes of smoothed curvature,
  with a standoff so they never crowd other points.
- **Chamfers**: a short (≤ 16-sample) corner-to-corner section that is
  straight within 1.2 px is emitted as a line. Straight-run detection
  cannot see these: the corner-rounding zones at both ends leave no
  clean interior samples.

### 4. Constrained fitting

Each curved section is fitted with a Schneider-style least-squares
cubic whose end tangent *directions* are fixed (exact H/V at extrema,
the line direction at tangent points, axis-snapped free directions at
corners within 15°), solving only the two handle lengths, with Newton
reparameterization. Fixing tangents is what makes the fit robust to a
split point sitting a few pixels off the true extremum — and the
handles come out exactly H/V by construction.

If the single cubic misses tolerance, the section is split at its
dominant curvature-sign change (a designer's inflection point — e.g.
an `R` bowl flowing into the leg crotch) and both halves are fitted
with a shared tangent at the split. Only if that also fails does
kurbo's `fit_to_bezpath_opt` subdivide freely.

### 5. Cleanup passes

- **Corner-sliver reconstruction**: a tiny curve (≤ 12 px) squeezed
  between two lines is a rasterization-rounded corner (e.g. the inner
  crotch of a `v`); the lines are extended to their sharp
  intersection, as a designer would draw it.
- **G1 alignment**: at smooth joins, handles are rotated to a shared
  direction (the axis at extrema, the line direction at line joins,
  the bisector elsewhere).
- **G2 harmonization**: the Cozens/Glyphs rule above, two passes,
  with the on-curve displacement capped at 2 px.

The existing post-processing (winding correction, grid snapping, H/V
line snapping) runs unchanged downstream.

## Raster-loss refinement

The typefit stages fit curves to the extracted iso-contour — a
boundary-sample objective. `vectorize/rasterfit.rs` adds an optional
refinement (on by default, `--no-refine` to disable) that re-scores
candidate outlines directly against the source grayscale, borrowing
the central idea of differentiable vector graphics rasterization
([diffvg](https://people.csail.mit.edu/tzumao/diffvg/)): near the
outline, a pixel's ink coverage is approximately a linear ramp in its
signed distance to the path, so an area-based loss over the boundary
band is smooth in the curve parameters. Because the initial outline is
already sub-pixel accurate, no autodiff is needed — handle lengths are
solved by golden-section coordinate descent (including the
mean/difference directions, since arc fitting produces a narrow loss
valley along alpha + beta ≈ const).

Type-design structure is preserved by construction: handle directions
never change (H/V handles stay exact), on-curve points never move, and
corner/extremum/tangent joints are never touched. Two passes run:

- **Merge**: adjacent same-turning cubics whose shared joint was
  created by fit subdivision are replaced by one cubic when the
  optimized single cubic reproduces the raster well in absolute terms
  (band loss ≤ 0.04 — measured good merges score 0.01–0.04, bad ones
  0.06+), or loses almost nothing against the RE-optimized pair. The
  fair pair baseline matters: comparing against the pair as fitted
  makes every merge look good simply because one side was optimized.
- **Polish**: a cubic's handle lengths are re-optimized only when its
  current fit is clearly poor (loss ≥ 0.02), optimization improves it
  by ≥ 30%, and the result genuinely fits (loss ≤ 0.02). The dead-band
  is what prevents regressions: marginal raster gains are not worth
  perturbing handles the contour fit already placed well, and
  mis-segmented sections (where no handle length fixes the fit) are
  left for structural work instead of shuffled.

This lifted S 0.884→0.927, C 0.908→0.945, s 0.943→0.977, U
0.937→0.964, and brought `2` from the one stress-gate failure (23
points vs 19) to a pass at 0.912, with the other 57 glyphs
byte-identical.

## Evaluation

`./render-specimen.sh --no-build --no-open --text X -w DIR` renders a
specimen and writes `DIR/structural_summary.txt` with per-glyph
score, segment counts, H/V-handle ratio, and matched reference
points. `IMG2BEZ_DEBUG_TYPEFIT=1` prints each contour's split list,
line sections, chosen smoothing sigma, and constrained-fit errors.

Current results live in the README's "Tracing quality" table.

## Known limitations / future work

- `m`/`Q`/`C` hover around 0.88–0.91: junction micro-structure
  (multiple arches, tail joins) still produces an extra point or a
  diagonal handle here and there.
- The harmonization pass enforces G2 only pairwise at joins; a global
  curvature-energy polish (or Euler-spiral/hyperbezier intermediate
  representation) could further smooth long multi-segment curves.
- Grid snapping happens after harmonization and can perturb G2 by a
  unit or two; re-harmonizing after snapping (with on-curve points
  pinned) would recover it.
- The `lowres4x` profile (4× nearest upscale) still over-segments
  after two rounds of block downscaling.
