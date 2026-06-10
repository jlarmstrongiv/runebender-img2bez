// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Type-design-quality curve fitting from sub-pixel boundaries.
//!
//! Produces the outline structure a type designer would draw (after
//! ohnotype.co/blog/drawing-vectors): on-curve points only at structural
//! features, handles axis-aligned at extrema, straights as line segments,
//! and smooth joins harmonized toward G2 continuity.
//!
//! `trace_contour` is the entry point. It runs five stages, and the rest
//! of the file is organized in the same order:
//!
//! 1. **Resample and smooth.** Resample the boundary at ~1px arc-length
//!    spacing (`resample_closed`) and smooth it (`gaussian_smooth_closed`).
//!    The marching-squares input is accurate to ~0.1px, so a small
//!    Gaussian removes sampling jitter without distorting features; noisy
//!    sources escalate the sigma adaptively.
//! 2. **Detect features from curvature.** Corners (`detect_corners`),
//!    straight runs (`detect_straight_runs`), x/y extrema
//!    (`find_extrema`), and inflections (`find_inflections`).
//! 3. **Assemble splits.** Merge the features into one sorted list of
//!    split points (in `trace_contour` itself). These become exactly the
//!    on-curve points of the outline — nothing else does.
//! 4. **Fit sections.** Each piece between adjacent splits becomes a line
//!    or a single cubic with tangent directions fixed by the splits'
//!    kinds (`fit_sections`, `constrained_cubic_fit`), falling back to
//!    kurbo subdivision only when one cubic cannot make the shape.
//! 5. **Clean up and harmonize.** Merge collinear lines, reconstruct
//!    corners that rasterization rounded off, clamp runaway handles on
//!    tiny cubics, align handles across smooth joins (G1,
//!    `smooth_joins`), and nudge on-curve points to the equal-curvature
//!    position (G2, `harmonize` — the Glyphs/FontLab rule).

use kurbo::{BezPath, ParamCurveFit, PathEl, Point, Vec2, fit_to_bezpath_opt};
use std::ops::Range;

use super::subpixel::SubpixelContour;

// ── Tuning constants (units: source-image pixels / degrees) ─────────

// Resampling and smoothing.

/// Arc-length spacing of resampled boundary points.
const SAMPLE_SPACING: f64 = 1.0;

/// Gaussian smoothing sigma (in samples) applied to the resampled
/// boundary before feature detection and fitting.
const SMOOTH_SIGMA: f64 = 1.2;

/// If the smoothed boundary still turns more than this per sample on
/// average, the source is noisy (e.g. an upscaled low-res render whose
/// iso-contour scallops) — escalate the smoothing sigma. Clean glyph
/// boundaries average well under 0.02 rad/sample.
const MAX_MEAN_ABS_TURN: f64 = 0.10;

/// Minimum boundary samples per detected corner for the detection to be
/// trusted; denser corners mean quantization stairs, not type features.
const MIN_SAMPLES_PER_CORNER: usize = 30;

// Corner detection.

/// A vertex is a corner when the turn within +-1 sample exceeds this and
/// also dominates the turn of the surrounding window (curvature impulse,
/// not a tight smooth arc).
const CORNER_CENTRAL_TURN_DEG: f64 = 12.0;
const CORNER_WINDOW: usize = 5;
const CORNER_CONCENTRATION: f64 = 0.55;

// Straight-run detection.

/// A run of samples is straight while its chord deviation
/// stays under max(floor, slope * chord). An arc's deviation grows
/// quadratically with chord length while a line's stays at the noise
/// floor, so a linear envelope separates genuine flats from gentle curves
/// at every scale (slope 0.005 admits nothing rounder than r = 1/(8 *
/// 0.005 / L) — e.g. r >= 750px at L = 30px, beyond glyph curvature).
const STRAIGHT_DEV_FLOOR: f64 = 0.15;
const STRAIGHT_DEV_SLOPE: f64 = 0.005;

/// Deviation floor for runs that start next to a corner. Terminal and
/// serif flats between corners often carry a few tenths of a pixel of
/// render sag that would break the strict floor mid-flat, leaving the
/// fragments too short to qualify — and the sag then masquerades as an
/// extremum. The locally flat extremum of a round shape (the case the
/// strict floor protects against) has no corners nearby.
const CORNER_FLAT_DEV_FLOOR: f64 = 0.45;

/// How far (samples) an accepted run's ends may extend with the relaxed
/// floor, absorbing the corner-rounding tail its growth stuttered over.
const RUN_EXTEND_MAX_SAMPLES: usize = 20;

/// A run is axis-aligned (and therefore a stem/crossbar/serif candidate
/// even without a corner at either end) when its chord lies within this
/// many degrees of horizontal or vertical.
const RUN_AXIS_MAX_DEG: f64 = 20.0;

/// Minimum chord for a free-standing straight run, and the (smaller)
/// minimum for runs that end at corners (serif/terminal flats).
const STRAIGHT_MIN_CHORD: f64 = 30.0;
const STRAIGHT_MIN_CHORD_AT_CORNER: f64 = 7.0;

// Split assembly.

/// Snap straight-run ends and extrema onto existing splits closer than
/// this many samples. Must cover the corner-rounding zone created by
/// boundary smoothing (~±4 samples), where straight runs cannot start,
/// or slivers of curve appear between corners and their adjacent lines.
const SPLIT_SNAP_SAMPLES: usize = 8;

// Extremum detection.

/// Minimum prominence (px) for an x/y extremum to earn an on-curve point.
const EXTREMUM_PROMINENCE: f64 = 1.0;

/// Minimum sample distance between an extremum point and other splits.
/// Tighter than SPLIT_SNAP_SAMPLES: real designs place bowl extrema
/// within ~10px of crossbar corners (e.g. the right side of an `e`).
const EXTREMUM_STANDOFF: usize = 5;

/// Half-width (samples) of the parabola-fit window used to localize an
/// extremum precisely.
const EXTREMUM_REFINE_WINDOW: usize = 14;

// Section fitting.

/// Accept a constrained single-cubic section fit when its max deviation
/// is within this multiple of the base accuracy; otherwise fall back to
/// kurbo subdivision.
const CONSTRAINED_FIT_TOLERANCE_FACTOR: f64 = 1.8;

// Inflection detection.

/// Curvature must reach 1/INFLECTION_MAX_RADIUS on
/// both sides of the sign change within INFLECTION_REACH samples.
/// Near-flat regions of super-elliptical bowls wobble around zero
/// curvature; a genuine S-spine swings well past 1/150 on both sides.
const INFLECTION_MAX_RADIUS: f64 = 150.0;
const INFLECTION_REACH: usize = 60;
/// Inflection points are optional structure: keep them clear of other
/// splits by this many samples.
const INFLECTION_STANDOFF: usize = 12;
/// Reach scans for inflection evidence stay this many samples away from
/// the piece boundaries (corner-rounding curvature is not evidence).
const INFLECTION_BOUNDARY_MARGIN: usize = 12;
/// Curvature smoothing sigma (samples) for inflection detection.
const CURVATURE_SIGMA: f64 = 3.0;

// Join smoothing and harmonization.

/// Maximum angle between handle directions for a join to be treated as
/// smooth (G1-aligned and harmonized).
const SMOOTH_JOIN_MAX_DEG: f64 = 30.0;

/// Cap on how far harmonization may move an on-curve point (px).
const HARMONIZE_MAX_SHIFT: f64 = 2.0;

/// Free (corner/inflection) tangent directions within this many degrees
/// of an axis snap to the axis — type convention keeps handles H/V
/// wherever the shape allows.
const FREE_DIR_AXIS_SNAP_DEG: f64 = 15.0;

// Post-fit cleanup.

/// A curve between two lines shorter than this chord (px) is a
/// rasterization-rounded corner; reconstruct the sharp corner if the
/// line intersection lies within CORNER_SLIVER_MAX_REACH of the curve.
/// Obtuse junctions (a Z or x diagonal meeting a vertical) round over
/// arcs approaching 30px, but their intersection stays close — the
/// reach guard is what protects genuinely curved joins.
const CORNER_SLIVER_MAX_CHORD: f64 = 32.0;
const CORNER_SLIVER_MAX_REACH: f64 = 15.0;

/// Cubics with chords up to this length (px) get their handle lengths
/// clamped to SHORT_CUBIC_MAX_HANDLE of the chord.
const SHORT_CUBIC_MAX_CHORD: f64 = 15.0;
const SHORT_CUBIC_MAX_HANDLE: f64 = 0.45;

/// A section up to this many samples whose chord deviation stays below
/// SHORT_STRAIGHT_MAX_DEVIATION is emitted as a line regardless of its
/// end kinds: chamfers (corner-corner) but also the short straights
/// below bowl extrema and at stem crotches (extremum/tangent-bounded).
/// Fitting a cubic to a near-degenerate straight this short produces
/// junk handles; references draw them as lines.
const SHORT_STRAIGHT_MAX_SAMPLES: usize = 16;
const SHORT_STRAIGHT_MAX_DEVIATION: f64 = 1.2;

// ── Structure types ──────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SplitKind {
    Corner,
    /// Straight-run endpoint: tangent constrained to the line direction.
    Tangent,
    /// x-extremum: tangent is vertical.
    ExtremumX,
    /// y-extremum: tangent is horizontal.
    ExtremumY,
    Inflection,
}

#[derive(Debug, Clone, Copy)]
struct Split {
    idx: usize,
    kind: SplitKind,
}

/// One contour's worth of fitted segments plus per-joint metadata.
pub(super) struct FittedContour {
    /// Cubic segments (lines are degenerate cubics with handles on the
    /// chord at 1/3 and 2/3) — uniform representation for the smoothing
    /// passes. `is_line[i]` remembers which to emit as LineTo.
    pub(super) segs: Vec<[Point; 4]>,
    pub(super) is_line: Vec<bool>,
    /// Kind of the joint at the START of segment i (= end of segment i-1).
    pub(super) joint_kind: Vec<SplitKind>,
}

/// Trace one sub-pixel contour into a type-quality BezPath (px space).
///
/// `raster` enables the optional raster-loss refinement stage (see the
/// `rasterfit` module); `None` skips it.
pub fn trace_contour(
    contour: &SubpixelContour,
    accuracy: f64,
    raster: Option<&super::rasterfit::RasterTarget>,
) -> BezPath {
    let resampled = resample_closed(&contour.points, SAMPLE_SPACING);
    let n = resampled.len();
    if n < 12 {
        return polyline_path(&contour.points);
    }
    // Stage 1: adaptive smoothing — escalate sigma until the boundary
    // reads as clean type geometry. Anti-aliased renders need only the
    // base sigma; stair-stepped or upscaled sources produce impossible
    // corner densities (real glyphs have a corner every 50+ samples) and
    // a noisy turn signal until smoothed at their quantization scale.
    let mut sigma = SMOOTH_SIGMA;
    let mut sm = gaussian_smooth_closed(&resampled, sigma);
    let mut turns = vertex_turns(&sm);
    let mut corners = detect_corners(&turns, n);
    for _ in 0..4 {
        let mean_turn = turns.iter().map(|t| t.abs()).sum::<f64>() / n as f64;
        if mean_turn <= MAX_MEAN_ABS_TURN && corners.len() <= n / MIN_SAMPLES_PER_CORNER {
            break;
        }
        sigma *= 1.8;
        sm = gaussian_smooth_closed(&resampled, sigma);
        turns = vertex_turns(&sm);
        corners = detect_corners(&turns, n);
    }
    // Stage 2 (continued): straight runs, given the corners.
    let runs = detect_straight_runs(&sm, &corners, n);

    // Stage 3: assemble splits. Corners and run endpoints first; run
    // endpoints snap onto nearby existing splits so corner-rounding
    // zones don't produce slivers of curve next to a corner.
    let mut splits: Vec<Split> = corners
        .iter()
        .map(|&i| Split {
            idx: i,
            kind: SplitKind::Corner,
        })
        .collect();
    let mut line_sections: Vec<(usize, usize)> = Vec::new();
    for &(a, b) in &runs {
        let a = snap_to_existing(a, &splits, n);
        let b = snap_to_existing(b, &splits, n);
        if a == b {
            continue;
        }
        for idx in [a, b] {
            if !splits.iter().any(|s| s.idx == idx) {
                splits.push(Split {
                    idx,
                    kind: SplitKind::Tangent,
                });
            }
        }
        line_sections.push((a, b));
    }
    splits.sort_by_key(|s| s.idx);
    splits.dedup_by_key(|s| s.idx);

    // Stage 3 (continued): extrema + inflections inside curved pieces.
    let base = splits.clone();
    let mut extra: Vec<Split> = Vec::new();
    let pieces: Vec<(usize, usize)> = if base.is_empty() {
        // Whole contour, cyclic: scan twice with a half-rotation so an
        // extremum sitting at the (deterministic) contour origin is not
        // lost in the scan margins; the standoff merge dedupes.
        vec![(0, n), (n / 2, n)]
    } else {
        (0..base.len())
            .map(|i| {
                let a = base[i].idx;
                let b = base[(i + 1) % base.len()].idx;
                let len = (b + n - a) % n;
                (a, if len == 0 { n } else { len })
            })
            .collect()
    };
    for &(start, len) in &pieces {
        if line_sections
            .iter()
            .any(|&(a, b)| a == start && (b + n - a) % n == len % n)
        {
            continue; // straight piece: no interior points
        }
        extra.extend(find_extrema(&sm, start, len, n));
        extra.extend(find_inflections(&turns, start, len, n));
    }
    for s in extra {
        let clear = !splits.iter().any(|q| {
            let d = (s.idx + n - q.idx) % n;
            let d = d.min(n - d);
            let standoff = match (s.kind, q.kind) {
                (SplitKind::Inflection, _) => INFLECTION_STANDOFF,
                // An "extremum" right next to a straight run is edge
                // noise on the line itself; one next to a corner is real
                // structure (bowl extrema sit close to crossbar corners).
                (_, SplitKind::Tangent) => SPLIT_SNAP_SAMPLES,
                _ => EXTREMUM_STANDOFF,
            };
            d <= standoff
        });
        if clear {
            splits.push(s);
        }
    }
    splits.sort_by_key(|s| s.idx);

    if std::env::var("IMG2BEZ_DEBUG_TYPEFIT").is_ok() {
        let mean_turn = turns.iter().map(|t| t.abs()).sum::<f64>() / n as f64;
        eprintln!(
            "  typefit: contour n={} splits={} ({} corners, {} runs) sigma={:.1} mean_turn={:.3}",
            n,
            splits.len(),
            splits
                .iter()
                .filter(|s| s.kind == SplitKind::Corner)
                .count(),
            line_sections.len(),
            sigma,
            mean_turn,
        );
        for s in &splits {
            eprintln!(
                "    split[{}] = ({:.1}, {:.1}) {:?}",
                s.idx, sm[s.idx].0, sm[s.idx].1, s.kind
            );
        }
        for &(a, b) in &line_sections {
            eprintln!("    line_section {}..{}", a, b);
        }
    }

    if splits.is_empty() {
        // Degenerate: fit the whole closed loop.
        return fit_samples_closed(&sm, accuracy);
    }

    // Stage 4: fit, then stage 5: clean up and harmonize. The optional
    // raster refinement runs after G1 alignment (so handle directions are
    // final) but before G2 harmonization (style keeps the last word).
    let fitted = fit_sections(&sm, &splits, &line_sections, n, accuracy);
    let fitted = merge_collinear_lines(fitted);
    let fitted = collapse_corner_slivers(fitted);
    let fitted = tame_short_cubic_handles(fitted);
    let fitted = smooth_joins(fitted);
    let fitted = match raster {
        Some(rt) => super::rasterfit::refine_contour(fitted, rt),
        None => fitted,
    };
    let fitted = harmonize(fitted);
    assemble(&fitted)
}

// ── Stage 1: resampling and smoothing ────────────────────────────────

/// Resample a closed polyline at uniform arc-length spacing.
fn resample_closed(points: &[(f64, f64)], spacing: f64) -> Vec<(f64, f64)> {
    let n = points.len();
    let mut cumulative = Vec::with_capacity(n + 1);
    cumulative.push(0.0);
    let mut total = 0.0;
    for i in 0..n {
        let (x0, y0) = points[i];
        let (x1, y1) = points[(i + 1) % n];
        total += ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        cumulative.push(total);
    }
    if total < spacing * 4.0 {
        return points.to_vec();
    }
    let count = (total / spacing).round() as usize;
    let step = total / count as f64;
    let mut out = Vec::with_capacity(count);
    let mut seg = 0usize;
    for k in 0..count {
        let target = k as f64 * step;
        while cumulative[seg + 1] < target && seg + 1 < n {
            seg += 1;
        }
        let seg_len = cumulative[seg + 1] - cumulative[seg];
        let t = if seg_len > 1e-12 {
            (target - cumulative[seg]) / seg_len
        } else {
            0.0
        };
        let (x0, y0) = points[seg];
        let (x1, y1) = points[(seg + 1) % n];
        out.push((x0 + t * (x1 - x0), y0 + t * (y1 - y0)));
    }
    out
}

/// Gaussian-smooth a closed polyline (sigma in samples, cyclic kernel).
fn gaussian_smooth_closed(points: &[(f64, f64)], sigma: f64) -> Vec<(f64, f64)> {
    let n = points.len();
    let radius = (sigma * 3.0).ceil() as i64;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0;
    for k in -radius..=radius {
        let w = (-(k as f64).powi(2) / (2.0 * sigma * sigma)).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    (0..n)
        .map(|i| {
            let mut x = 0.0;
            let mut y = 0.0;
            for (ki, k) in (-radius..=radius).enumerate() {
                let j = ((i as i64 + k).rem_euclid(n as i64)) as usize;
                x += kernel[ki] * points[j].0;
                y += kernel[ki] * points[j].1;
            }
            (x, y)
        })
        .collect()
}

// ── Stage 2: feature detection ───────────────────────────────────────

/// Detect corners: vertices whose central turn exceeds the threshold AND
/// dominates the surrounding window (a curvature impulse, not a tight
/// arc), reduced to one vertex per cluster by non-max suppression.
fn detect_corners(turns: &[f64], n: usize) -> Vec<usize> {
    let central_min = CORNER_CENTRAL_TURN_DEG.to_radians();
    let central = |i: usize| -> f64 { turns[(i + n - 1) % n] + turns[i] + turns[(i + 1) % n] };
    let window = |i: usize| -> f64 {
        let mut s = 0.0;
        for k in 0..(2 * CORNER_WINDOW + 1) {
            s += turns[(i + n + k - CORNER_WINDOW) % n];
        }
        s
    };
    let mut candidates: Vec<usize> = (0..n)
        .filter(|&i| {
            let c = central(i);
            c.abs() >= central_min && c.abs() >= CORNER_CONCENTRATION * window(i).abs()
        })
        .collect();
    // Non-max suppression: within each cluster of nearby candidates keep
    // the sharpest vertex.
    candidates.sort_unstable();
    let mut keep: Vec<usize> = Vec::new();
    for &i in &candidates {
        if let Some(&last) = keep.last() {
            if (i + n - last) % n <= CORNER_WINDOW {
                if turns[i].abs() > turns[last].abs() {
                    *keep.last_mut().unwrap() = i;
                }
                continue;
            }
        }
        keep.push(i);
    }
    // Cyclic wrap: first and last may be the same cluster.
    if keep.len() >= 2 {
        let first = keep[0];
        let last = *keep.last().unwrap();
        if (first + n - last) % n <= CORNER_WINDOW {
            if turns[first].abs() >= turns[last].abs() {
                keep.pop();
            } else {
                keep.remove(0);
            }
        }
    }
    keep
}

/// Detect maximal straight runs: spans of samples whose chord deviation
/// stays under the linear envelope max(floor, STRAIGHT_DEV_SLOPE * chord).
/// Returns (start, end) sample indices (cyclic).
///
/// Three refinements protect against the common failure modes:
/// runs never start inside a corner's rounding zone; accepted runs extend
/// with a relaxed floor, but only if the extension reaches a corner; and
/// diagonal runs are kept only when anchored (axis-aligned, corner-
/// terminated, or chained to an anchored run) — an unanchored diagonal is
/// a flat spot inside a deliberate curve and must stay part of the curve.
fn detect_straight_runs(sm: &[(f64, f64)], corners: &[usize], n: usize) -> Vec<(usize, usize)> {
    let near_corner = |i: usize| -> bool {
        corners.iter().any(|&c| {
            (i + n - c) % n <= SPLIT_SNAP_SAMPLES || (c + n - i) % n <= SPLIT_SNAP_SAMPLES
        })
    };
    let mut runs = Vec::new();
    // Start scanning somewhere that cannot be inside a straight run, so
    // a run wrapping the array seam is not split in two: prefer a corner,
    // else any locally-curved sample.
    let origin = corners.first().copied().unwrap_or_else(|| {
        (0..n)
            .max_by(|&a, &b| {
                let da = chord_deviation(&window9(sm, a, n));
                let db = chord_deviation(&window9(sm, b, n));
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0)
    });
    let on_corner_rounding = |idx: usize| -> bool {
        corners.iter().any(|&c| {
            let d = (idx + n - c) % n;
            d.min(n - d) <= 3
        })
    };
    let mut i = origin;
    let mut consumed = 0usize;
    while consumed < n {
        // Never start growth inside a corner's rounding zone: with the
        // relaxed corner floor, a run seeded on the rounded vertex can
        // wander diagonally across the corner, fail, and its failure jump
        // then skips past where a clean run could begin.
        if on_corner_rounding(i % n) {
            i += 1;
            consumed += 1;
            continue;
        }
        // Grow the run [i, j] while it stays straight under the linear
        // deviation envelope. Corner-adjacent starts get the looser
        // floor: terminal flats between corners may sag a few tenths of
        // a pixel mid-flat.
        let floor = if near_corner(i % n) {
            CORNER_FLAT_DEV_FLOOR
        } else {
            STRAIGHT_DEV_FLOOR
        };
        let mut j = i + 1;
        let mut buf: Vec<(f64, f64)> = vec![sm[i % n], sm[(i + 1) % n]];
        while j - i < n - 1 {
            buf.push(sm[(j + 1) % n]);
            let chord = dist(buf[0], buf[buf.len() - 1]);
            let allowed = floor.max(chord * STRAIGHT_DEV_SLOPE);
            if chord_deviation(&buf) > allowed {
                buf.pop();
                break;
            }
            j += 1;
        }
        let chord = dist(sm[i % n], sm[j % n]);
        let len = j - i;
        if len >= 2 {
            let min_chord = if near_corner(i % n) && near_corner(j % n) {
                STRAIGHT_MIN_CHORD_AT_CORNER
            } else {
                STRAIGHT_MIN_CHORD
            };
            if chord >= min_chord {
                // The run is confirmed straight: extend both ends with
                // the relaxed floor. Growth may have started well past a
                // corner's rounding tail (strict floor + sub-pixel sag
                // produce a stutter of failed starts there), leaving a
                // gap that would otherwise become a degenerate collinear
                // cubic between the corner and the line.
                let relaxed_ok = |buf: &[(f64, f64)]| -> bool {
                    let c = dist(buf[0], buf[buf.len() - 1]);
                    chord_deviation(buf) <= CORNER_FLAT_DEV_FLOOR.max(c * STRAIGHT_DEV_SLOPE)
                };
                let mut start = i as i64;
                let mut ext: Vec<(f64, f64)> = buf.clone();
                while (i as i64) - start < RUN_EXTEND_MAX_SAMPLES as i64
                    && (j as i64) - start < n as i64 - 1
                {
                    let prev = (start - 1).rem_euclid(n as i64) as usize;
                    let mut candidate = vec![sm[prev]];
                    candidate.extend_from_slice(&ext);
                    if !relaxed_ok(&candidate) {
                        break;
                    }
                    ext = candidate;
                    start -= 1;
                }
                let mut end = j as i64;
                while end - (j as i64) < RUN_EXTEND_MAX_SAMPLES as i64 && end - start < n as i64 - 1
                {
                    let next = (end + 1).rem_euclid(n as i64) as usize;
                    let mut candidate = ext.clone();
                    candidate.push(sm[next]);
                    if !relaxed_ok(&candidate) {
                        break;
                    }
                    ext = candidate;
                    end += 1;
                }
                // Keep an extension only when it actually reaches a
                // corner (its purpose is bridging the rounding tail to
                // the corner the run belongs to); otherwise it would
                // creep into gentle curves and drag the tangent point
                // off its true position.
                let start_idx = start.rem_euclid(n as i64) as usize;
                let end_idx = end.rem_euclid(n as i64) as usize;
                let final_start = if start_idx != i % n && near_corner(start_idx) {
                    start_idx
                } else {
                    i % n
                };
                let final_end = if end_idx != j % n && near_corner(end_idx) {
                    end_idx
                } else {
                    j % n
                };
                runs.push((final_start, final_end));
            }
        }
        consumed += (j - i).max(1);
        i = j.max(i + 1);
    }

    // A genuine straight in a glyph is axis-aligned (stems, crossbars,
    // serif flats), terminated by a corner (v/x/z diagonals), or chained
    // through adjacent runs to one that is (a Y arm whose edge meets its
    // serif bracket). A diagonal run blending smoothly into curves at
    // both ends with no such anchor is a flat spot inside a deliberate
    // curve (the spine of a 2) and must stay part of the curve.
    let cyc = |a: usize, b: usize| {
        let d = (a + n - b) % n;
        d.min(n - d)
    };
    let max_off = RUN_AXIS_MAX_DEG.to_radians().tan();
    let mut keep: Vec<bool> = runs
        .iter()
        .map(|&(s, e)| {
            let a = sm[s];
            let b = sm[e];
            let (dx, dy) = ((b.0 - a.0).abs(), (b.1 - a.1).abs());
            let dir_ok = (dx > dy && dy <= dx * max_off) || (dy > dx && dx <= dy * max_off);
            dir_ok
                || corners.iter().any(|&c| {
                    cyc(s, c) <= 2 * SPLIT_SNAP_SAMPLES || cyc(e, c) <= 2 * SPLIT_SNAP_SAMPLES
                })
        })
        .collect();
    // Propagate anchoring through endpoint-adjacent runs (line chains).
    loop {
        let mut changed = false;
        for idx in 0..runs.len() {
            if keep[idx] {
                continue;
            }
            let (s, e) = runs[idx];
            let linked = runs.iter().enumerate().any(|(k, &(s2, e2))| {
                k != idx
                    && keep[k]
                    && [cyc(s, s2), cyc(s, e2), cyc(e, s2), cyc(e, e2)]
                        .into_iter()
                        .any(|d| d <= SPLIT_SNAP_SAMPLES)
            });
            if linked {
                keep[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    runs.into_iter()
        .zip(keep)
        .filter_map(|(r, k)| k.then_some(r))
        .collect()
}

/// Per-vertex turn angles (radians) of a closed polyline.
fn vertex_turns(sm: &[(f64, f64)]) -> Vec<f64> {
    let n = sm.len();
    (0..n)
        .map(|i| {
            let p = sm[(i + n - 1) % n];
            let c = sm[i];
            let nx = sm[(i + 1) % n];
            let u = (c.0 - p.0, c.1 - p.1);
            let w = (nx.0 - c.0, nx.1 - c.1);
            (u.0 * w.1 - u.1 * w.0).atan2(u.0 * w.0 + u.1 * w.1)
        })
        .collect()
}

/// The 9 samples centered on `center` (cyclic).
fn window9(sm: &[(f64, f64)], center: usize, n: usize) -> Vec<(f64, f64)> {
    (0..9).map(|k| sm[(center + n + k - 4) % n]).collect()
}

/// Snap `idx` to the nearest existing split within SPLIT_SNAP_SAMPLES,
/// or return it unchanged.
fn snap_to_existing(idx: usize, splits: &[Split], n: usize) -> usize {
    splits
        .iter()
        .map(|s| {
            let d = (idx + n - s.idx) % n;
            (d.min(n - d), s.idx)
        })
        .filter(|&(d, _)| d <= SPLIT_SNAP_SAMPLES)
        .min_by_key(|&(d, _)| d)
        .map(|(_, idx)| idx)
        .unwrap_or(idx)
}

/// Local x/y extrema with sufficient prominence inside a cyclic piece.
fn find_extrema(sm: &[(f64, f64)], start: usize, len: usize, n: usize) -> Vec<Split> {
    let mut out = Vec::new();
    if len < 2 * SPLIT_SNAP_SAMPLES + 2 {
        return out;
    }
    for axis in 0..2 {
        let coord = |k: usize| -> f64 {
            let p = sm[(start + k) % n];
            if axis == 0 { p.0 } else { p.1 }
        };
        // Candidates: derivative sign flips, with plateaus collapsed to
        // their midpoint (grid-aligned flats produce runs of equal coords).
        let mut prev_sign = 0.0f64;
        let mut prev_end = 0usize; // sample index ending the last nonzero diff
        for k in 1..len {
            let d = coord(k) - coord(k - 1);
            let s = d.signum();
            if s == 0.0 {
                continue;
            }
            if prev_sign != 0.0 && s != prev_sign {
                let candidate = (prev_end + k - 1) / 2;
                if candidate >= EXTREMUM_STANDOFF && candidate + EXTREMUM_STANDOFF < len {
                    let v = coord(candidate);
                    let is_max = prev_sign > 0.0;
                    let recede = |delta: f64| if is_max { delta } else { -delta };
                    let side_ok = |indices: &mut dyn Iterator<Item = usize>| -> bool {
                        for q in indices {
                            let drop = recede(v - coord(q));
                            if drop < -0.05 {
                                return false; // more extreme point first
                            }
                            if drop >= EXTREMUM_PROMINENCE {
                                return true;
                            }
                        }
                        // Receded monotonically into the piece boundary (a
                        // structural split): the extremum is real even if
                        // the boundary cut the scan short.
                        true
                    };
                    if side_ok(&mut (0..candidate).rev()) && side_ok(&mut ((candidate + 1)..len)) {
                        // Localize the extremum by fitting a parabola to
                        // the coordinate over a window: robust against
                        // noise on locally flat extremes, and centers the
                        // point the way a type designer would.
                        let lo = candidate.saturating_sub(EXTREMUM_REFINE_WINDOW);
                        let hi = (candidate + EXTREMUM_REFINE_WINDOW).min(len - 1);
                        // Clamp the refined position clear of the piece
                        // ends: refinement near a corner must not push a
                        // real extremum into the standoff zone where the
                        // merge would discard it.
                        let lo_clear = lo.max(EXTREMUM_STANDOFF + 1);
                        let hi_clear = hi.min(len.saturating_sub(EXTREMUM_STANDOFF + 2));
                        let refined = parabola_vertex(&|q| coord(q), lo, hi)
                            .map(|s| (s.round() as usize).clamp(lo_clear, hi_clear.max(lo_clear)))
                            .filter(|&s| s >= lo && s <= hi)
                            .unwrap_or(candidate);
                        out.push(Split {
                            idx: (start + refined) % n,
                            kind: if axis == 0 {
                                SplitKind::ExtremumX
                            } else {
                                SplitKind::ExtremumY
                            },
                        });
                    }
                }
            }
            prev_sign = s;
            prev_end = k;
        }
    }
    out
}

/// Inflection points: persistent curvature sign changes.
fn find_inflections(turns: &[f64], start: usize, len: usize, n: usize) -> Vec<Split> {
    if len < 2 * INFLECTION_REACH {
        return Vec::new();
    }
    // Smoothed curvature (turn per sample) over the piece.
    let radius = (CURVATURE_SIGMA * 3.0).ceil() as i64;
    let kappa: Vec<f64> = (0..len)
        .map(|k| {
            let mut s = 0.0;
            let mut wsum = 0.0;
            for q in -radius..=radius {
                let w = (-(q as f64).powi(2) / (2.0 * CURVATURE_SIGMA * CURVATURE_SIGMA)).exp();
                let idx = (start as i64 + k as i64 + q).rem_euclid(n as i64) as usize;
                s += w * turns[idx];
                wsum += w;
            }
            s / wsum
        })
        .collect();
    let threshold = SAMPLE_SPACING / INFLECTION_MAX_RADIUS;
    // Keep the reach scans away from the piece ends: the corner-rounding
    // tails there carry curvature that would satisfy the reach test for a
    // crossing that has no genuine curve behind it (e.g. the nearly
    // straight bowed diagonal of a 7).
    let interior_lo = INFLECTION_BOUNDARY_MARGIN.min(len / 4);
    let interior_hi = len.saturating_sub(INFLECTION_BOUNDARY_MARGIN.min(len / 4));
    let mut out = Vec::new();
    let mut k = SPLIT_SNAP_SAMPLES;
    while k + 1 + SPLIT_SNAP_SAMPLES < len {
        if kappa[k] * kappa[k + 1] < 0.0 {
            let back_start = k.saturating_sub(INFLECTION_REACH).max(interior_lo);
            let reach_back = back_start <= k
                && kappa[back_start..=k]
                    .iter()
                    .any(|&v| v.abs() >= threshold && v.signum() == kappa[k].signum());
            let fwd_end = (k + 1 + INFLECTION_REACH).min(len - 1).min(interior_hi);
            let reach_fwd = k < fwd_end
                && kappa[k + 1..=fwd_end]
                    .iter()
                    .any(|&v| v.abs() >= threshold && v.signum() == kappa[k + 1].signum());
            if reach_back && reach_fwd {
                out.push(Split {
                    idx: (start + k) % n,
                    kind: SplitKind::Inflection,
                });
                k += INFLECTION_REACH;
                continue;
            }
        }
        k += 1;
    }
    out
}

/// Least-squares parabola vertex of f(q) over q in [lo, hi]; used to
/// localize extrema (`find_extrema`) robustly on locally flat curves.
fn parabola_vertex(f: &dyn Fn(usize) -> f64, lo: usize, hi: usize) -> Option<f64> {
    let m = hi - lo + 1;
    if m < 5 {
        return None;
    }
    // Fit y = a q^2 + b q + c with q centered for conditioning.
    let mid = (lo + hi) as f64 / 2.0;
    let (mut s0, mut s1, mut s2, mut s3, mut s4) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut t0, mut t1, mut t2) = (0.0, 0.0, 0.0);
    for q in lo..=hi {
        let x = q as f64 - mid;
        let y = f(q);
        let x2 = x * x;
        s0 += 1.0;
        s1 += x;
        s2 += x2;
        s3 += x2 * x;
        s4 += x2 * x2;
        t0 += y;
        t1 += x * y;
        t2 += x2 * y;
    }
    // Solve the 3x3 normal equations via Cramer's rule.
    let det = s4 * (s2 * s0 - s1 * s1) - s3 * (s3 * s0 - s1 * s2) + s2 * (s3 * s1 - s2 * s2);
    if det.abs() < 1e-12 {
        return None;
    }
    let a = (t2 * (s2 * s0 - s1 * s1) - s3 * (t1 * s0 - s1 * t0) + s2 * (t1 * s1 - s2 * t0)) / det;
    let b = (s4 * (t1 * s0 - t0 * s1) - t2 * (s3 * s0 - s1 * s2) + s2 * (s3 * t0 - s2 * t1)) / det;
    if a.abs() < 1e-12 {
        return None;
    }
    Some(-b / (2.0 * a) + mid)
}

// ── Stage 4: section fitting ─────────────────────────────────────────

/// Fit every piece between adjacent splits as a line or as cubics.
///
/// Straight runs and short near-straight sections become lines. Curved
/// sections try a single constrained cubic first (minimal points, exact
/// tangents); if that misses the tolerance, try two cubics split at the
/// section's inflection; only then fall back to kurbo subdivision.
fn fit_sections(
    sm: &[(f64, f64)],
    splits: &[Split],
    line_sections: &[(usize, usize)],
    n: usize,
    accuracy: f64,
) -> FittedContour {
    let ns = splits.len();
    let mut segs: Vec<[Point; 4]> = Vec::new();
    let mut is_line: Vec<bool> = Vec::new();
    let mut joint_kind: Vec<SplitKind> = Vec::new();
    for si in 0..ns {
        let a = splits[si];
        let b = splits[(si + 1) % ns];
        let len = {
            let d = (b.idx + n - a.idx) % n;
            if d == 0 { n } else { d }
        };
        let samples: Vec<Point> = (0..=len)
            .map(|k| {
                let (x, y) = sm[(a.idx + k) % n];
                Point::new(x, y)
            })
            .collect();
        let line = line_sections
            .iter()
            .any(|&(ra, rb)| ra == a.idx && rb == b.idx);
        // Short straight sections (chamfers, the straights below bowl
        // extrema, crotch flats) are lines. Straight-run detection cannot
        // see these: the rounding zones at both ends leave no clean
        // interior samples to grow a run from.
        let short_straight = samples.len() <= SHORT_STRAIGHT_MAX_SAMPLES
            && chord_deviation_pts(&samples) <= SHORT_STRAIGHT_MAX_DEVIATION;
        if line || short_straight || samples.len() < 3 {
            segs.push(line_seg(samples[0], samples[samples.len() - 1]));
            is_line.push(true);
            joint_kind.push(a.kind);
        } else {
            // Constrained single cubic first: fixed tangent directions
            // (exact H/V at extrema), minimal points. Fall back to kurbo
            // subdivision only when one cubic genuinely can't make the
            // shape.
            let u0 = section_end_dir(&samples, a.kind, true);
            let u1 = section_end_dir(&samples, b.kind, false);
            let tol = accuracy * CONSTRAINED_FIT_TOLERANCE_FACTOR;
            let (single, err) = constrained_cubic_fit(&samples, u0, u1);
            if err <= tol {
                segs.push(single);
                is_line.push(false);
                joint_kind.push(a.kind);
            } else if let Some((pair, pair_lines)) = fit_split_at_inflection(&samples, u0, u1, tol)
            {
                // The section spans a curvature-sign change (e.g. a bowl
                // flowing into a leg crotch) that single-cubic fitting
                // can't bridge: split at the inflection like a designer
                // would and fit each half with constrained tangents. A
                // flank too short for its own cubic becomes a line.
                for (k, seg) in pair.iter().enumerate() {
                    segs.push(*seg);
                    is_line.push(pair_lines[k]);
                    joint_kind.push(if k == 0 {
                        a.kind
                    } else {
                        SplitKind::Inflection
                    });
                }
            } else {
                let fitted = fit_open_samples(&samples, accuracy);
                if std::env::var("IMG2BEZ_DEBUG_TYPEFIT").is_ok() {
                    eprintln!(
                        "    section {}..{} ({} samples): constrained err {:.2}px -> {} kurbo cubics",
                        a.idx,
                        b.idx,
                        samples.len(),
                        err,
                        fitted.len(),
                    );
                }
                for (k, seg) in fitted.iter().enumerate() {
                    segs.push(*seg);
                    is_line.push(false);
                    // Interior joints created by the fitter are plain smooth.
                    joint_kind.push(if k == 0 {
                        a.kind
                    } else {
                        SplitKind::Inflection
                    });
                }
            }
        }
    }
    // joint_kind[i] holds the kind at the START of segment i.
    FittedContour {
        segs,
        is_line,
        joint_kind,
    }
}

/// Tangent direction at a section end, honoring the split's constraint.
///
/// `at_start = true` returns the travel direction at the first sample;
/// `at_start = false` returns the BACKWARD direction at the last sample
/// (pointing into the curve), matching `constrained_cubic_fit`'s u1.
fn section_end_dir(samples: &[Point], kind: SplitKind, at_start: bool) -> Vec2 {
    let n = samples.len();
    let w = 6.min(n - 1);
    let raw = if at_start {
        samples[w] - samples[0]
    } else {
        samples[n - 1 - w] - samples[n - 1]
    };
    let raw = if raw.hypot() < 1e-9 {
        Vec2::new(1.0, 0.0)
    } else {
        raw.normalize()
    };
    match kind {
        SplitKind::ExtremumX => Vec2::new(0.0, if raw.y >= 0.0 { 1.0 } else { -1.0 }),
        SplitKind::ExtremumY => Vec2::new(if raw.x >= 0.0 { 1.0 } else { -1.0 }, 0.0),
        _ => {
            // Free directions that are nearly axis-aligned snap to the
            // axis: type convention keeps handles H/V wherever possible.
            let max_off = FREE_DIR_AXIS_SNAP_DEG.to_radians().tan();
            if raw.x.abs() > raw.y.abs() && raw.y.abs() <= raw.x.abs() * max_off {
                Vec2::new(raw.x.signum(), 0.0)
            } else if raw.y.abs() > raw.x.abs() && raw.x.abs() <= raw.y.abs() * max_off {
                Vec2::new(0.0, raw.y.signum())
            } else {
                raw
            }
        }
    }
}

/// Schneider-style constrained cubic fit: end tangent DIRECTIONS are
/// fixed (`u0` = travel direction at start, `u1` = backward direction at
/// end); only the two handle lengths are solved, by linear least squares
/// over chord-parameterized samples with Newton reparameterization.
///
/// Fixing tangents is what makes the fit robust for type work: a section
/// whose endpoint sits a few pixels off the true extremum still fits,
/// because the curve is axis-tangent across the whole neighborhood — and
/// the resulting handles are exactly H/V at extrema by construction.
fn constrained_cubic_fit(samples: &[Point], u0: Vec2, u1: Vec2) -> ([Point; 4], f64) {
    let n = samples.len();
    let p0 = samples[0];
    let p3 = samples[n - 1];
    let chord = (p3 - p0).hypot();

    // Chord-length parameterization.
    let mut ts = Vec::with_capacity(n);
    let mut acc = 0.0;
    ts.push(0.0);
    for i in 1..n {
        acc += (samples[i] - samples[i - 1]).hypot();
        ts.push(acc);
    }
    let total = acc.max(1e-12);
    for t in &mut ts {
        *t /= total;
    }

    let bez = |a: f64, b: f64, t: f64| -> Point {
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * t;
        let b2 = 3.0 * mt * t * t;
        let b3 = t * t * t;
        let p1 = p0 + u0 * a;
        let p2 = p3 + u1 * b;
        Point::new(
            b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
            b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
        )
    };

    let mut alpha = chord / 3.0;
    let mut beta = chord / 3.0;
    for _round in 0..3 {
        // Linear least squares for (alpha, beta) at fixed parameters.
        let (mut xx, mut xy, mut yy, mut xd, mut yd) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, &t) in ts.iter().enumerate() {
            let mt = 1.0 - t;
            let b1 = 3.0 * mt * mt * t;
            let b2 = 3.0 * mt * t * t;
            let base = Point::new(
                (mt * mt * mt + b1) * p0.x + (b2 + t * t * t) * p3.x,
                (mt * mt * mt + b1) * p0.y + (b2 + t * t * t) * p3.y,
            );
            let x = u0 * b1;
            let y = u1 * b2;
            let d = samples[i] - base;
            xx += x.dot(x);
            xy += x.dot(y);
            yy += y.dot(y);
            xd += x.dot(d);
            yd += y.dot(d);
        }
        let det = xx * yy - xy * xy;
        if det.abs() > 1e-12 {
            alpha = (xd * yy - yd * xy) / det;
            beta = (xx * yd - xy * xd) / det;
        }
        let min_len = (chord * 0.02).max(1e-6);
        let max_len = chord * 1.2;
        alpha = alpha.clamp(min_len, max_len);
        beta = beta.clamp(min_len, max_len);

        // Newton reparameterization toward nearest points.
        for (i, t) in ts.iter_mut().enumerate() {
            let tt = *t;
            let p = bez(alpha, beta, tt);
            let eps = 1e-4;
            let dp = (bez(alpha, beta, (tt + eps).min(1.0))
                - bez(alpha, beta, (tt - eps).max(0.0)))
                * (1.0 / (2.0 * eps));
            let diff = p - samples[i];
            let denom = dp.dot(dp);
            if denom > 1e-12 {
                *t = (tt - diff.dot(dp) / denom).clamp(0.0, 1.0);
            }
        }
        ts[0] = 0.0;
        let last = ts.len() - 1;
        ts[last] = 1.0;
    }

    let p1 = p0 + u0 * alpha;
    let p2 = p3 + u1 * beta;
    let max_err = ts
        .iter()
        .enumerate()
        .map(|(i, &t)| (bez(alpha, beta, t) - samples[i]).hypot())
        .fold(0.0, f64::max);
    ([p0, p1, p2, p3], max_err)
}

/// Try to fit a failing section as two constrained cubics split at its
/// dominant curvature-sign change. Returns None when no usable inflection
/// exists or the halves still miss the tolerance.
fn fit_split_at_inflection(
    samples: &[Point],
    u0: Vec2,
    u1: Vec2,
    tol: f64,
) -> Option<([[Point; 4]; 2], [bool; 2])> {
    let n = samples.len();
    if n < 24 {
        return None;
    }
    // Smoothed signed turn per sample (curvature proxy).
    let radius = 6usize;
    let kappa: Vec<f64> = (0..n)
        .map(|i| {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius).min(n - 1);
            let a = samples[lo];
            let m = samples[i];
            let b = samples[hi];
            let u = m - a;
            let w = b - m;
            u.cross(w).atan2(u.dot(w))
        })
        .collect();
    // Best zero crossing: maximize the smaller |kappa| swing on each side.
    let margin = 8usize;
    let mut best: Option<(usize, f64)> = None;
    for k in margin..n - margin {
        if kappa[k] * kappa[k + 1] < 0.0 {
            let left = kappa[..=k].iter().map(|v| v.abs()).fold(0.0, f64::max);
            let right = kappa[k + 1..].iter().map(|v| v.abs()).fold(0.0, f64::max);
            let strength = left.min(right);
            if best.is_none() || strength > best.unwrap().1 {
                best = Some((k, strength));
            }
        }
    }
    let (k, _) = best?;
    // Free tangent at the split, shared by both halves for G1.
    let w = 6.min(k).min(n - 1 - k);
    let dir = (samples[k + w] - samples[k - w]).normalize();

    // A flank too short for a meaningful cubic (the near-straight descent
    // from a crotch corner whose curvature flips right away) becomes a
    // LINE, and the long piece's tangent is constrained to it — the
    // corner + short line + curve structure a designer draws there.
    let min_piece = 18usize;
    if k < min_piece && chord_deviation_pts(&samples[..=k]) <= SHORT_STRAIGHT_MAX_DEVIATION {
        let line_dir = (samples[k] - samples[0]).normalize();
        let (right_seg, right_err) = constrained_cubic_fit(&samples[k..], line_dir, u1);
        if right_err <= tol {
            return Some(([line_seg(samples[0], samples[k]), right_seg], [true, false]));
        }
    }
    if n - 1 - k < min_piece && chord_deviation_pts(&samples[k..]) <= SHORT_STRAIGHT_MAX_DEVIATION {
        let line_dir = (samples[n - 1] - samples[k]).normalize();
        let (left_seg, left_err) = constrained_cubic_fit(&samples[..=k], u0, -line_dir);
        if left_err <= tol {
            return Some((
                [left_seg, line_seg(samples[k], samples[n - 1])],
                [false, true],
            ));
        }
    }

    let (left_seg, left_err) = constrained_cubic_fit(&samples[..=k], u0, -dir);
    let (right_seg, right_err) = constrained_cubic_fit(&samples[k..], dir, u1);
    if left_err.max(right_err) <= tol {
        Some(([left_seg, right_seg], [false, false]))
    } else {
        None
    }
}

/// An open polyline as a curve-fitting source for kurbo, parameterized
/// uniformly by sample index (samples are equally spaced by arc length).
struct PolylineSource<'a> {
    pts: &'a [Point],
}

impl PolylineSource<'_> {
    fn eval(&self, t: f64) -> (Point, Vec2) {
        let n = self.pts.len();
        let x = t * (n - 1) as f64;
        let i = (x.floor() as usize).min(n - 2);
        let frac = x - i as f64;
        let p0 = self.pts[i];
        let p1 = self.pts[i + 1];
        let pos = Point::new(p0.x + frac * (p1.x - p0.x), p0.y + frac * (p1.y - p0.y));
        // Tangent from a wider window for stability.
        let a = i.saturating_sub(1);
        let b = (i + 2).min(n - 1);
        let d = (self.pts[b] - self.pts[a]) * ((n - 1) as f64 / (b - a) as f64);
        (pos, d)
    }
}

impl ParamCurveFit for PolylineSource<'_> {
    fn sample_pt_tangent(&self, t: f64, _sign: f64) -> kurbo::CurveFitSample {
        let (p, d) = self.eval(t);
        kurbo::CurveFitSample { p, tangent: d }
    }
    fn sample_pt_deriv(&self, t: f64) -> (Point, Vec2) {
        self.eval(t)
    }
    fn break_cusp(&self, _range: Range<f64>) -> Option<f64> {
        None
    }
}

/// Fallback fit: kurbo's near-optimal subdivision (`fit_to_bezpath_opt`),
/// which yields the minimum number of cubics for the requested accuracy
/// but does not constrain the end tangents.
fn fit_open_samples(samples: &[Point], accuracy: f64) -> Vec<[Point; 4]> {
    if samples.len() < 3 || dist_pt(samples[0], samples[samples.len() - 1]) < 1.5 {
        return vec![line_seg(samples[0], samples[samples.len() - 1])];
    }
    let source = PolylineSource { pts: samples };
    let path = fit_to_bezpath_opt(&source, accuracy);
    let mut segs = Vec::new();
    let mut current = samples[0];
    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => current = p,
            PathEl::LineTo(p) => {
                segs.push(line_seg(current, p));
                current = p;
            }
            PathEl::CurveTo(c1, c2, p) => {
                segs.push([current, c1, c2, p]);
                current = p;
            }
            PathEl::QuadTo(c, p) => {
                let c1 = current + (c - current) * (2.0 / 3.0);
                let c2 = p + (c - p) * (2.0 / 3.0);
                segs.push([current, c1, c2, p]);
                current = p;
            }
            PathEl::ClosePath => {}
        }
    }
    if segs.is_empty() {
        segs.push(line_seg(samples[0], samples[samples.len() - 1]));
    }
    // Pin endpoints exactly to the section samples so adjacent sections
    // share on-curve points.
    let last = segs.len() - 1;
    segs[0][0] = samples[0];
    segs[last][3] = samples[samples.len() - 1];
    segs
}

// ── Stage 5a: post-fit cleanup ───────────────────────────────────────

/// Merge adjacent line segments whose shared joint is not a corner and
/// barely deviates from the merged chord. A sub-pixel bump mid-flat can
/// stop straight-run growth, leaving one flat as two lines with a stray
/// joint between them; the source design has a single line there.
fn merge_collinear_lines(mut c: FittedContour) -> FittedContour {
    loop {
        let n = c.segs.len();
        if n < 3 {
            return c;
        }
        let mut merge_at: Option<usize> = None;
        for i in 0..n {
            let p = (i + n - 1) % n;
            if !c.is_line[p] || !c.is_line[i] || c.joint_kind[i] == SplitKind::Corner {
                continue;
            }
            let a = c.segs[p][0];
            let joint = c.segs[i][0];
            let b = c.segs[i][3];
            let chord = b - a;
            let len = chord.hypot();
            if len < 1e-9 {
                continue;
            }
            let dev = (chord.cross(joint - a) / len).abs();
            if dev <= SHORT_STRAIGHT_MAX_DEVIATION {
                merge_at = Some(i);
                break;
            }
        }
        let Some(i) = merge_at else {
            return c;
        };
        let p = (i + c.segs.len() - 1) % c.segs.len();
        let merged = line_seg(c.segs[p][0], c.segs[i][3]);
        c.segs[p] = merged;
        c.segs.remove(i);
        c.is_line.remove(i);
        c.joint_kind.remove(i);
    }
}

/// Replace a tiny curve squeezed between two lines with their sharp
/// intersection. Rasterization rounds sharp corners (especially concave
/// crotches) by a few pixels; the source design has a corner there, and
/// a designer reconstructs it by extending the lines until they meet.
fn collapse_corner_slivers(c: FittedContour) -> FittedContour {
    let n = c.segs.len();
    if n < 3 {
        return c;
    }
    let mut segs = Vec::with_capacity(n);
    let mut is_line = Vec::with_capacity(n);
    let mut joint_kind = Vec::with_capacity(n);
    let mut skip = vec![false; n];
    let mut replace_end: Vec<Option<Point>> = vec![None; n];
    #[allow(clippy::needless_range_loop)] // cyclic neighbor access across several arrays
    for i in 0..n {
        let p = (i + n - 1) % n;
        let nx = (i + 1) % n;
        if c.is_line[i] || !c.is_line[p] || !c.is_line[nx] {
            continue;
        }
        let chord = (c.segs[i][3] - c.segs[i][0]).hypot();
        if chord > CORNER_SLIVER_MAX_CHORD {
            continue;
        }
        let d = match line_intersection(c.segs[p][0], c.segs[p][3], c.segs[nx][3], c.segs[nx][0]) {
            Some(d) => d,
            None => continue,
        };
        let mid = c.segs[i][0].midpoint(c.segs[i][3]);
        if (d - mid).hypot() > CORNER_SLIVER_MAX_REACH {
            continue;
        }
        skip[i] = true;
        replace_end[p] = Some(d);
    }
    for i in 0..n {
        if skip[i] {
            continue;
        }
        let mut seg = c.segs[i];
        if let Some(d) = replace_end[i] {
            seg = line_seg(seg[0], d);
        }
        // If the previous segment was collapsed, start from the corner.
        let p = (i + n - 1) % n;
        if skip[p] {
            if let Some(d) = replace_end[(p + n - 1) % n] {
                if c.is_line[i] {
                    seg = line_seg(d, seg[3]);
                } else {
                    seg[0] = d;
                }
            }
        }
        segs.push(seg);
        is_line.push(c.is_line[i]);
        joint_kind.push(if skip[p] {
            SplitKind::Corner
        } else {
            c.joint_kind[i]
        });
    }
    FittedContour {
        segs,
        is_line,
        joint_kind,
    }
}

/// Clamp handle lengths on very short cubics (crotch fillets, corner
/// rounds). Least-squares fitting on a dozen samples can return handles
/// most of the chord long, overshooting the endpoints into a visible
/// micro-bump; a clean fillet's handles stay near a third of the chord.
fn tame_short_cubic_handles(mut c: FittedContour) -> FittedContour {
    for (i, seg) in c.segs.iter_mut().enumerate() {
        if c.is_line[i] {
            continue;
        }
        let chord = (seg[3] - seg[0]).hypot();
        if chord > SHORT_CUBIC_MAX_CHORD {
            continue;
        }
        let max_len = chord * SHORT_CUBIC_MAX_HANDLE;
        let h1 = seg[1] - seg[0];
        if h1.hypot() > max_len {
            seg[1] = seg[0] + h1 * (max_len / h1.hypot());
        }
        let h2 = seg[2] - seg[3];
        if h2.hypot() > max_len {
            seg[2] = seg[3] + h2 * (max_len / h2.hypot());
        }
    }
    c
}

// ── Stage 5b: G1 alignment and G2 harmonization ──────────────────────

/// Align handle directions across smooth joins for G1 continuity.
///
/// Extrema get exactly axis-aligned handles; joins involving a line take
/// the line's direction (lines own their direction); free joins take the
/// bisector of the incoming/outgoing handles. Corners and joins turning
/// more than `SMOOTH_JOIN_MAX_DEG` are left alone.
fn smooth_joins(mut c: FittedContour) -> FittedContour {
    let n = c.segs.len();
    let max_angle = SMOOTH_JOIN_MAX_DEG.to_radians();
    for i in 0..n {
        // Joint at start of segment i, between segment p = i-1 and i.
        let p = (i + n - 1) % n;
        let kind = c.joint_kind[i];
        if kind == SplitKind::Corner {
            continue;
        }
        let joint = c.segs[i][0];
        let in_vec = joint - c.segs[p][2];
        let out_vec = c.segs[i][1] - joint;
        if in_vec.hypot() < 1e-9 || out_vec.hypot() < 1e-9 {
            continue;
        }
        let angle = angle_between(in_vec, out_vec);
        if angle > max_angle {
            continue;
        }
        let dir = match kind {
            SplitKind::ExtremumX => Vec2::new(0.0, if out_vec.y >= 0.0 { 1.0 } else { -1.0 }),
            SplitKind::ExtremumY => Vec2::new(if out_vec.x >= 0.0 { 1.0 } else { -1.0 }, 0.0),
            _ => {
                let sum = in_vec.normalize() + out_vec.normalize();
                if sum.hypot() < 1e-9 {
                    continue;
                }
                sum.normalize()
            }
        };
        // Lines own their direction: align the curve handle to the line.
        if c.is_line[p] && c.is_line[i] {
            continue;
        }
        let dir = if c.is_line[p] {
            in_vec.normalize()
        } else if c.is_line[i] {
            out_vec.normalize()
        } else {
            dir
        };
        if !c.is_line[p] {
            c.segs[p][2] = joint - dir * in_vec.hypot();
        }
        if !c.is_line[i] {
            c.segs[i][1] = joint + dir * out_vec.hypot();
        }
    }
    c
}

/// Move smooth-join on-curve points to the G2 (equal-curvature) position
/// between the neighboring handles: t = sqrt(p0*p1) / (sqrt(p0*p1) + 1)
/// along a2->b1, where p0 = |a1a2|/|a2 d|, p1 = |d b1|/|b1 b2| and d is
/// the intersection of the handle lines.
fn harmonize(mut c: FittedContour) -> FittedContour {
    let n = c.segs.len();
    for _pass in 0..2 {
        for i in 0..n {
            let p = (i + n - 1) % n;
            let kind = c.joint_kind[i];
            if kind == SplitKind::Corner || c.is_line[p] || c.is_line[i] {
                continue;
            }
            let a1 = c.segs[p][1];
            let a2 = c.segs[p][2];
            let b0 = c.segs[i][0];
            let b1 = c.segs[i][1];
            let b2 = c.segs[i][2];
            // Handles must be collinear through the joint (G1 already
            // enforced); skip degenerate or inflection-like joins where
            // the far handles sit on opposite sides.
            let join_dir = b1 - a2;
            if join_dir.hypot() < 1e-9 {
                continue;
            }
            let side_a = join_dir.cross(a1 - a2);
            let side_b = join_dir.cross(b2 - b1);
            if side_a * side_b <= 0.0 {
                continue;
            }
            let d = match line_intersection(a1, a2, b1, b2) {
                Some(d) => d,
                None => continue,
            };
            let la = dist_pt(a1, a2);
            let lad = dist_pt(a2, d);
            let ldb = dist_pt(d, b1);
            let lb = dist_pt(b1, b2);
            if lad < 1e-9 || lb < 1e-9 {
                continue;
            }
            let p0 = la / lad;
            let p1 = ldb / lb;
            if !(p0.is_finite() && p1.is_finite()) || p0 <= 0.0 || p1 <= 0.0 {
                continue;
            }
            let ratio = (p0 * p1).sqrt();
            let t = ratio / (ratio + 1.0);
            let target = a2 + (b1 - a2) * t;
            let shift = target - b0;
            let shift = if shift.hypot() > HARMONIZE_MAX_SHIFT {
                shift * (HARMONIZE_MAX_SHIFT / shift.hypot())
            } else {
                shift
            };
            let moved = b0 + shift;
            c.segs[p][3] = moved;
            c.segs[i][0] = moved;
        }
    }
    c
}

// ── Assembly ─────────────────────────────────────────────────────────

/// Emit the fitted segments as a closed BezPath (lines as LineTo).
fn assemble(c: &FittedContour) -> BezPath {
    let mut path = BezPath::new();
    if c.segs.is_empty() {
        return path;
    }
    path.move_to(c.segs[0][0]);
    for (i, seg) in c.segs.iter().enumerate() {
        if c.is_line[i] {
            path.line_to(seg[3]);
        } else {
            path.curve_to(seg[1], seg[2], seg[3]);
        }
    }
    path.push(PathEl::ClosePath);
    path
}

/// Fit a whole closed loop with no structural splits (degenerate case:
/// no corners, runs, extrema, or inflections were found).
fn fit_samples_closed(sm: &[(f64, f64)], accuracy: f64) -> BezPath {
    let mut samples: Vec<Point> = sm.iter().map(|&(x, y)| Point::new(x, y)).collect();
    samples.push(samples[0]);
    let segs = fit_open_samples(&samples, accuracy);
    let c = FittedContour {
        joint_kind: vec![SplitKind::Inflection; segs.len()],
        is_line: vec![false; segs.len()],
        segs,
    };
    assemble(&c)
}

// ── Small helpers ────────────────────────────────────────────────────

/// A closed BezPath connecting the points with straight lines.
fn polyline_path(points: &[(f64, f64)]) -> BezPath {
    let mut path = BezPath::new();
    if points.is_empty() {
        return path;
    }
    path.move_to(Point::new(points[0].0, points[0].1));
    for &(x, y) in &points[1..] {
        path.line_to(Point::new(x, y));
    }
    path.push(PathEl::ClosePath);
    path
}

/// A line as a degenerate cubic with handles on the chord at 1/3 and 2/3.
fn line_seg(a: Point, b: Point) -> [Point; 4] {
    [a, a.lerp(b, 1.0 / 3.0), a.lerp(b, 2.0 / 3.0), b]
}

fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt()
}

fn dist_pt(a: Point, b: Point) -> f64 {
    (b - a).hypot()
}

fn angle_between(u: Vec2, v: Vec2) -> f64 {
    u.cross(v).atan2(u.dot(v)).abs()
}

/// Maximum perpendicular deviation of interior points from the chord
/// (Point slice variant).
fn chord_deviation_pts(points: &[Point]) -> f64 {
    let tuples: Vec<(f64, f64)> = points.iter().map(|p| (p.x, p.y)).collect();
    chord_deviation(&tuples)
}

/// Maximum perpendicular deviation of interior points from the chord.
fn chord_deviation(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let (ax, ay) = points[0];
    let (bx, by) = points[n - 1];
    let dx = bx - ax;
    let dy = by - ay;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-12 {
        return 0.0;
    }
    points[1..n - 1]
        .iter()
        .map(|&(px, py)| ((px - ax) * dy - (py - ay) * dx).abs() / len)
        .fold(0.0, f64::max)
}

/// Intersection of the infinite lines a1-a2 and b1-b2 (None if parallel).
fn line_intersection(a1: Point, a2: Point, b1: Point, b2: Point) -> Option<Point> {
    let da = a2 - a1;
    let db = b2 - b1;
    let denom = da.cross(db);
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = (b1 - a1).cross(db) / denom;
    Some(a1 + da * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectorize::subpixel::SubpixelContour;

    #[test]
    fn circle_fits_to_four_smooth_points() {
        // 200px-diameter circle sampled densely.
        let points: Vec<(f64, f64)> = (0..1024)
            .map(|i| {
                let a = i as f64 / 1024.0 * std::f64::consts::TAU;
                (300.0 + 100.0 * a.cos(), 300.0 + 100.0 * a.sin())
            })
            .collect();
        let contour = SubpixelContour { points };
        let path = trace_contour(&contour, 0.5, None);
        let oncurves = path
            .elements()
            .iter()
            .filter(|el| matches!(el, PathEl::CurveTo(..) | PathEl::LineTo(..)))
            .count();
        assert!(
            (4..=6).contains(&oncurves),
            "circle should fit with ~4 points, got {oncurves}"
        );
        let lines = path
            .elements()
            .iter()
            .filter(|el| matches!(el, PathEl::LineTo(..)))
            .count();
        assert_eq!(lines, 0, "circle must contain no line segments");
    }

    #[test]
    fn rounded_rectangle_has_lines_and_corner_free_joins() {
        // Rectangle 300x200 with r=40 rounded corners, dense sampling.
        let mut points = Vec::new();
        let (w, h, r) = (300.0, 200.0, 40.0);
        let arc = |cx: f64, cy: f64, a0: f64, points: &mut Vec<(f64, f64)>| {
            for i in 0..64 {
                let a = a0 + i as f64 / 64.0 * std::f64::consts::FRAC_PI_2;
                points.push((cx + r * a.cos(), cy + r * a.sin()));
            }
        };
        // Walk CCW starting on the bottom edge.
        for i in 0..128 {
            points.push((r + (w - 2.0 * r) * i as f64 / 128.0, 0.0));
        }
        arc(w - r, r, -std::f64::consts::FRAC_PI_2, &mut points);
        for i in 0..96 {
            points.push((w, r + (h - 2.0 * r) * i as f64 / 96.0));
        }
        arc(w - r, h - r, 0.0, &mut points);
        for i in 0..128 {
            points.push((w - r - (w - 2.0 * r) * i as f64 / 128.0, h));
        }
        arc(r, h - r, std::f64::consts::FRAC_PI_2, &mut points);
        for i in 0..96 {
            points.push((0.0, h - r - (h - 2.0 * r) * i as f64 / 96.0));
        }
        arc(r, r, std::f64::consts::PI, &mut points);
        let contour = SubpixelContour { points };
        let path = trace_contour(&contour, 0.5, None);
        let lines = path
            .elements()
            .iter()
            .filter(|el| matches!(el, PathEl::LineTo(..)))
            .count();
        assert_eq!(
            lines, 4,
            "rounded rect should have exactly 4 straight sides"
        );
    }
}

#[cfg(test)]
mod fit_isolation_tests {
    use super::*;

    #[test]
    fn quarter_circle_fits_one_cubic() {
        let samples: Vec<Point> = (0..=157)
            .map(|i| {
                let a = i as f64 / 157.0 * std::f64::consts::FRAC_PI_2;
                Point::new(100.0 * a.cos(), 100.0 * a.sin())
            })
            .collect();
        let segs = fit_open_samples(&samples, 1.5);
        assert_eq!(
            segs.len(),
            1,
            "quarter circle should fit one cubic, got {}",
            segs.len()
        );
    }
}

#[cfg(test)]
mod ref_cubic_fit_test {
    use super::*;
    use kurbo::{CubicBez, ParamCurve};

    #[test]
    fn reference_o_quadrant_fits_one_cubic() {
        // Bottom-right quadrant of the reference 'o' (squarish, strong tension).
        let c = CubicBez::new(
            Point::new(316.0, -16.0),
            Point::new(482.0, -16.0),
            Point::new(598.0, 110.0),
            Point::new(600.0, 288.0),
        );
        let samples: Vec<Point> = (0..=400).map(|i| c.eval(i as f64 / 400.0)).collect();
        let segs = fit_open_samples(&samples, 1.5);
        assert_eq!(
            segs.len(),
            1,
            "reference quadrant should fit one cubic, got {}",
            segs.len()
        );
    }
}
