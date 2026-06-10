// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Corner and extrema detection with minimal Bezier curve fitting from an
//! optimal polygon — the fitting stage of the LEGACY binary pipeline.
//!
//! Anti-aliased sources use `typefit` instead (see the `vectorize` module
//! docs for the routing); this stage serves aliased/1-bit sources, where
//! the boundary is a pixel staircase and most of the logic here exists to
//! tell genuine structure from staircase artifacts.
//!
//! Splits the polygon at both corners (via alpha parameter) and extrema
//! (where x or y changes direction), then fits minimal cubic Beziers
//! through each short section. Because sections run extrema-to-extrema,
//! handles naturally align H/V and point counts stay minimal.

use std::collections::HashSet;

use kurbo::{BezPath, PathEl, Point, fit_to_bezpath_opt, simplify::SimplifyBezPath};

use crate::TraceDiagnostics;

use super::polygon::Polygon;

// ── Named constants ──────────────────────────────────────

/// Smoothed-alpha threshold for detecting straight-to-curve transitions.
/// Below this value the polygon region is considered straight (a stem or
/// crossbar); above it the region is curved.
const CURVATURE_TRANSITION_THRESHOLD: f64 = 0.50;

/// Large, smooth contours tend to create extra staircase transition points
/// with the default threshold. Use a slightly stricter transition cutoff only
/// for those high-complexity contours; smaller contours need the lower cutoff
/// to preserve joins in glyphs like `a` and `n`.
const COMPLEX_CONTOUR_MIN_VERTICES: usize = 100;
const COMPLEX_CONTOUR_TRANSITION_THRESHOLD: f64 = 0.55;

/// Minimum chord length (in polygon-coordinate units) between adjacent
/// split points. Sections shorter than this are candidates for removal
/// to avoid creating tiny no-man's-land segments.
const MIN_SECTION_CHORD: f64 = 8.0;

/// Minimum direction change (degrees) at a polygon vertex for a
/// moderate-alpha corner candidate to be accepted. Alpha alone conflates
/// "far from the neighbor chord" with "sharp turn": on large smooth arcs
/// the optimal polygon uses long segments, so mid-arc vertices deviate far
/// from the chord (alpha up to ~0.93) while only turning ~10-20 degrees.
/// Shallow-turn corners are still accepted when alpha >=
/// FALSE_CORNER_GENUINE_ALPHA (e.g. serif and apex joins in `v`, which
/// turn 18-25 degrees but score alpha >= 0.97).
const MIN_CORNER_TURN_DEG: f64 = 30.0;

/// Collinearity tolerance (polygon units) for straight probes around
/// transition crossings.
const TRANSITION_STRAIGHT_TOLERANCE: f64 = 3.0;

/// Maximum span for a flat to count as an overshoot flat. Longer
/// axis-aligned straights at a bbox extreme are real features (stem
/// edges, crossbars), not the locally flat extremum of a curve.
const OVERSHOOT_FLAT_MAX_SPAN: f64 = 150.0;

/// Minimum adjacent polygon-segment length for a shallow-turn,
/// moderate-alpha corner candidate to be accepted as a straight-to-curve
/// junction. A genuine junction (stem meeting an arch) has the straight
/// itself as one flank; mid-arc bulge vertices only have short facets.
const CORNER_JUNCTION_MIN_FLANK: f64 = 100.0;

/// A transition-pair run that is nearly axis-aligned and sits at the
/// contour's corresponding bbox extreme is an overshoot flat (the locally
/// flat top/bottom/side of a round shape), not a deliberate straight.
/// Band (polygon units) around the bbox extreme, and maximum angle from
/// the axis (degrees).
const TRANSITION_EXTREME_BAND: f64 = 18.0;
const TRANSITION_EXTREME_AXIS_MAX_DEG: f64 = 20.0;

/// A polygon segment at least this long is a straight line in the source
/// image, so both its endpoints are structural split points — even when
/// the line joins its neighbors tangentially, which leaves every vertex
/// with low alpha (corner detection) and too few vertices for smoothed
/// alpha statistics (transition detection) to notice. Scaled up on large
/// contours where polygon facets of gentle curves grow long; the optimal
/// polygon keeps facets of genuinely curved regions below ~15% of the
/// bbox diagonal.
const LONG_SEGMENT_SPLIT_MIN: f64 = 90.0;
const LONG_SEGMENT_SPLIT_DIAG_FRACTION: f64 = 0.15;

/// Shallow-turn corner candidates this close to an accepted corner are
/// re-admitted: they are the tangent points where a terminal cut or serif
/// ends and the curve begins — standard structural points in type
/// outlines. Mid-arc false corners (the reason shallow turns are rejected)
/// never have a genuine corner nearby.
const CORNER_NEIGHBOR_READMIT_VERTICES: usize = 4;
const CORNER_NEIGHBOR_READMIT_DIST: f64 = 60.0;

/// Section chord length below which a more permissive straightness
/// tolerance is applied. Bitmap tracing creates small curved artifacts
/// at junctions that should be straight lines.
const SHORT_SECTION_THRESHOLD: f64 = 100.0;

/// Permissive straightness tolerance (as fraction of chord length) for
/// sections shorter than `SHORT_SECTION_THRESHOLD`.
const SHORT_SECTION_TOLERANCE: f64 = 0.04;

/// Chord length above which a curved section is split at its maximum-deviation
/// vertex. Prevents single cubics from being forced to represent large S-curves
/// or other complex shapes that need multiple segments.
const LONG_CURVE_SPLIT_CHORD: f64 = 200.0;

/// Minimum chord for a curve section to be eligible for Pass 1.5
/// (splitting long curves that contain a straight run).
const PASS15_MIN_SECTION_CHORD: f64 = 500.0;

/// Minimum chord length for a straight run extracted by Pass 1.5.
const PASS15_MIN_STRAIGHT_CHORD: f64 = 200.0;

/// Maximum perpendicular deviation (in polygon units) for a run of
/// points to be considered straight during Pass 1.5 extraction.
const PASS15_STRAIGHT_TOLERANCE: f64 = 3.0;

/// Minimum number of smoothed points for a curve sub-section created
/// by Pass 1.5. Fewer points than this can't produce a reasonable cubic.
const PASS15_MIN_CURVE_POINTS: usize = 4;

/// Maximum number of smoothed points before a sub-section is promoted
/// from curve to line in Pass 1.5. Avoids awkward short curves at
/// chamfer-to-stem transitions.
const PASS15_SHORT_SUBSECTION: usize = 7;

/// Pass 1.5 thresholds for dense low-resolution contours after staircase
/// suppression. These contours need stem/crossbar extraction at shorter spans
/// than clean glyphs, otherwise an entire stem+arch section is fit as one
/// cubic and gains extra validation/extrema points.
const DENSE_PASS15_MIN_SECTION_CHORD: f64 = 120.0;
const DENSE_PASS15_MIN_STRAIGHT_CHORD: f64 = 80.0;
const DENSE_PASS15_STRAIGHT_TOLERANCE: f64 = 4.0;
const DENSE_PASS15_SHORT_SUBSECTION: usize = 5;

/// Number of follow-up extrema passes after the first split list is built.
/// A long base segment can hide an obvious local x/y extrema because one of
/// its far-away endpoints is more extreme. Once the first extrema split lands,
/// the smaller child section exposes the local "marble stop" point.
const EXTREMA_REFINEMENT_PASSES: usize = 2;

/// Maximum chord for a flanking section when filtering false-corner clusters.
/// A moderate corner is suppressed only if BOTH its flanking section chords
/// are below this threshold, indicating it is a staircase-artifact cluster
/// rather than a genuine geometric feature.
const FALSE_CORNER_MAX_FLANK: f64 = 60.0;

/// Alpha at or above which a corner is definitively genuine and is never
/// suppressed by false-corner filtering. Set below 1.0 to protect high-alpha
/// corners that mark real geometric features (e.g. inflection points).
const FALSE_CORNER_GENUINE_ALPHA: f64 = 0.95;

/// Activate the dense staircase filter only for contours that still look like
/// low-resolution raster stairs after normal false-corner suppression. Clean
/// glyph traces should stay on the ordinary path.
const DENSE_STAIRCASE_MIN_VERTICES: usize = 180;
const DENSE_STAIRCASE_MIN_CORNER_RATIO: f64 = 0.55;
const DENSE_STAIRCASE_MIN_SPLITS: usize = 28;
const DENSE_STAIRCASE_MAX_FLANK: f64 = 120.0;
const DENSE_STAIRCASE_MAX_MERGED_CHORD: f64 = 220.0;
/// Permit tiny right-angle stair steps on dense low-resolution contours to
/// merge into the surrounding smooth run. True stem/corner features usually
/// have at least one long flank and are rejected by the flank limits above.
const DENSE_STAIRCASE_MIN_SOFT_TURN_DOT: f64 = -0.05;
const DENSE_STAIRCASE_GENUINE_ALPHA: f64 = 0.985;

/// Maximum ratio between the two handle lengths of a fitted cubic.
/// Prevents lopsided curves where one handle dominates.
const MAX_HANDLE_RATIO: f64 = 1.5;

/// Number of samples along a cubic for Hausdorff error measurement.
/// Higher = more accurate error but slower grid search.
const CURVE_DEVIATION_SAMPLES: usize = 96;

/// Maximum recursive splits added by post-fit validation for one original
/// curve section. This catches wild cubic bowing without runaway point growth.
const MAX_VALIDATION_SPLIT_DEPTH: usize = 2;

/// Absolute and relative divergence thresholds for post-fit validation,
/// measured in polygon-coordinate units before the font transform.
const DIVERGENCE_ABS_TOLERANCE: f64 = 12.0;
const DIVERGENCE_REL_TOLERANCE: f64 = 0.08;
const DIVERGENCE_MIN_SPLIT_CHORD: f64 = 180.0;

/// Final whole-contour divergence guard. Most repairs happen section-by-
/// section, but missed corners can still create a globally wrong shape. This
/// diagnostic is intentionally conservative: it only flags large visual
/// misses, not ordinary fitting error.
const FINAL_DIVERGENCE_ABS_TOLERANCE: f64 = 18.0;
const FINAL_DIVERGENCE_REL_TOLERANCE: f64 = 0.025;
const FINAL_PATH_LINE_SAMPLE_STEP: f64 = 6.0;
const FINAL_PATH_CURVE_SAMPLES: usize = 64;
const FINAL_REPAIR_SMOOTH_ITERATIONS: usize = 1;
const FINAL_REPAIR_ONCURVE_SCORE_WEIGHT: f64 = 0.30;
const FINAL_REPAIR_GOOD_ENOUGH_REL_TOLERANCE: f64 = 0.30;
const SOURCE_BACKED_LINE_MIN_CHORD: f64 = 24.0;
const SOURCE_BACKED_LINE_ABS_TOLERANCE: f64 = 2.5;
const SOURCE_BACKED_LINE_REL_TOLERANCE: f64 = 0.045;
const NEAR_LINEAR_CURVE_MIN_CHORD: f64 = 24.0;
const NEAR_LINEAR_CURVE_ABS_TOLERANCE: f64 = 5.0;
const NEAR_LINEAR_CURVE_REL_TOLERANCE: f64 = 0.040;
const CURVEIFY_LINE_CHAIN_MIN_SEGMENTS: usize = 3;
const CURVEIFY_LINE_CHAIN_MIN_CHORD: f64 = 70.0;
const CURVEIFY_LINE_CHAIN_MIN_DEVIATION: f64 = 6.0;
const CURVEIFY_LINE_CHAIN_MAX_RECTILINEAR_RATIO: f64 = 0.70;
const CURVEIFY_LINE_CHAIN_MIN_TURN_DOT: f64 = 0.20;

/// Minimum prominence for promoting a fitted cubic's interior x/y extrema to
/// an on-curve point. The relative threshold scales with section chord.
const EXTREMA_PROMINENCE_ABS: f64 = 4.0;
const EXTREMA_PROMINENCE_REL: f64 = 0.015;
const EXTREMA_MIN_T: f64 = 0.05;
const EXTREMA_MAX_T: f64 = 0.95;

/// H/V snap threshold for line segments: if one axis delta is less than
/// this fraction of the other, snap the minor axis to zero.
const HV_LINE_SNAP_RATIO: f64 = 0.05;

/// Maximum perpendicular deviation for merging consecutive collinear
/// line segments into a single line.
const COLLINEAR_MERGE_TOLERANCE: f64 = 1.5;

/// tan(40deg) — threshold for snapping tangent vectors to H/V.
///
/// H/V is still the preferred type-design handle shape, but candidate fitting
/// can override the snap when the raster outline error shows that a diagonal
/// handle is materially better.
const TAN_40_DEG: f64 = 0.839;

/// Minimum error improvement required before using an unsnapped diagonal
/// tangent candidate. Keeps H/V type-design handles unless the raster outline
/// clearly says the segment wants a diagonal handle.
const DIAGONAL_TANGENT_MIN_GAIN: f64 = 16.0;
const DIAGONAL_TANGENT_REL_GAIN: f64 = 0.06;

/// Secondary, narrower escape hatch for diagonal handles. This catches cases
/// where an H/V snap is typographically wrong but the absolute error gain is
/// not large enough for the broad structural gate above.
const DIAGONAL_TANGENT_CLEAN_GAIN: f64 = 4.0;
const DIAGONAL_TANGENT_CLEAN_GAIN_REL: f64 = 0.02;
const DIAGONAL_TANGENT_CLEAN_MAX_ERR: f64 = 2.0;
const DIAGONAL_TANGENT_CLEAN_MIN_CHORD: f64 = 150.0;

/// Medium-strength escape hatch for visible H/V over-snapping. This catches
/// corner-to-curve joins where the snapped tangent makes the curve visibly
/// leave the source outline, but keeps the broad structural preference for
/// H/V handles when both candidates fit similarly.
const DIAGONAL_TANGENT_VISIBLE_SNAPPED_ERR: f64 = 5.0;
const DIAGONAL_TANGENT_VISIBLE_GAIN: f64 = 2.0;
const DIAGONAL_TANGENT_VISIBLE_MAX_ERR: f64 = 4.0;
const DIAGONAL_TANGENT_VISIBLE_MIN_CHORD: f64 = 120.0;

/// Local escape hatch for short smooth sections where the raw outline fit
/// clearly rejects the H/V snap even without adjacent line/corner context.
/// This is intentionally tighter than the visible-join rule so ordinary
/// type-design H/V handles still win when the diagonal fit is merely close.
const DIAGONAL_TANGENT_LOCAL_SNAPPED_ERR: f64 = 5.0;
const DIAGONAL_TANGENT_LOCAL_GAIN: f64 = 4.0;
const DIAGONAL_TANGENT_LOCAL_MAX_ERR: f64 = 2.0;
const DIAGONAL_TANGENT_LOCAL_MIN_CHORD: f64 = 50.0;
const DIAGONAL_TANGENT_LOCAL_MAX_CHORD: f64 = 120.0;

/// Diagnostic-only threshold for cases where the raster fit prefers a
/// diagonal handle, but the current tangent policy still keeps H/V.
const DIAGONAL_TANGENT_NEAR_MISS_GAIN: f64 = 2.0;
const DIAGONAL_TANGENT_NEAR_MISS_MAX_ERR: f64 = 8.0;

/// Minimum handle length, as a fraction of chord, for artificial validation
/// split points that are supposed to preserve smooth continuity. Without this,
/// a child cubic can satisfy tangent direction with an almost-zero handle,
/// producing a visible bump even though the on-curve point is smooth.
const CONTINUITY_MIN_HANDLE_RATIO: f64 = 0.22;

/// Parameters for curve generation.
pub struct CurveParams {
    /// Maximum alpha for smooth curves. Vertices with alpha >= this
    /// are corners. Default: 0.80. (Only used when smooth_only=false.)
    pub alphamax: f64,
    /// Curve fitting accuracy (in pixel-corner coordinates).
    /// Smaller = more points, closer fit. ~0.5 is good for type.
    pub accuracy: f64,
    /// Laplacian smoothing iterations applied to polygon vertices
    /// before curve fitting. Removes pixel staircase noise.
    /// 0 = no smoothing. 3 = good default.
    pub smooth_iterations: usize,
    /// If true, use experimental smooth-only pipeline: all on-curve points
    /// are smooth, placed at extrema, with H/V handles. No corner detection.
    pub smooth_only: bool,
    /// If true, fit the whole polygon with kurbo's global optimizer.
    pub global_fit: bool,
}

impl Default for CurveParams {
    fn default() -> Self {
        Self {
            alphamax: 0.80,
            accuracy: 0.5,
            smooth_iterations: 3,
            smooth_only: false,
            global_fit: false,
        }
    }
}

/// Minimum absolute protrusion (in polygon-coordinate units) for a
/// vertex to count as a segment extremum. Filters out sub-pixel noise.
/// Also uses a relative threshold (5% of segment diagonal) for small features.
const MIN_PROTRUSION_ABS: f64 = 2.0;
const MIN_PROTRUSION_REL: f64 = 0.05;

/// Find the bounding-box extrema of an entire contour (no-corners case).
///
/// Returns the indices of the single topmost, bottommost, leftmost,
/// rightmost vertices — exactly 4 (or fewer if coincident).
fn find_contour_extrema(vertices: &[(f64, f64)]) -> Vec<usize> {
    let m = vertices.len();
    if m < 4 {
        return vec![];
    }
    let mut min_x = 0;
    let mut max_x = 0;
    let mut min_y = 0;
    let mut max_y = 0;
    for j in 1..m {
        if vertices[j].0 < vertices[min_x].0 {
            min_x = j;
        }
        if vertices[j].0 > vertices[max_x].0 {
            max_x = j;
        }
        if vertices[j].1 < vertices[min_y].1 {
            min_y = j;
        }
        if vertices[j].1 > vertices[max_y].1 {
            max_y = j;
        }
    }
    let mut extrema = vec![min_x, max_x, min_y, max_y];
    extrema.sort_unstable();
    extrema.dedup();
    extrema
}

/// Find the most extreme interior vertex per axis within a segment.
///
/// Between two split points (corners), finds the single vertex that
/// protrudes furthest in each axis direction beyond both endpoints.
/// Only includes vertices that protrude by at least `MIN_PROTRUSION`.
fn find_segment_extrema(
    vertices: &[(f64, f64)],
    start: usize,
    end: usize,
    total: usize,
) -> Vec<usize> {
    let (sx, sy) = vertices[start];
    let (ex, ey) = vertices[end];
    let baseline_min_x = sx.min(ex);
    let baseline_max_x = sx.max(ex);
    let baseline_min_y = sy.min(ey);
    let baseline_max_y = sy.max(ey);

    // Dynamic protrusion threshold: use the smaller of the absolute
    // minimum and a percentage of the segment diagonal. This lets
    // small features (like the tail of an 'a') register extrema
    // that would be filtered out by a fixed absolute threshold.
    let diag = ((ex - sx).powi(2) + (ey - sy).powi(2)).sqrt();
    let min_protrusion = MIN_PROTRUSION_ABS.min(diag * MIN_PROTRUSION_REL).max(0.5);

    let mut min_x = baseline_min_x;
    let mut max_x = baseline_max_x;
    let mut min_y = baseline_min_y;
    let mut max_y = baseline_max_y;
    let mut min_x_idx: Option<usize> = None;
    let mut max_x_idx: Option<usize> = None;
    let mut min_y_idx: Option<usize> = None;
    let mut max_y_idx: Option<usize> = None;

    let mut i = (start + 1) % total;
    while i != end {
        let (x, y) = vertices[i];
        if x < min_x {
            min_x = x;
            min_x_idx = Some(i);
        }
        if x > max_x {
            max_x = x;
            max_x_idx = Some(i);
        }
        if y < min_y {
            min_y = y;
            min_y_idx = Some(i);
        }
        if y > max_y {
            max_y = y;
            max_y_idx = Some(i);
        }
        i = (i + 1) % total;
    }

    let mut extrema = Vec::new();
    if let Some(i) = min_x_idx {
        if baseline_min_x - min_x >= min_protrusion {
            extrema.push(i);
        }
    }
    if let Some(i) = max_x_idx {
        if max_x - baseline_max_x >= min_protrusion {
            extrema.push(i);
        }
    }
    if let Some(i) = min_y_idx {
        if baseline_min_y - min_y >= min_protrusion {
            extrema.push(i);
        }
    }
    if let Some(i) = max_y_idx {
        if max_y - baseline_max_y >= min_protrusion {
            extrema.push(i);
        }
    }

    extrema.sort_unstable();
    extrema.dedup();
    extrema
}

/// Convert a polygon to a BezPath with minimal cubic Beziers.
///
/// ## Multi-pass pipeline
///
/// 1. **Corner + transition detection** — classify each vertex as corner
///    (alpha >= alphamax) or curvature transition (straight ↔ curved).
/// 2. **Extrema insertion** — find per-segment bounding-box extrema in
///    curved sections (or global extrema if no corners exist).
/// 3. **Short-section removal** — drop transitions that create tiny
///    sections between corners.
/// 4. **Pass 1: classify** — each section between split points is labeled
///    LINE or CURVE based on collinear deviation.
/// 5. **Pass 1.5: split long curves** — oversized curve sections containing
///    a straight run are split into up to 3 sub-sections (see
///    `split_long_curve_sections()`).
/// 6. **Pass 2: emit** — lines become `LineTo`, curves get a single cubic
///    fit via `fit_single_cubic()`, then H/V snap + collinear merge.
pub fn polygon_to_bezpath_with_diagnostics(
    poly: &Polygon,
    params: &CurveParams,
) -> (BezPath, TraceDiagnostics) {
    debug_assert!(poly.vertices.len() >= 3);
    let m = poly.vertices.len();
    if m < 3 {
        return (BezPath::new(), TraceDiagnostics::default());
    }

    let v = &poly.vertices;

    // DEBUG: output polygon as straight lines (no curve fitting)
    if std::env::var("IMG2BEZ_DEBUG_POLYGON").is_ok() {
        let mut path = BezPath::new();
        path.move_to(Point::new(v[0].0, v[0].1));
        for &(x, y) in &v[1..] {
            path.line_to(Point::new(x, y));
        }
        path.push(PathEl::ClosePath);
        return (path, TraceDiagnostics::default());
    }

    // Fit the whole polygon using kurbo's global optimizer.
    if params.global_fit || std::env::var("IMG2BEZ_DEBUG_FIT_OPT").is_ok() {
        return (
            fit_smooth_closed(v, params.accuracy),
            TraceDiagnostics::default(),
        );
    }

    // Compute alpha for each vertex.
    let alphas: Vec<f64> = (0..m)
        .map(|j| {
            let i = if j == 0 { m - 1 } else { j - 1 };
            let k = (j + 1) % m;
            compute_alpha(v[i], v[j], v[k])
        })
        .collect();

    // Find corner indices (sharp turns). Alpha flags candidates; the turn
    // angle confirms moderate-alpha ones, rejecting mid-arc vertices of
    // large smooth curves whose alpha is high only because the polygon
    // segments are long. Very high alpha (>= FALSE_CORNER_GENUINE_ALPHA)
    // is accepted regardless of turn: genuine shallow joins (serifs, `v`
    // apexes) turn under 30 degrees but score alpha well above it.
    // A shallow-turn, moderate-alpha candidate is still accepted when one
    // of its flanking polygon segments is long: that segment is a real
    // straight and the vertex is its junction with a curve (e.g. an `n`
    // stem meeting the arch at ~11 degrees).
    let mut corners: Vec<usize> = (0..m)
        .filter(|&j| {
            alphas[j] >= params.alphamax
                && (alphas[j] >= FALSE_CORNER_GENUINE_ALPHA
                    || vertex_turn_degrees(v, j, m) >= MIN_CORNER_TURN_DEG
                    || max_flank_length(v, j, m) >= CORNER_JUNCTION_MIN_FLANK)
        })
        .collect();

    // Second pass: re-admit shallow-turn candidates near an accepted
    // corner — the tangent points where a terminal cut or serif ends and
    // the curve begins.
    let accepted: Vec<usize> = corners.clone();
    for j in 0..m {
        if alphas[j] < params.alphamax || corners.contains(&j) {
            continue;
        }
        let near_accepted = accepted.iter().any(|&c| {
            let d = j.abs_diff(c);
            let cyclic = d.min(m - d);
            cyclic <= CORNER_NEIGHBOR_READMIT_VERTICES
                && tuple_distance(v[j], v[c]) <= CORNER_NEIGHBOR_READMIT_DIST
        });
        if near_accepted {
            corners.push(j);
        }
    }
    corners.sort_unstable();
    let corner_set: HashSet<usize> = corners.iter().copied().collect();

    // Find curvature transitions: where the polygon changes from
    // straight (alpha ≈ 0) to curved or vice versa. These are
    // the natural split points at stem/crossbar boundaries.
    let transition_threshold = if m >= COMPLEX_CONTOUR_MIN_VERTICES {
        COMPLEX_CONTOUR_TRANSITION_THRESHOLD
    } else {
        CURVATURE_TRANSITION_THRESHOLD
    };
    let transitions = find_curvature_transitions(&alphas, transition_threshold);
    let transitions = filter_weak_transitions(&transitions, &corner_set, v, m);

    // Build split points: corners + ALL transitions.
    // Corners and transitions serve different structural purposes:
    // corners mark sharp angular changes, transitions mark where
    // straight sections meet curved sections. Both are needed even
    // when they're near each other (e.g., a chamfered corner adjacent
    // to a stem/curve boundary).

    // Endpoints of long polygon segments are also structural splits: a
    // long facet is a straight line in the source, but when it joins its
    // neighbors tangentially (e.g. a stem flowing into an arch) neither
    // corner nor transition detection can see it.
    let long_segment_threshold =
        (polygon_bbox_diagonal(v) * LONG_SEGMENT_SPLIT_DIAG_FRACTION).max(LONG_SEGMENT_SPLIT_MIN);
    let long_segment_splits: Vec<usize> = (0..m)
        .flat_map(|j| {
            let k = (j + 1) % m;
            if tuple_distance(v[j], v[k]) >= long_segment_threshold {
                vec![j, k]
            } else {
                vec![]
            }
        })
        .collect();

    let mut base_splits: Vec<usize> = corners
        .iter()
        .copied()
        .chain(transitions.iter().copied())
        .chain(long_segment_splits.iter().copied())
        .collect();
    base_splits.sort_unstable();
    base_splits.dedup();
    // Merge only non-corner transitions that are at the same vertex.
    base_splits = merge_nearby_preserve_corners(base_splits, 1, m, &corner_set);

    let split_points = build_split_points(v, &base_splits, &corner_set, params, m);

    // DEBUG: print split analysis when IMG2BEZ_DEBUG_SPLITS is set
    if std::env::var("IMG2BEZ_DEBUG_SPLITS").is_ok() {
        eprintln!(
            "=== polygon_to_bezpath debug (contour with {} vertices) ===",
            m
        );
        eprintln!("  Total polygon vertices: {}", m);
        eprintln!("  Corners ({}):", corners.len());
        for j in 0..m {
            if alphas[j] >= params.alphamax && !corner_set.contains(&j) {
                eprintln!(
                    "    rejected[{}] = ({:.1}, {:.1})  alpha={:.3} turn={:.1}deg",
                    j,
                    v[j].0,
                    v[j].1,
                    alphas[j],
                    vertex_turn_degrees(v, j, m)
                );
            }
        }
        for &ci in &corners {
            eprintln!(
                "    corner[{}] = ({:.1}, {:.1})  alpha={:.3} turn={:.1}deg",
                ci,
                v[ci].0,
                v[ci].1,
                alphas[ci],
                vertex_turn_degrees(v, ci, m)
            );
        }
        eprintln!("  Transitions ({}):", transitions.len());
        for &ti in &transitions {
            eprintln!(
                "    transition[{}] = ({:.1}, {:.1})  alpha={:.3}",
                ti, v[ti].0, v[ti].1, alphas[ti]
            );
        }
        eprintln!("  Final split_points ({}):", split_points.len());
        for &si in &split_points {
            let label = if corners.contains(&si) {
                "corner"
            } else if transitions.contains(&si) {
                "transition"
            } else {
                "extremum"
            };
            eprintln!(
                "    split[{}] = ({:.1}, {:.1})  [{} alpha={:.3}]",
                si, v[si].0, v[si].1, label, alphas[si]
            );
        }
        eprintln!("===");
    }

    if split_points.is_empty() {
        // No corners or extrema: smooth cyclically then fit entire closed curve.
        let smoothed = laplacian_smooth(v, params.smooth_iterations, true);
        return (
            fit_smooth_closed(&smoothed, params.accuracy),
            TraceDiagnostics::default(),
        );
    }

    let mut diagnostics = TraceDiagnostics::default();

    // Pass 0: remove false-corner clusters (staircase artifacts from low alphamax).
    // Moderate corners with very short sections on both sides are suppressed.
    let mut split_points = filter_false_corners(&split_points, v, &alphas, params.alphamax);
    let (dense_filtered, removed) = filter_dense_staircase_corners(
        &split_points,
        v,
        &alphas,
        params.alphamax,
        corners.len(),
        m,
    );
    split_points = dense_filtered;
    diagnostics.oversegmented_splits_removed += removed;
    let dense_staircase_active = removed > 0;
    if std::env::var("IMG2BEZ_DEBUG_SPLITS").is_ok() && removed > 0 {
        eprintln!(
            "  Dense staircase filter removed {} split(s); {} remain",
            removed,
            split_points.len()
        );
        for &si in &split_points {
            eprintln!(
                "    kept[{}] = ({:.1}, {:.1}) alpha={:.3}",
                si, v[si].0, v[si].1, alphas[si]
            );
        }
        eprintln!("===");
    }

    if split_points.is_empty() {
        let smoothed = laplacian_smooth(v, params.smooth_iterations, true);
        return (fit_smooth_closed(&smoothed, params.accuracy), diagnostics);
    }

    // Two-pass fitting: first classify all sections, then fit curves
    // with tangent constraints from adjacent line sections.
    let mut num_splits = split_points.len();

    // Pass 1: classify each section as line or curve.
    let mut sections: Vec<SectionInfo> = Vec::with_capacity(num_splits);
    let debug_splits = std::env::var("IMG2BEZ_DEBUG_SPLITS").is_ok();

    for si in 0..num_splits {
        let start = split_points[si];
        let end = split_points[(si + 1) % num_splits];
        let segment = extract_cyclic(v, start, end, m);

        if segment.len() <= 2 {
            sections.push(SectionInfo {
                is_line: true,
                raw: segment.clone(),
                smoothed: segment,
            });
        } else {
            let smoothed = laplacian_smooth(&segment, params.smooth_iterations, false);
            let max_dev = collinear_deviation(&smoothed);
            let p0 = smoothed[0];
            let pn = smoothed[smoothed.len() - 1];
            let seg_len = ((pn.0 - p0.0).powi(2) + (pn.1 - p0.1).powi(2)).sqrt();
            // For short sections (< 100 polygon units), use a more
            // permissive absolute tolerance. Bitmap tracing creates small
            // curved artifacts at junctions that should be straight lines.
            let line_tol = if seg_len < SHORT_SECTION_THRESHOLD {
                (seg_len * SHORT_SECTION_TOLERANCE).max(2.0)
            } else {
                (seg_len * 0.04).max(2.0)
            };
            let is_line = max_dev <= line_tol;
            if debug_splits {
                let kind = if is_line { "LINE" } else { "CURVE" };
                eprintln!(
                    "  Section[{}] ({:.1},{:.1})->({:.1},{:.1})\
                     len={:.1} pts={} dev={:.2} tol={:.2} => {}",
                    si,
                    p0.0,
                    p0.1,
                    pn.0,
                    pn.1,
                    seg_len,
                    segment.len(),
                    max_dev,
                    line_tol,
                    kind,
                );
            }
            sections.push(SectionInfo {
                is_line,
                raw: segment,
                smoothed,
            });
        }
    }

    // Pass 1.5: split long curve sections that contain a straight run.
    split_long_curve_sections(
        &mut sections,
        &mut split_points,
        m,
        debug_splits,
        dense_staircase_active,
    );
    num_splits = split_points.len();

    // Pass 2: emit path elements.
    let mut path = BezPath::new();
    let first = v[split_points[0]];
    path.move_to(Point::new(first.0, first.1));

    for si in 0..num_splits {
        let end_idx = split_points[(si + 1) % num_splits];

        if sections[si].is_line {
            let p = v[end_idx];
            path.line_to(Point::new(p.0, p.1));
        } else {
            let start_tangent = extrema_axis_tangent(v, &split_points, si, &corner_set);
            let end_tangent =
                extrema_axis_tangent(v, &split_points, (si + 1) % num_splits, &corner_set);
            let visible_oversnap_allowed =
                visible_oversnap_allowed_for_section(&sections, &split_points, si, &corner_set);
            let (cubic, section_diagnostics) = fit_validated_cubic_section_with_tangent_candidates(
                &sections[si].smoothed,
                &sections[si].raw,
                0,
                None,
                None,
                start_tangent,
                end_tangent,
                visible_oversnap_allowed,
            );
            diagnostics.merge(section_diagnostics);
            for el in cubic.elements().iter().skip(1) {
                path.push(*el);
            }
        }
    }

    path.push(PathEl::ClosePath);

    if std::env::var("IMG2BEZ_DEBUG_SPLITS").is_ok() {
        let (curves, lines) = count_path_segments(&path);
        let bbox = polygon_bbox(v);
        eprintln!(
            "  Emit        bbox=({:.1},{:.1},{:.1},{:.1}) {} sections -> {} curves + {} lines",
            bbox.0, bbox.1, bbox.2, bbox.3, num_splits, curves, lines
        );
    }

    // Snap nearly-H/V lines to exact H/V, and merge consecutive
    // collinear lines into single lines.
    snap_and_merge_lines(&mut path);
    validate_or_repair_final_outline_divergence(&mut path, v, &mut diagnostics);
    straighten_source_backed_curve_segments(&mut path, v);

    (path, diagnostics)
}

// ── Split point computation ──────────────────────────────

/// Remove moderate-alpha corners that have short sections on BOTH sides.
///
/// With a low alphamax (e.g. 0.80) staircase polygon artifacts in smooth
/// curve regions produce clusters of corners, each with alpha just above
/// alphamax but below TRUE corner level (FALSE_CORNER_GENUINE_ALPHA = 1.0).
/// These fragment smooth arcs into tiny consecutive LINE sections.
///
/// A corner is removed if its alpha ∈ [alphamax, FALSE_CORNER_GENUINE_ALPHA)
/// and both its flanking section chords are < FALSE_CORNER_MAX_FLANK px.
/// The loop repeats until stable so cascading clusters collapse fully.
fn filter_false_corners(
    split_points: &[usize],
    v: &[(f64, f64)],
    alphas: &[f64],
    alphamax: f64,
) -> Vec<usize> {
    let mut pts = split_points.to_vec();
    loop {
        if pts.len() < 3 {
            break;
        }
        let mut removed = false;
        let mut i = 0;
        while i < pts.len() {
            let sp = pts[i];
            let alpha = alphas.get(sp).copied().unwrap_or(0.0);
            // Only candidates: moderate corners (not extrema/transitions which
            // have low alpha, and not genuine hard corners which have alpha≥1.0).
            if alpha < alphamax || alpha >= FALSE_CORNER_GENUINE_ALPHA {
                i += 1;
                continue;
            }
            let n = pts.len();
            let prev = pts[(i + n - 1) % n];
            let next = pts[(i + 1) % n];
            let chord_before = {
                let dx = v[sp].0 - v[prev].0;
                let dy = v[sp].1 - v[prev].1;
                (dx * dx + dy * dy).sqrt()
            };
            let chord_after = {
                let dx = v[next].0 - v[sp].0;
                let dy = v[next].1 - v[sp].1;
                (dx * dx + dy * dy).sqrt()
            };
            if chord_before < FALSE_CORNER_MAX_FLANK && chord_after < FALSE_CORNER_MAX_FLANK {
                pts.remove(i);
                removed = true;
                // Don't increment — the element at position i is now the next one.
            } else {
                i += 1;
            }
        }
        if !removed {
            break;
        }
    }
    pts
}

/// Remove remaining soft staircase splits on obviously low-resolution contours.
///
/// This is deliberately narrower than `filter_false_corners`: it only activates
/// when the raw polygon is dominated by corner candidates and the first filter
/// still left an over-dense split list. It then drops moderate-alpha split
/// points where the neighboring split chords form a soft continuation, not a
/// real right angle. Hard corners remain protected by alpha.
fn filter_dense_staircase_corners(
    split_points: &[usize],
    v: &[(f64, f64)],
    alphas: &[f64],
    alphamax: f64,
    raw_corner_count: usize,
    total_vertices: usize,
) -> (Vec<usize>, usize) {
    if total_vertices < DENSE_STAIRCASE_MIN_VERTICES
        || split_points.len() < DENSE_STAIRCASE_MIN_SPLITS
        || raw_corner_count as f64 / (total_vertices as f64) < DENSE_STAIRCASE_MIN_CORNER_RATIO
    {
        return (split_points.to_vec(), 0);
    }

    let mut pts = split_points.to_vec();
    let mut removed_count = 0;
    loop {
        if pts.len() < 3 {
            break;
        }

        let mut removed = false;
        let mut i = 0;
        while i < pts.len() {
            let sp = pts[i];
            let alpha = alphas.get(sp).copied().unwrap_or(0.0);
            if alpha < alphamax || alpha >= DENSE_STAIRCASE_GENUINE_ALPHA {
                i += 1;
                continue;
            }

            let n = pts.len();
            let prev = pts[(i + n - 1) % n];
            let next = pts[(i + 1) % n];
            let chord_before = tuple_distance(v[prev], v[sp]);
            let chord_after = tuple_distance(v[sp], v[next]);
            let merged_chord = tuple_distance(v[prev], v[next]);
            if chord_before > DENSE_STAIRCASE_MAX_FLANK
                || chord_after > DENSE_STAIRCASE_MAX_FLANK
                || merged_chord > DENSE_STAIRCASE_MAX_MERGED_CHORD
                || !is_soft_turn(v[prev], v[sp], v[next])
            {
                i += 1;
                continue;
            }

            pts.remove(i);
            removed = true;
            removed_count += 1;
        }

        if !removed {
            break;
        }
    }

    (pts, removed_count)
}

fn is_soft_turn(prev: (f64, f64), current: (f64, f64), next: (f64, f64)) -> bool {
    let ux = current.0 - prev.0;
    let uy = current.1 - prev.1;
    let vx = next.0 - current.0;
    let vy = next.1 - current.1;
    let u_len = (ux * ux + uy * uy).sqrt();
    let v_len = (vx * vx + vy * vy).sqrt();
    if u_len < 1e-9 || v_len < 1e-9 {
        return false;
    }
    let dot = (ux * vx + uy * vy) / (u_len * v_len);
    dot >= DENSE_STAIRCASE_MIN_SOFT_TURN_DOT
}

#[inline]
fn tuple_distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt()
}

fn visible_oversnap_allowed_for_section(
    sections: &[SectionInfo],
    split_points: &[usize],
    si: usize,
    corner_set: &HashSet<usize>,
) -> bool {
    if sections.is_empty() || split_points.is_empty() {
        return false;
    }

    let len = sections.len();
    let start_idx = split_points[si];
    let end_idx = split_points[(si + 1) % split_points.len()];
    corner_set.contains(&start_idx)
        || corner_set.contains(&end_idx)
        || sections[(si + len - 1) % len].is_line
        || sections[(si + 1) % len].is_line
}

fn section_is_curved_for_extrema(
    vertices: &[(f64, f64)],
    start: usize,
    end: usize,
    total: usize,
    params: &CurveParams,
) -> bool {
    let segment = extract_cyclic(vertices, start, end, total);
    if segment.len() <= 2 {
        return false;
    }
    let smoothed = laplacian_smooth(&segment, params.smooth_iterations, false);
    let dev = collinear_deviation(&smoothed);
    let s0 = smoothed[0];
    let sn = smoothed[smoothed.len() - 1];
    let slen = ((sn.0 - s0.0).powi(2) + (sn.1 - s0.1).powi(2)).sqrt();
    let tol = (slen * 0.02).max(3.0);
    dev > tol
}

/// Compute final split points from base splits (corners + transitions).
///
/// If no base splits exist, uses global contour extrema.
/// Otherwise, finds per-segment extrema in curved sections
/// and removes short sections between corners.
fn build_split_points(
    v: &[(f64, f64)],
    base_splits: &[usize],
    corner_set: &HashSet<usize>,
    params: &CurveParams,
    m: usize,
) -> Vec<usize> {
    if base_splits.is_empty() {
        return find_contour_extrema(v);
    }

    // Per-segment: find extrema only in curved sections.
    let mut pts = base_splits.to_vec();
    let mut extrema_set: HashSet<usize> = HashSet::new();
    let ns = base_splits.len();
    for si in 0..ns {
        let start = base_splits[si];
        let end = base_splits[(si + 1) % ns];
        if section_is_curved_for_extrema(v, start, end, m, params) {
            let seg_ext = find_segment_extrema(v, start, end, m);
            for &e in &seg_ext {
                extrema_set.insert(e);
            }
            pts.extend(seg_ext);
        }
    }
    pts.sort_unstable();
    pts.dedup();

    // Re-run local extrema detection on the newly-created sections. This
    // catches the common type-design case where a top/bottom split must land
    // before a side extrema becomes visible relative to the section endpoints.
    for _ in 0..EXTREMA_REFINEMENT_PASSES {
        let pts_snapshot = pts.clone();
        let mut added = Vec::new();
        for si in 0..pts_snapshot.len() {
            let start = pts_snapshot[si];
            let end = pts_snapshot[(si + 1) % pts_snapshot.len()];
            if !section_is_curved_for_extrema(v, start, end, m, params) {
                continue;
            }
            for e in find_segment_extrema(v, start, end, m) {
                if !extrema_set.contains(&e) && !corner_set.contains(&e) {
                    added.push(e);
                }
            }
        }
        if added.is_empty() {
            break;
        }
        extrema_set.extend(added.iter().copied());
        pts.extend(added);
        pts.sort_unstable();
        pts.dedup();
    }

    // For long curved sections that received no bounding-box extrema,
    // add the maximum-deviation vertex as a split point. This prevents
    // a single cubic from being forced to represent a large S-curve or
    // other complex shape that inherently needs multiple segments.
    let pts_snap = pts.clone();
    let ns2 = pts_snap.len();
    let mut long_curve_splits: Vec<usize> = Vec::new();
    for si in 0..ns2 {
        let start = pts_snap[si];
        let end = pts_snap[(si + 1) % ns2];
        let segment = extract_cyclic(v, start, end, m);
        let n = segment.len();
        if n < 4 {
            continue;
        }
        let p0 = segment[0];
        let pn = segment[n - 1];
        let chord = ((pn.0 - p0.0).powi(2) + (pn.1 - p0.1).powi(2)).sqrt();
        if chord < LONG_CURVE_SPLIT_CHORD {
            continue;
        }
        // Skip if this section already has an extremum (already well-split).
        let has_extremum = (1..n - 1).any(|k| {
            let idx = (start + k) % m;
            extrema_set.contains(&idx)
        });
        if has_extremum {
            continue;
        }
        // Find the polygon vertex farthest from the chord line.
        let dx = pn.0 - p0.0;
        let dy = pn.1 - p0.1;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-9 {
            continue;
        }
        let mut best_idx = 0usize;
        let mut best_dev = 0.0_f64;
        for (k, &(sx, sy)) in segment.iter().enumerate().take(n - 1).skip(1) {
            let ex = sx - p0.0;
            let ey = sy - p0.1;
            let dev = (ex * dy - ey * dx).abs() / len;
            if dev > best_dev {
                best_dev = dev;
                best_idx = k;
            }
        }
        // Only split if this is an S-curve (curvature changes sign).
        // For a simple arc, all vertices deviate from the chord in the
        // same direction — splitting would add an unwanted kink.
        if best_dev > 5.0 {
            let signed_devs: Vec<f64> = (1..n - 1)
                .map(|k| {
                    let ex = segment[k].0 - p0.0;
                    let ey = segment[k].1 - p0.1;
                    (ex * dy - ey * dx) / len
                })
                .collect();
            let has_pos = signed_devs.iter().any(|&d| d > 1.0);
            let has_neg = signed_devs.iter().any(|&d| d < -1.0);
            if has_pos && has_neg {
                long_curve_splits.push((start + best_idx) % m);
            }
        }
    }
    if !long_curve_splits.is_empty() {
        pts.extend(long_curve_splits.iter().copied());
        extrema_set.extend(long_curve_splits);
        pts.sort_unstable();
        pts.dedup();
    }

    // Remove transitions that create very short sections.
    // When a curvature transition fires close to a corner,
    // the tiny section between them adds an unnecessary
    // on-curve point. Only transitions (not corners or
    // extrema) can be removed.
    let keep_set: HashSet<usize> = corner_set
        .iter()
        .copied()
        .chain(extrema_set.iter().copied())
        .collect();
    loop {
        let ns = pts.len();
        if ns < 3 {
            break;
        }
        let mut to_remove = None;
        for si in 0..ns {
            let start = pts[si];
            let end = pts[(si + 1) % ns];
            let dist = ((v[end].0 - v[start].0).powi(2) + (v[end].1 - v[start].1).powi(2)).sqrt();
            if dist < MIN_SECTION_CHORD {
                if !keep_set.contains(&end) {
                    to_remove = Some((si + 1) % ns);
                    break;
                } else if !keep_set.contains(&start) {
                    to_remove = Some(si);
                    break;
                }
            }
        }
        match to_remove {
            Some(idx) => {
                pts.remove(idx);
            }
            None => break,
        }
    }

    pts
}

fn extrema_axis_tangent(
    vertices: &[(f64, f64)],
    split_points: &[usize],
    split_pos: usize,
    corner_set: &HashSet<usize>,
) -> Option<Point> {
    if split_points.len() < 3 {
        return None;
    }
    let idx = split_points[split_pos];
    if corner_set.contains(&idx) {
        return None;
    }

    let n = split_points.len();
    let prev = vertices[split_points[(split_pos + n - 1) % n]];
    let current = vertices[idx];
    let next = vertices[split_points[(split_pos + 1) % n]];
    let tolerance = 1.0;
    let x_extreme =
        current.0 < prev.0.min(next.0) - tolerance || current.0 > prev.0.max(next.0) + tolerance;
    let y_extreme =
        current.1 < prev.1.min(next.1) - tolerance || current.1 > prev.1.max(next.1) + tolerance;

    match (x_extreme, y_extreme) {
        (true, false) => {
            let dy = next.1 - prev.1;
            if dy.abs() < 1e-6 {
                None
            } else {
                Some(Point::new(0.0, dy.signum()))
            }
        }
        (false, true) => {
            let dx = next.0 - prev.0;
            if dx.abs() < 1e-6 {
                None
            } else {
                Some(Point::new(dx.signum(), 0.0))
            }
        }
        _ => None,
    }
}

// ── Section classification ────────────────────────────────

/// A contour section between two split points, classified as line or curve.
struct SectionInfo {
    /// Whether this section should be emitted as a straight line.
    is_line: bool,
    /// Raw (unsmoothed) polygon vertices for this section.
    raw: Vec<(f64, f64)>,
    /// Laplacian-smoothed polygon vertices (used for tangent estimation).
    smoothed: Vec<(f64, f64)>,
}

impl SectionInfo {
    /// Take ownership of data, leaving empty vecs behind.
    fn take(&mut self, is_line: bool) -> SectionInfo {
        SectionInfo {
            is_line,
            raw: std::mem::take(&mut self.raw),
            smoothed: std::mem::take(&mut self.smoothed),
        }
    }
}

/// Split long CURVE sections that contain an internal straight run.
///
/// With high alphamax (e.g. 1.0) or after short-section removal, a single
/// huge section may include both straight and curved portions that a single
/// cubic can't represent. This pass finds the longest straight run anywhere
/// in each oversized curve section (prefix, suffix, or internal) and splits
/// it off as a LINE — potentially creating up to 3 sub-sections.
fn split_long_curve_sections(
    sections: &mut Vec<SectionInfo>,
    split_points: &mut Vec<usize>,
    m: usize,
    debug: bool,
    aggressive: bool,
) {
    let mut new_sections: Vec<SectionInfo> = Vec::new();
    let mut new_split_points: Vec<usize> = Vec::new();
    let min_section_chord = if aggressive {
        DENSE_PASS15_MIN_SECTION_CHORD
    } else {
        PASS15_MIN_SECTION_CHORD
    };
    let min_straight_chord = if aggressive {
        DENSE_PASS15_MIN_STRAIGHT_CHORD
    } else {
        PASS15_MIN_STRAIGHT_CHORD
    };
    let straight_tolerance = if aggressive {
        DENSE_PASS15_STRAIGHT_TOLERANCE
    } else {
        PASS15_STRAIGHT_TOLERANCE
    };
    let short_subsection = if aggressive {
        DENSE_PASS15_SHORT_SUBSECTION
    } else {
        PASS15_SHORT_SUBSECTION
    };

    for si in 0..sections.len() {
        if sections[si].is_line {
            new_split_points.push(split_points[si]);
            new_sections.push(sections[si].take(true));
            continue;
        }

        let sm = &sections[si].smoothed;
        let n = sm.len();
        let p0 = sm[0];
        let pn = sm[n - 1];
        let chord = ((pn.0 - p0.0).powi(2) + (pn.1 - p0.1).powi(2)).sqrt();

        if chord < min_section_chord || n < PASS15_MIN_CURVE_POINTS + 4 {
            new_split_points.push(split_points[si]);
            new_sections.push(sections[si].take(false));
            continue;
        }

        // Find the longest straight run anywhere in the section.
        let mut best_start = 0usize;
        let mut best_end = 0usize;
        let mut best_chord = 0.0_f64;

        for i in 0..n.saturating_sub(2) {
            let mut end = i + 2;
            while end < n && collinear_deviation(&sm[i..=end]) <= straight_tolerance {
                end += 1;
            }
            let actual_end = end - 1;
            if actual_end > i + 1 {
                let c = ((sm[actual_end].0 - sm[i].0).powi(2)
                    + (sm[actual_end].1 - sm[i].1).powi(2))
                .sqrt();
                if c > best_chord {
                    best_chord = c;
                    best_start = i;
                    best_end = actual_end;
                }
            }
        }

        if best_chord < min_straight_chord {
            new_split_points.push(split_points[si]);
            new_sections.push(sections[si].take(false));
            continue;
        }

        // Back off by 1 vertex from each end that borders a curve
        // so the curve fitter has room for a smooth transition.
        let adj_start = if best_start > 0 {
            best_start + 1
        } else {
            best_start
        };
        let adj_end = if best_end < n - 1 {
            best_end - 1
        } else {
            best_end
        };

        // Re-check chord after back-off.
        let adj_chord = ((sm[adj_end].0 - sm[adj_start].0).powi(2)
            + (sm[adj_end].1 - sm[adj_start].1).powi(2))
        .sqrt();
        if adj_chord < min_straight_chord {
            new_split_points.push(split_points[si]);
            new_sections.push(sections[si].take(false));
            continue;
        }

        let poly_start = split_points[si];
        let old_smoothed = std::mem::take(&mut sections[si].smoothed);
        let old_raw = std::mem::take(&mut sections[si].raw);

        if debug {
            eprintln!(
                "  Pass 1.5: Section[{}] straight run at smoothed[{}..{}], chord={:.1}",
                si, adj_start, adj_end, adj_chord
            );
        }

        if adj_start <= 1 {
            // Prefix: LINE then CURVE.
            if n - adj_end >= PASS15_MIN_CURVE_POINTS {
                new_split_points.push(poly_start);
                new_sections.push(SectionInfo {
                    is_line: true,
                    raw: old_raw[0..=adj_end].to_vec(),
                    smoothed: old_smoothed[0..=adj_end].to_vec(),
                });
                new_split_points.push((poly_start + adj_end) % m);
                new_sections.push(SectionInfo {
                    is_line: false,
                    raw: old_raw[adj_end..].to_vec(),
                    smoothed: old_smoothed[adj_end..].to_vec(),
                });
            } else {
                new_split_points.push(poly_start);
                new_sections.push(SectionInfo {
                    is_line: false,
                    raw: old_raw,
                    smoothed: old_smoothed,
                });
            }
        } else if adj_end >= n - 2 {
            // Suffix: CURVE then LINE.
            if adj_start + 1 >= PASS15_MIN_CURVE_POINTS {
                new_split_points.push(poly_start);
                new_sections.push(SectionInfo {
                    is_line: false,
                    raw: old_raw[0..=adj_start].to_vec(),
                    smoothed: old_smoothed[0..=adj_start].to_vec(),
                });
                new_split_points.push((poly_start + adj_start) % m);
                new_sections.push(SectionInfo {
                    is_line: true,
                    raw: old_raw[adj_start..].to_vec(),
                    smoothed: old_smoothed[adj_start..].to_vec(),
                });
            } else {
                new_split_points.push(poly_start);
                new_sections.push(SectionInfo {
                    is_line: false,
                    raw: old_raw,
                    smoothed: old_smoothed,
                });
            }
        } else {
            // Internal: up to 3 sub-sections (LINE/CURVE + LINE + LINE/CURVE).
            // If the first or last portion is very short, emit it as a LINE
            // instead of a CURVE. This avoids awkward short curves at
            // chamfer-to-stem transitions.
            let first_is_short = adj_start < short_subsection;
            let last_is_short = n - adj_end <= short_subsection;
            let first_ok = first_is_short || adj_start + 1 >= PASS15_MIN_CURVE_POINTS;
            let last_ok = last_is_short || n - adj_end >= PASS15_MIN_CURVE_POINTS;
            if first_ok && last_ok {
                new_split_points.push(poly_start);
                new_sections.push(SectionInfo {
                    is_line: first_is_short,
                    raw: old_raw[0..=adj_start].to_vec(),
                    smoothed: old_smoothed[0..=adj_start].to_vec(),
                });
                new_split_points.push((poly_start + adj_start) % m);
                new_sections.push(SectionInfo {
                    is_line: true,
                    raw: old_raw[adj_start..=adj_end].to_vec(),
                    smoothed: old_smoothed[adj_start..=adj_end].to_vec(),
                });
                new_split_points.push((poly_start + adj_end) % m);
                new_sections.push(SectionInfo {
                    is_line: last_is_short,
                    raw: old_raw[adj_end..].to_vec(),
                    smoothed: old_smoothed[adj_end..].to_vec(),
                });
            } else {
                new_split_points.push(poly_start);
                new_sections.push(SectionInfo {
                    is_line: false,
                    raw: old_raw,
                    smoothed: old_smoothed,
                });
            }
        }
    }

    *sections = new_sections;
    *split_points = new_split_points;
}

// ── Curve fitting ────────────────────────────────────────

/// Fit a smooth closed curve (no corners or extrema at all).
fn fit_smooth_closed(vertices: &[(f64, f64)], accuracy: f64) -> BezPath {
    let polyline = points_to_path(vertices, true);
    fit_to_bezpath_opt(
        &SimplifyBezPath::new(polyline.elements().iter().copied()),
        accuracy,
    )
}

/// Fit a single cubic through a segment between two split points.
///
/// Each section (extrema-to-extrema or extrema-to-corner) is a
/// quarter-curve that should always be exactly one cubic Bezier.
/// Handle directions come from the smoothed polygon tangent at each
/// endpoint; handle lengths are optimized to minimize distance to the
/// raw (unsmoothed) polyline.
///
/// `points` — smoothed polygon segment (used for tangent estimation).
/// `raw_points` — raw polygon segment (used for error measurement in
///   the grid search). Because Laplacian smoothing shrinks curves toward
///   the chord, fitting against the raw polygon produces longer handles
///   that better match the source shape's actual curvature.
///
/// Optional tangent overrides (`t0_override`, `t1_override`) constrain
/// the start/end handle direction to match an adjacent line section,
/// ensuring G1 continuity at curve-to-line junctions.
fn fit_single_cubic(
    points: &[(f64, f64)],
    raw_points: &[(f64, f64)],
    t0_override: Option<Point>,
    t1_override: Option<Point>,
    t0_candidate: Option<Point>,
    t1_candidate: Option<Point>,
    visible_oversnap_allowed: bool,
) -> (BezPath, TraceDiagnostics) {
    let n = points.len();
    let p0 = Point::new(points[0].0, points[0].1);
    let p3 = Point::new(points[n - 1].0, points[n - 1].1);

    if n <= 2 {
        let mut path = BezPath::new();
        path.move_to(p0);
        path.line_to(p3);
        return (path, TraceDiagnostics::default());
    }

    // Tangent at start/end: use override from adjacent line if available,
    // otherwise estimate from smoothed polygon points.
    let u0_raw = t0_override.or_else(|| estimate_tangent(points, true));
    let u1_raw = t1_override.or_else(|| estimate_tangent(points, false));

    let (u0_raw, u1_raw) = match (u0_raw, u1_raw) {
        (Some(a), Some(b)) => (a, b),
        _ => {
            let mut path = BezPath::new();
            path.move_to(p0);
            path.line_to(p3);
            return (path, TraceDiagnostics::default());
        }
    };

    // Optimize handle lengths to best fit the raw (unsmoothed)
    // polyline. Grid search over (sa, sb) scale factors, then
    // multi-pass refinement. Minimizes Hausdorff distance.
    let chord = ((p3.x - p0.x).powi(2) + (p3.y - p0.y).powi(2)).sqrt();
    let u0_snap = if t0_override.is_some() {
        u0_raw
    } else {
        snap_tangent_hv(u0_raw)
    };
    let u1_snap = if t1_override.is_some() {
        u1_raw
    } else {
        snap_tangent_hv(u1_raw)
    };
    let min_start_handle = if t0_override.is_some() {
        CONTINUITY_MIN_HANDLE_RATIO
    } else {
        0.05
    };
    let min_end_handle = if t1_override.is_some() {
        CONTINUITY_MIN_HANDLE_RATIO
    } else {
        0.05
    };
    let snapped = fit_cubic_candidate(
        p0,
        u0_snap,
        p3,
        u1_snap,
        chord,
        raw_points,
        min_start_handle,
        min_end_handle,
    );
    let mut best = snapped;
    let mut selected_reason = None;
    let mut rejected_tangent_near_miss = false;
    let mut best_rejected_tangent: Option<CubicCandidate> = None;

    let t0_candidate = if t0_override.is_some() {
        None
    } else {
        t0_candidate
    };
    let t1_candidate = if t1_override.is_some() {
        None
    } else {
        t1_candidate
    };

    for (u0, u1) in tangent_candidates(u0_raw, u0_snap, u1_raw, u1_snap, t0_candidate, t1_candidate)
    {
        let candidate = fit_cubic_candidate(
            p0,
            u0,
            p3,
            u1,
            chord,
            raw_points,
            min_start_handle,
            min_end_handle,
        );
        if std::env::var("IMG2BEZ_DEBUG_FIT_CANDIDATES").is_ok() {
            eprintln!(
                "    candidate u0=({:.3},{:.3}) u1=({:.3},{:.3}) err={:.2} gain={:.2}",
                candidate.u0.x,
                candidate.u0.y,
                candidate.u1.x,
                candidate.u1.y,
                candidate.err,
                snapped.err - candidate.err,
            );
        }
        if candidate.err < best.err {
            if let Some(reason) = diagonal_candidate_reason(
                snapped.err,
                candidate.err,
                chord,
                visible_oversnap_allowed,
            ) {
                if std::env::var("IMG2BEZ_DEBUG_FIT_CANDIDATES").is_ok() {
                    eprintln!(
                        "      accept diagonal {:?} p0=({:.1},{:.1}) p3=({:.1},{:.1}) chord={:.1} snapped_err={:.2} candidate_err={:.2} gain={:.2} visible_allowed={} u0=({:.3},{:.3}) u1=({:.3},{:.3})",
                        reason,
                        p0.x,
                        p0.y,
                        p3.x,
                        p3.y,
                        chord,
                        snapped.err,
                        candidate.err,
                        snapped.err - candidate.err,
                        visible_oversnap_allowed,
                        candidate.u0.x,
                        candidate.u0.y,
                        candidate.u1.x,
                        candidate.u1.y,
                    );
                }
                best = candidate;
                selected_reason = Some(reason);
            } else if diagonal_candidate_near_miss(snapped.err, candidate.err) {
                rejected_tangent_near_miss = true;
                if best_rejected_tangent
                    .map(|best_rejected| candidate.err < best_rejected.err)
                    .unwrap_or(true)
                {
                    best_rejected_tangent = Some(candidate);
                }
            }
        }
    }

    if std::env::var("IMG2BEZ_DEBUG_FIT").is_ok() {
        let h1 = ((best.cp1.x - p0.x).powi(2) + (best.cp1.y - p0.y).powi(2)).sqrt();
        let h2 = ((best.cp2.x - p3.x).powi(2) + (best.cp2.y - p3.y).powi(2)).sqrt();
        let ratio = if h1.min(h2) > 1e-6 {
            h1.max(h2) / h1.min(h2)
        } else {
            0.0
        };
        eprintln!(
            "  fit_single_cubic: p0=({:.1},{:.1}) p3=({:.1},{:.1}) chord={:.1}",
            p0.x, p0.y, p3.x, p3.y, chord
        );
        eprintln!(
            "    u0=({:.3},{:.3}) u1=({:.3},{:.3})",
            best.u0.x, best.u0.y, best.u1.x, best.u1.y
        );
        eprintln!(
            "    raw=({:.3},{:.3})/({:.3},{:.3}) snap=({:.3},{:.3})/({:.3},{:.3})",
            u0_raw.x, u0_raw.y, u1_raw.x, u1_raw.y, u0_snap.x, u0_snap.y, u1_snap.x, u1_snap.y,
        );
        eprintln!(
            "    sa={:.4} sb={:.4} ratio={:.2} err={:.2}",
            best.sa, best.sb, ratio, best.err,
        );
        eprintln!(
            "    h1={:.1} ({:.0}%) h2={:.1} ({:.0}%)",
            h1,
            h1 / chord * 100.0,
            h2,
            h2 / chord * 100.0,
        );
    }

    let mut path = BezPath::new();
    path.move_to(p0);
    path.curve_to(best.cp1, best.cp2, p3);
    let mut diagnostics = TraceDiagnostics::default();
    match selected_reason {
        Some(DiagonalCandidateReason::Strong) => diagnostics.strong_tangent_overrides = 1,
        Some(DiagonalCandidateReason::Clean) => diagnostics.clean_tangent_overrides = 1,
        Some(DiagonalCandidateReason::Visible) => diagnostics.visible_tangent_overrides = 1,
        None => {
            if rejected_tangent_near_miss {
                diagnostics.rejected_tangent_near_misses = 1;
                if std::env::var("IMG2BEZ_DEBUG_FIT_CANDIDATES").is_ok() {
                    if let Some(candidate) = best_rejected_tangent {
                        eprintln!(
                            "      final near-miss rejected p0=({:.1},{:.1}) p3=({:.1},{:.1}) chord={:.1} snapped_err={:.2} candidate_err={:.2} gain={:.2} visible_allowed={} u0=({:.3},{:.3}) u1=({:.3},{:.3})",
                            p0.x,
                            p0.y,
                            p3.x,
                            p3.y,
                            chord,
                            snapped.err,
                            candidate.err,
                            snapped.err - candidate.err,
                            visible_oversnap_allowed,
                            candidate.u0.x,
                            candidate.u0.y,
                            candidate.u1.x,
                            candidate.u1.y,
                        );
                    }
                }
            }
        }
    }
    (path, diagnostics)
}

#[derive(Clone, Copy)]
struct CubicCandidate {
    u0: Point,
    u1: Point,
    cp1: Point,
    cp2: Point,
    sa: f64,
    sb: f64,
    err: f64,
}

#[allow(clippy::too_many_arguments)] // legacy fitting API, kept stable
fn fit_cubic_candidate(
    p0: Point,
    u0: Point,
    p3: Point,
    u1: Point,
    chord: f64,
    raw_points: &[(f64, f64)],
    min_start_handle: f64,
    min_end_handle: f64,
) -> CubicCandidate {
    // Coarse grid: 0.10 to 0.70 in steps of 0.075
    let (mut best_sa, mut best_sb, mut best_err) = grid_search_handles(
        p0,
        u0,
        p3,
        u1,
        chord,
        raw_points,
        min_start_handle.max(0.10),
        0.70,
        min_end_handle.max(0.10),
        0.70,
        0.075,
        0.33_f64.max(min_start_handle),
        0.33_f64.max(min_end_handle),
        f64::MAX,
    );

    // Three-pass refinement: medium, fine, ultra-fine
    for &(step, range) in &[(0.008, 0.05), (0.002, 0.012), (0.0005, 0.003)] {
        (best_sa, best_sb, best_err) = grid_search_handles(
            p0,
            u0,
            p3,
            u1,
            chord,
            raw_points,
            (best_sa - range).max(min_start_handle),
            (best_sa + range).min(0.80),
            (best_sb - range).max(min_end_handle),
            (best_sb + range).min(0.80),
            step,
            best_sa,
            best_sb,
            best_err,
        );
    }

    let a = chord * best_sa;
    let b = chord * best_sb;
    let mut cp1 = Point::new(p0.x + u0.x * a, p0.y + u0.y * a);
    let mut cp2 = Point::new(p3.x - u1.x * b, p3.y - u1.y * b);
    clamp_to_magic_triangle(p0, &mut cp1, &mut cp2, p3);
    let err = cubic_fit_error(p0, cp1, cp2, p3, raw_points);

    CubicCandidate {
        u0,
        u1,
        cp1,
        cp2,
        sa: best_sa,
        sb: best_sb,
        err,
    }
}

fn tangent_candidates(
    u0_raw: Point,
    u0_snap: Point,
    u1_raw: Point,
    u1_snap: Point,
    u0_extra: Option<Point>,
    u1_extra: Option<Point>,
) -> Vec<(Point, Point)> {
    let mut starts = vec![u0_snap];
    push_unique_tangent(&mut starts, u0_raw);
    if let Some(u0_extra) = u0_extra {
        push_unique_tangent(&mut starts, u0_extra);
    }
    let mut ends = vec![u1_snap];
    push_unique_tangent(&mut ends, u1_raw);
    if let Some(u1_extra) = u1_extra {
        push_unique_tangent(&mut ends, u1_extra);
    }

    let mut candidates = Vec::new();
    for &u0 in &starts {
        for &u1 in &ends {
            if same_tangent(u0, u0_snap) && same_tangent(u1, u1_snap) {
                continue;
            }
            candidates.push((u0, u1));
        }
    }
    candidates
}

fn push_unique_tangent(tangents: &mut Vec<Point>, candidate: Point) {
    if !tangents
        .iter()
        .any(|&existing| same_tangent(existing, candidate))
    {
        tangents.push(candidate);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiagonalCandidateReason {
    Strong,
    Clean,
    Visible,
}

fn diagonal_candidate_reason(
    snapped_err: f64,
    candidate_err: f64,
    chord: f64,
    visible_oversnap_allowed: bool,
) -> Option<DiagonalCandidateReason> {
    let strong_gain = snapped_err - candidate_err
        >= DIAGONAL_TANGENT_MIN_GAIN.max(chord * DIAGONAL_TANGENT_REL_GAIN);
    if strong_gain {
        return Some(DiagonalCandidateReason::Strong);
    }

    let clean_gain = chord >= DIAGONAL_TANGENT_CLEAN_MIN_CHORD
        && snapped_err - candidate_err
            >= DIAGONAL_TANGENT_CLEAN_GAIN.max(chord * DIAGONAL_TANGENT_CLEAN_GAIN_REL)
        && candidate_err <= DIAGONAL_TANGENT_CLEAN_MAX_ERR;
    if clean_gain {
        return Some(DiagonalCandidateReason::Clean);
    }

    let visible_oversnap_gain = visible_oversnap_allowed
        && chord >= DIAGONAL_TANGENT_VISIBLE_MIN_CHORD
        && snapped_err >= DIAGONAL_TANGENT_VISIBLE_SNAPPED_ERR
        && snapped_err - candidate_err >= DIAGONAL_TANGENT_VISIBLE_GAIN
        && candidate_err <= DIAGONAL_TANGENT_VISIBLE_MAX_ERR;
    if visible_oversnap_gain {
        return Some(DiagonalCandidateReason::Visible);
    }

    let local_oversnap_gain = !visible_oversnap_allowed
        && (DIAGONAL_TANGENT_LOCAL_MIN_CHORD..=DIAGONAL_TANGENT_LOCAL_MAX_CHORD).contains(&chord)
        && snapped_err >= DIAGONAL_TANGENT_LOCAL_SNAPPED_ERR
        && snapped_err - candidate_err >= DIAGONAL_TANGENT_LOCAL_GAIN
        && candidate_err <= DIAGONAL_TANGENT_LOCAL_MAX_ERR;
    if local_oversnap_gain {
        return Some(DiagonalCandidateReason::Clean);
    }

    None
}

fn diagonal_candidate_near_miss(snapped_err: f64, candidate_err: f64) -> bool {
    snapped_err - candidate_err >= DIAGONAL_TANGENT_NEAR_MISS_GAIN
        && candidate_err <= DIAGONAL_TANGENT_NEAR_MISS_MAX_ERR
}

fn same_tangent(a: Point, b: Point) -> bool {
    (a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6
}

fn cubic_fit_error(p0: Point, p1: Point, p2: Point, p3: Point, raw_points: &[(f64, f64)]) -> f64 {
    symmetric_cubic_deviation(p0, p1, p2, p3, raw_points).0
}

/// Fit a section, then validate the final cubic geometry.
///
/// This catches failures that earlier split-point selection cannot see:
/// the fitted cubic itself may introduce a missing x/y extrema or bow far
/// away from the sampled source outline.
fn fit_validated_cubic_section_with_tangents(
    points: &[(f64, f64)],
    raw_points: &[(f64, f64)],
    depth: usize,
    t0_override: Option<Point>,
    t1_override: Option<Point>,
) -> (BezPath, TraceDiagnostics) {
    fit_validated_cubic_section_with_tangent_candidates(
        points,
        raw_points,
        depth,
        t0_override,
        t1_override,
        None,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)] // legacy fitting API, kept stable
fn fit_validated_cubic_section_with_tangent_candidates(
    points: &[(f64, f64)],
    raw_points: &[(f64, f64)],
    depth: usize,
    t0_override: Option<Point>,
    t1_override: Option<Point>,
    t0_candidate: Option<Point>,
    t1_candidate: Option<Point>,
    visible_oversnap_allowed: bool,
) -> (BezPath, TraceDiagnostics) {
    let (path, mut diagnostics) = fit_single_cubic(
        points,
        raw_points,
        t0_override,
        t1_override,
        t0_candidate,
        t1_candidate,
        visible_oversnap_allowed,
    );
    let Some((p0, p1, p2, p3)) = single_cubic_from_path(&path) else {
        return (path, diagnostics);
    };

    let chord = distance_points(p0, p3);
    if chord < 1e-6 {
        return (path, TraceDiagnostics::default());
    }

    if cubic_should_be_line(p0, p1, p2, p3, raw_points, chord) {
        let mut line_path = BezPath::new();
        line_path.move_to(p0);
        line_path.line_to(p3);
        return (line_path, TraceDiagnostics::default());
    }

    if depth < MAX_VALIDATION_SPLIT_DEPTH
        && raw_points.len() >= 5
        && points.len() == raw_points.len()
    {
        let (max_deviation, split_index) = symmetric_cubic_deviation(p0, p1, p2, p3, raw_points);
        let threshold = DIVERGENCE_ABS_TOLERANCE.max(chord * DIVERGENCE_REL_TOLERANCE);
        if std::env::var("IMG2BEZ_DEBUG_VALIDATE").is_ok() {
            eprintln!(
                "  validate    depth={} chord={:.1} max_dev={:.1} threshold={:.1} split_idx={} points={}",
                depth,
                chord,
                max_deviation,
                threshold,
                split_index,
                raw_points.len(),
            );
        }
        if chord >= DIVERGENCE_MIN_SPLIT_CHORD
            && max_deviation > threshold
            && split_index > 1
            && split_index + 2 < raw_points.len()
        {
            let split_tangent = estimate_split_tangent(points, split_index);
            let (left_path, left_diagnostics) = fit_validated_split_child(
                &points[..=split_index],
                &raw_points[..=split_index],
                depth + 1,
                t0_override,
                split_tangent,
            );
            let (right_path, right_diagnostics) = fit_validated_split_child(
                &points[split_index..],
                &raw_points[split_index..],
                depth + 1,
                split_tangent,
                t1_override,
            );

            let mut diagnostics = TraceDiagnostics {
                high_deviation_splits: 1,
                ..TraceDiagnostics::default()
            };
            diagnostics.merge(left_diagnostics);
            diagnostics.merge(right_diagnostics);
            return (concat_open_paths(&left_path, &right_path), diagnostics);
        }
    }

    let (path, extrema_count) = split_cubic_at_meaningful_extrema(p0, p1, p2, p3, chord);
    diagnostics.missed_extrema_fixed += extrema_count;
    (path, diagnostics)
}

fn fit_validated_split_child(
    points: &[(f64, f64)],
    raw_points: &[(f64, f64)],
    depth: usize,
    t0_override: Option<Point>,
    t1_override: Option<Point>,
) -> (BezPath, TraceDiagnostics) {
    if t0_override.is_none() && t1_override.is_none() && section_should_be_line(points) {
        let first = points[0];
        let last = points[points.len() - 1];
        let mut path = BezPath::new();
        path.move_to(Point::new(first.0, first.1));
        path.line_to(Point::new(last.0, last.1));
        return (path, TraceDiagnostics::default());
    }
    fit_validated_cubic_section_with_tangents(points, raw_points, depth, t0_override, t1_override)
}

fn estimate_split_tangent(points: &[(f64, f64)], split_index: usize) -> Option<Point> {
    if split_index == 0 || split_index + 1 >= points.len() {
        return None;
    }
    let before = points[split_index - 1];
    let after = points[split_index + 1];
    let dx = after.0 - before.0;
    let dy = after.1 - before.1;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-10 {
        None
    } else {
        Some(Point::new(dx / len, dy / len))
    }
}

fn section_should_be_line(points: &[(f64, f64)]) -> bool {
    if points.len() <= 2 {
        return true;
    }
    let p0 = points[0];
    let pn = points[points.len() - 1];
    let chord = ((pn.0 - p0.0).powi(2) + (pn.1 - p0.1).powi(2)).sqrt();
    let tolerance = if chord < SHORT_SECTION_THRESHOLD {
        (chord * SHORT_SECTION_TOLERANCE).max(2.0)
    } else {
        (chord * 0.04).max(2.0)
    };
    collinear_deviation(points) <= tolerance
}

fn cubic_should_be_line(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    raw_points: &[(f64, f64)],
    chord: f64,
) -> bool {
    if raw_points.len() <= 2 {
        return true;
    }
    let control_tolerance = (chord * 0.015).max(2.0);
    let raw_tolerance = (chord * 0.025).max(3.0);
    point_line_dist(p1, p0, p3) <= control_tolerance
        && point_line_dist(p2, p0, p3) <= control_tolerance
        && collinear_deviation(raw_points) <= raw_tolerance
}

fn single_cubic_from_path(path: &BezPath) -> Option<(Point, Point, Point, Point)> {
    let elements = path.elements();
    match elements {
        [PathEl::MoveTo(p0), PathEl::CurveTo(p1, p2, p3)] => Some((*p0, *p1, *p2, *p3)),
        _ => None,
    }
}

fn concat_open_paths(left: &BezPath, right: &BezPath) -> BezPath {
    let mut path = BezPath::new();
    for el in left.elements() {
        path.push(*el);
    }
    for el in right.elements().iter().skip(1) {
        path.push(*el);
    }
    path
}

fn split_cubic_at_meaningful_extrema(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    chord: f64,
) -> (BezPath, usize) {
    let mut roots = cubic_extrema_roots(p0.x, p1.x, p2.x, p3.x)
        .into_iter()
        .filter(|&t| meaningful_extrema(p0.x, p3.x, cubic_point(p0, p1, p2, p3, t).x, chord))
        .collect::<Vec<_>>();
    roots.extend(
        cubic_extrema_roots(p0.y, p1.y, p2.y, p3.y)
            .into_iter()
            .filter(|&t| meaningful_extrema(p0.y, p3.y, cubic_point(p0, p1, p2, p3, t).y, chord)),
    );
    roots.sort_by(f64::total_cmp);
    roots.dedup_by(|a, b| (*a - *b).abs() < 0.02);

    if roots.is_empty() {
        let mut path = BezPath::new();
        path.move_to(p0);
        path.curve_to(p1, p2, p3);
        return (path, 0);
    }

    let mut segments = Vec::with_capacity(roots.len() + 1);
    let mut current = (p0, p1, p2, p3);
    let mut previous_t = 0.0;
    for root in roots {
        let local_t = ((root - previous_t) / (1.0 - previous_t)).clamp(0.0, 1.0);
        let (left, right) = split_cubic_segment(current, local_t);
        segments.push(left);
        current = right;
        previous_t = root;
    }
    segments.push(current);

    let path = path_from_cubic_segments(&segments);
    (path, segments.len() - 1)
}

fn cubic_extrema_roots(p0: f64, p1: f64, p2: f64, p3: f64) -> Vec<f64> {
    let a = -p0 + 3.0 * p1 - 3.0 * p2 + p3;
    let b = 2.0 * (p0 - 2.0 * p1 + p2);
    let c = p1 - p0;
    quadratic_roots(a, b, c)
        .into_iter()
        .filter(|&t| (EXTREMA_MIN_T..=EXTREMA_MAX_T).contains(&t))
        .collect()
}

fn quadratic_roots(a: f64, b: f64, c: f64) -> Vec<f64> {
    if a.abs() < 1e-12 {
        if b.abs() < 1e-12 {
            return Vec::new();
        }
        return vec![-c / b];
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return Vec::new();
    }
    if disc.abs() < 1e-12 {
        return vec![-b / (2.0 * a)];
    }
    let sqrt_disc = disc.sqrt();
    vec![(-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)]
}

fn meaningful_extrema(start: f64, end: f64, value: f64, chord: f64) -> bool {
    let prominence = if value < start.min(end) {
        start.min(end) - value
    } else if value > start.max(end) {
        value - start.max(end)
    } else {
        0.0
    };
    prominence >= EXTREMA_PROMINENCE_ABS.max(chord * EXTREMA_PROMINENCE_REL)
}

/// Control points of a single cubic segment.
type CubicSegment = (Point, Point, Point, Point);

fn split_cubic_segment(segment: CubicSegment, t: f64) -> (CubicSegment, CubicSegment) {
    let (p0, p1, p2, p3) = segment;
    let p01 = lerp_point(p0, p1, t);
    let p12 = lerp_point(p1, p2, t);
    let p23 = lerp_point(p2, p3, t);
    let p012 = lerp_point(p01, p12, t);
    let p123 = lerp_point(p12, p23, t);
    let p0123 = lerp_point(p012, p123, t);
    ((p0, p01, p012, p0123), (p0123, p123, p23, p3))
}

fn path_from_cubic_segments(segments: &[(Point, Point, Point, Point)]) -> BezPath {
    let mut path = BezPath::new();
    if let Some((p0, _, _, _)) = segments.first() {
        path.move_to(*p0);
    }
    for &(_, p1, p2, p3) in segments {
        path.curve_to(p1, p2, p3);
    }
    path
}

fn symmetric_cubic_deviation(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    polyline: &[(f64, f64)],
) -> (f64, usize) {
    let n = polyline.len();
    if n <= 2 {
        return (0.0, 1);
    }

    let samples = cubic_samples(p0, p1, p2, p3);
    let mut max_raw_to_curve = 0.0_f64;
    let mut raw_split_index = 1usize;
    for (idx, &(px, py)) in polyline[1..n - 1].iter().enumerate() {
        let p = Point::new(px, py);
        let d = samples
            .iter()
            .map(|&sample| distance_points(p, sample))
            .fold(f64::MAX, f64::min);
        if d > max_raw_to_curve {
            max_raw_to_curve = d;
            raw_split_index = idx + 1;
        }
    }

    let mut max_curve_to_raw = 0.0_f64;
    let mut curve_split_index = raw_split_index;
    for &sample in &samples[1..samples.len() - 1] {
        let (d, segment_index) = distance_to_polyline(sample, polyline);
        if d > max_curve_to_raw {
            max_curve_to_raw = d;
            curve_split_index = (segment_index + 1).clamp(1, n - 2);
        }
    }

    if max_curve_to_raw > max_raw_to_curve {
        (max_curve_to_raw, curve_split_index)
    } else {
        (max_raw_to_curve, raw_split_index)
    }
}

fn cubic_samples(p0: Point, p1: Point, p2: Point, p3: Point) -> Vec<Point> {
    (0..=CURVE_DEVIATION_SAMPLES)
        .map(|i| {
            let t = i as f64 / CURVE_DEVIATION_SAMPLES as f64;
            cubic_point(p0, p1, p2, p3, t)
        })
        .collect()
}

fn cubic_point(p0: Point, p1: Point, p2: Point, p3: Point, t: f64) -> Point {
    let mt = 1.0 - t;
    Point::new(
        mt * mt * mt * p0.x + 3.0 * mt * mt * t * p1.x + 3.0 * mt * t * t * p2.x + t * t * t * p3.x,
        mt * mt * mt * p0.y + 3.0 * mt * mt * t * p1.y + 3.0 * mt * t * t * p2.y + t * t * t * p3.y,
    )
}

fn distance_to_polyline(p: Point, polyline: &[(f64, f64)]) -> (f64, usize) {
    let mut best_distance = f64::MAX;
    let mut best_segment = 0usize;
    for (idx, segment) in polyline.windows(2).enumerate() {
        let a = Point::new(segment[0].0, segment[0].1);
        let b = Point::new(segment[1].0, segment[1].1);
        let distance = distance_point_to_segment(p, a, b);
        if distance < best_distance {
            best_distance = distance;
            best_segment = idx;
        }
    }
    (best_distance, best_segment)
}

fn distance_point_to_segment(p: Point, a: Point, b: Point) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-12 {
        return distance_points(p, a);
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq).clamp(0.0, 1.0);
    let q = Point::new(a.x + dx * t, a.y + dy * t);
    distance_points(p, q)
}

fn lerp_point(a: Point, b: Point, t: f64) -> Point {
    Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

fn distance_points(a: Point, b: Point) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

fn count_path_segments(path: &BezPath) -> (usize, usize) {
    let mut curves = 0;
    let mut lines = 0;
    for el in path.elements() {
        match el {
            PathEl::CurveTo(..) => curves += 1,
            PathEl::LineTo(_) => lines += 1,
            _ => {}
        }
    }
    (curves, lines)
}

fn validate_or_repair_final_outline_divergence(
    path: &mut BezPath,
    source: &[(f64, f64)],
    diagnostics: &mut TraceDiagnostics,
) {
    if source.len() < 3 {
        return;
    }

    let final_deviation = symmetric_path_deviation(path, source);
    let threshold = FINAL_DIVERGENCE_ABS_TOLERANCE
        .max(polygon_bbox_diagonal(source) * FINAL_DIVERGENCE_REL_TOLERANCE);

    if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
        eprintln!(
            "  final-validate dev={:.1} threshold={:.1} source_points={}",
            final_deviation,
            threshold,
            source.len(),
        );
    }

    if final_deviation > threshold {
        diagnostics.final_outline_divergences += 1;
        if source_polygon_is_rectilinear(source) {
            *path = source_polygon_line_path(source);
            diagnostics.final_outline_repairs += 1;
            if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
                eprintln!("  final-repair rectilinear source polygon fallback");
            }
        } else if let Some(repair) =
            local_segment_source_fallback(path, source, final_deviation, threshold)
        {
            if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
                let repaired_deviation = symmetric_path_deviation(&repair, source);
                eprintln!(
                    "  final-repair local segment dev={:.1} oncurves={}",
                    repaired_deviation,
                    count_path_oncurves(&repair),
                );
            }
            *path = repair;
            curveify_smooth_line_chains(path);
            diagnostics.final_outline_repairs += 1;
        } else if let Some(repair) =
            bounded_simplified_source_fallback(path, source, final_deviation, threshold)
        {
            if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
                let repaired_deviation = symmetric_path_deviation(&repair, source);
                eprintln!(
                    "  final-repair source fallback dev={:.1} oncurves={}",
                    repaired_deviation,
                    count_path_oncurves(&repair),
                );
            }
            *path = repair;
            curveify_smooth_line_chains(path);
            diagnostics.final_outline_repairs += 1;
        }
        straighten_nearly_linear_curve_segments(path);
    }
}

fn straighten_source_backed_curve_segments(path: &mut BezPath, source: &[(f64, f64)]) -> usize {
    if source.len() < 3 {
        return 0;
    }

    let mut out = BezPath::new();
    let mut contour_start = None;
    let mut cursor = None;
    let mut repaired = 0usize;

    for &element in path.elements() {
        match element {
            PathEl::MoveTo(point) => {
                out.move_to(point);
                contour_start = Some(point);
                cursor = Some(point);
            }
            PathEl::LineTo(point) => {
                out.line_to(point);
                cursor = Some(point);
            }
            PathEl::CurveTo(control1, control2, point) => {
                if let Some(start) = cursor {
                    if source_backed_curve_should_be_line(start, control1, control2, point, source)
                    {
                        out.line_to(point);
                        repaired += 1;
                    } else {
                        out.curve_to(control1, control2, point);
                    }
                } else {
                    out.curve_to(control1, control2, point);
                }
                cursor = Some(point);
            }
            PathEl::QuadTo(control, point) => {
                out.quad_to(control, point);
                cursor = Some(point);
            }
            PathEl::ClosePath => {
                out.push(PathEl::ClosePath);
                cursor = contour_start;
            }
        }
    }

    if repaired > 0 {
        snap_and_merge_lines(&mut out);
        *path = out;
        if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
            eprintln!("  final-repair source-backed lines={}", repaired);
        }
    }

    repaired
}

fn source_backed_curve_should_be_line(
    start: Point,
    control1: Point,
    control2: Point,
    end: Point,
    source: &[(f64, f64)],
) -> bool {
    let chord = distance_points(start, end);
    if chord < SOURCE_BACKED_LINE_MIN_CHORD {
        return false;
    }

    let start_idx = nearest_source_index(start, source);
    let end_idx = nearest_source_index(end, source);
    if start_idx == end_idx {
        return false;
    }

    let tolerance = source_backed_line_tolerance(chord);
    for mut span in candidate_source_spans(source, start_idx, end_idx) {
        if span.len() < 3 {
            continue;
        }
        span[0] = (start.x, start.y);
        let last = span.len() - 1;
        span[last] = (end.x, end.y);

        if collinear_deviation(&span) > tolerance {
            continue;
        }

        let line_segment = PathSegment {
            start,
            end,
            element: PathEl::LineTo(end),
        };
        let line_deviation = segment_to_source_span_deviation(&line_segment, &span);
        if line_deviation <= tolerance * 1.25 {
            return true;
        }

        let control_deviation =
            point_line_dist(control1, start, end).max(point_line_dist(control2, start, end));
        if line_deviation <= tolerance * 1.8 && control_deviation <= tolerance * 1.8 {
            return true;
        }
    }

    false
}

fn source_backed_line_tolerance(chord: f64) -> f64 {
    (chord * SOURCE_BACKED_LINE_REL_TOLERANCE).max(SOURCE_BACKED_LINE_ABS_TOLERANCE)
}

fn straighten_nearly_linear_curve_segments(path: &mut BezPath) -> usize {
    let mut out = BezPath::new();
    let mut contour_start = None;
    let mut cursor = None;
    let mut repaired = 0usize;

    for &element in path.elements() {
        match element {
            PathEl::MoveTo(point) => {
                out.move_to(point);
                contour_start = Some(point);
                cursor = Some(point);
            }
            PathEl::LineTo(point) => {
                out.line_to(point);
                cursor = Some(point);
            }
            PathEl::CurveTo(control1, control2, point) => {
                if let Some(start) = cursor {
                    if nearly_linear_cubic_should_be_line(start, control1, control2, point) {
                        out.line_to(point);
                        repaired += 1;
                    } else {
                        out.curve_to(control1, control2, point);
                    }
                } else {
                    out.curve_to(control1, control2, point);
                }
                cursor = Some(point);
            }
            PathEl::QuadTo(control, point) => {
                out.quad_to(control, point);
                cursor = Some(point);
            }
            PathEl::ClosePath => {
                out.push(PathEl::ClosePath);
                cursor = contour_start;
            }
        }
    }

    if repaired > 0 {
        snap_and_merge_lines(&mut out);
        *path = out;
        if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
            eprintln!("  final-repair near-linear curves={}", repaired);
        }
    }

    repaired
}

fn curveify_smooth_line_chains(path: &mut BezPath) -> usize {
    let mut out = BezPath::new();
    let mut contour_start = None;
    let mut cursor = None;
    let mut line_chain: Vec<Point> = Vec::new();
    let mut repaired = 0usize;

    for &element in path.elements() {
        match element {
            PathEl::MoveTo(point) => {
                repaired += flush_curveified_line_chain(&mut out, &mut line_chain);
                out.move_to(point);
                contour_start = Some(point);
                cursor = Some(point);
            }
            PathEl::LineTo(point) => {
                if line_chain.is_empty() {
                    if let Some(start) = cursor {
                        line_chain.push(start);
                    }
                }
                line_chain.push(point);
                cursor = Some(point);
            }
            PathEl::CurveTo(control1, control2, point) => {
                repaired += flush_curveified_line_chain(&mut out, &mut line_chain);
                out.curve_to(control1, control2, point);
                cursor = Some(point);
            }
            PathEl::QuadTo(control, point) => {
                repaired += flush_curveified_line_chain(&mut out, &mut line_chain);
                out.quad_to(control, point);
                cursor = Some(point);
            }
            PathEl::ClosePath => {
                repaired += flush_curveified_line_chain(&mut out, &mut line_chain);
                out.push(PathEl::ClosePath);
                cursor = contour_start;
            }
        }
    }

    repaired += flush_curveified_line_chain(&mut out, &mut line_chain);

    if repaired > 0 {
        snap_and_merge_lines(&mut out);
        *path = out;
        if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
            eprintln!("  final-repair curveified line chains={}", repaired);
        }
    }

    repaired
}

fn flush_curveified_line_chain(out: &mut BezPath, line_chain: &mut Vec<Point>) -> usize {
    if line_chain.len() < 2 {
        line_chain.clear();
        return 0;
    }

    let mut repaired = 0usize;
    let mut start = 0usize;
    for i in 1..line_chain.len().saturating_sub(1) {
        if line_chain_turn_is_sharp(line_chain[i - 1], line_chain[i], line_chain[i + 1]) {
            repaired += append_curveified_line_subchain(out, &line_chain[start..=i]);
            start = i;
        }
    }
    repaired += append_curveified_line_subchain(out, &line_chain[start..]);

    line_chain.clear();
    repaired
}

fn append_curveified_line_subchain(out: &mut BezPath, points: &[Point]) -> usize {
    if points.len() < 2 {
        return 0;
    }

    if line_chain_should_be_curve(points) {
        let raw: Vec<(f64, f64)> = points.iter().map(|point| (point.x, point.y)).collect();
        let fit_points = laplacian_smooth(&raw, FINAL_REPAIR_SMOOTH_ITERATIONS, false);
        let (section_path, _) =
            fit_validated_cubic_section_with_tangents(&fit_points, &raw, 0, None, None);
        let (curves, _) = count_path_segments(&section_path);
        let deviation = open_path_deviation_to_points(&section_path, points);
        let chord = distance_points(points[0], *points.last().unwrap());
        let max_deviation = (chord * 0.07).max(6.0);
        if curves > 0 && deviation <= max_deviation {
            append_open_path(out, &section_path);
            1
        } else {
            append_line_chain(out, points);
            0
        }
    } else {
        append_line_chain(out, points);
        0
    }
}

fn append_line_chain(out: &mut BezPath, line_chain: &[Point]) {
    for point in line_chain.iter().skip(1) {
        out.line_to(*point);
    }
}

fn line_chain_should_be_curve(points: &[Point]) -> bool {
    if points.len() < CURVEIFY_LINE_CHAIN_MIN_SEGMENTS + 1 {
        return false;
    }

    let chord = distance_points(points[0], *points.last().unwrap());
    if chord < CURVEIFY_LINE_CHAIN_MIN_CHORD {
        return false;
    }

    let raw: Vec<(f64, f64)> = points.iter().map(|point| (point.x, point.y)).collect();
    let deviation = collinear_deviation(&raw);
    if deviation < CURVEIFY_LINE_CHAIN_MIN_DEVIATION.max(chord * 0.035) {
        return false;
    }

    let mut measured = 0usize;
    let mut rectilinear = 0usize;
    for segment in points.windows(2) {
        let dx = (segment[1].x - segment[0].x).abs();
        let dy = (segment[1].y - segment[0].y).abs();
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-9 {
            continue;
        }
        measured += 1;
        if dx.min(dy) <= 2.0_f64.max(len * 0.08) {
            rectilinear += 1;
        }
    }
    if measured == 0
        || rectilinear as f64 / measured as f64 >= CURVEIFY_LINE_CHAIN_MAX_RECTILINEAR_RATIO
    {
        return false;
    }

    for triple in points.windows(3) {
        let a = triple[0];
        let b = triple[1];
        let c = triple[2];
        let ux = b.x - a.x;
        let uy = b.y - a.y;
        let vx = c.x - b.x;
        let vy = c.y - b.y;
        let u_len = (ux * ux + uy * uy).sqrt();
        let v_len = (vx * vx + vy * vy).sqrt();
        if u_len < 1e-9 || v_len < 1e-9 {
            continue;
        }
        let dot = (ux * vx + uy * vy) / (u_len * v_len);
        if dot < CURVEIFY_LINE_CHAIN_MIN_TURN_DOT {
            return false;
        }
    }

    true
}

fn line_chain_turn_is_sharp(a: Point, b: Point, c: Point) -> bool {
    line_chain_turn_dot(a, b, c).is_some_and(|dot| dot < CURVEIFY_LINE_CHAIN_MIN_TURN_DOT)
}

fn line_chain_turn_dot(a: Point, b: Point, c: Point) -> Option<f64> {
    let ux = b.x - a.x;
    let uy = b.y - a.y;
    let vx = c.x - b.x;
    let vy = c.y - b.y;
    let u_len = (ux * ux + uy * uy).sqrt();
    let v_len = (vx * vx + vy * vy).sqrt();
    if u_len < 1e-9 || v_len < 1e-9 {
        return None;
    }
    Some((ux * vx + uy * vy) / (u_len * v_len))
}

fn open_path_deviation_to_points(path: &BezPath, points: &[Point]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }

    let raw: Vec<(f64, f64)> = points.iter().map(|point| (point.x, point.y)).collect();
    let mut path_samples = Vec::new();
    for segment in path_segments(path) {
        let mut samples = sample_path_segment(&segment);
        if !path_samples.is_empty() && !samples.is_empty() {
            samples.remove(0);
        }
        path_samples.extend(samples);
    }

    if path_samples.len() < 2 {
        return f64::MAX;
    }

    let mut max_points_to_path = 0.0_f64;
    for point in points {
        max_points_to_path =
            max_points_to_path.max(distance_to_open_point_polyline(*point, &path_samples));
    }

    let mut max_path_to_points = 0.0_f64;
    for sample in path_samples {
        max_path_to_points = max_path_to_points.max(distance_to_polyline(sample, &raw).0);
    }

    max_points_to_path.max(max_path_to_points)
}

fn nearly_linear_cubic_should_be_line(
    start: Point,
    control1: Point,
    control2: Point,
    end: Point,
) -> bool {
    let chord = distance_points(start, end);
    if chord < NEAR_LINEAR_CURVE_MIN_CHORD {
        return false;
    }

    let tolerance = (chord * NEAR_LINEAR_CURVE_REL_TOLERANCE).max(NEAR_LINEAR_CURVE_ABS_TOLERANCE);
    point_line_dist(control1, start, end) <= tolerance
        && point_line_dist(control2, start, end) <= tolerance
        && control_projection_in_segment(control1, start, end)
        && control_projection_in_segment(control2, start, end)
}

fn control_projection_in_segment(control: Point, start: Point, end: Point) -> bool {
    let dx = end.x - start.x;
    let dy = end.y - start.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-12 {
        return false;
    }
    let t = ((control.x - start.x) * dx + (control.y - start.y) * dy) / len_sq;
    (-0.15..=1.15).contains(&t)
}

fn local_segment_source_fallback(
    path: &BezPath,
    source: &[(f64, f64)],
    final_deviation: f64,
    threshold: f64,
) -> Option<BezPath> {
    let segments = path_segments(path);
    if segments.len() < 2 {
        return None;
    }

    let current_oncurves = count_path_oncurves(path);
    let max_oncurves = current_oncurves + 8;
    let min_oncurves = current_oncurves.saturating_sub(2);
    let mut best_repair: Option<(BezPath, f64, usize, usize)> = None;

    for (segment_index, segment) in segments.iter().enumerate() {
        if distance_points(segment.start, segment.end) < 12.0 {
            continue;
        }

        let start_idx = nearest_source_index(segment.start, source);
        let end_idx = nearest_source_index(segment.end, source);
        if start_idx == end_idx {
            continue;
        }

        let spans = candidate_source_spans(source, start_idx, end_idx);
        if spans.is_empty() {
            continue;
        }

        for mut span in spans {
            span[0] = (segment.start.x, segment.start.y);
            let last = span.len() - 1;
            span[last] = (segment.end.x, segment.end.y);

            let current_segment_deviation = segment_to_source_span_deviation(segment, &span);
            if current_segment_deviation <= threshold * 0.55 {
                continue;
            }

            for tolerance_scale in [0.22, 0.16, 0.11] {
                let tolerance = (threshold * tolerance_scale).max(2.5);
                let replacement = source_polyline_refit_open_path(&span, tolerance);
                let Some(candidate) =
                    rebuild_path_replacing_segment(path, segment_index, &replacement)
                else {
                    continue;
                };
                let oncurves = count_path_oncurves(&candidate);
                if oncurves < min_oncurves || oncurves > max_oncurves {
                    continue;
                }
                if final_deviation >= threshold * 2.0 {
                    let severe_min_oncurves = ((source.len() as f64) * 0.25).ceil() as usize;
                    if oncurves < severe_min_oncurves {
                        continue;
                    }
                }

                let repaired_deviation = symmetric_path_deviation(&candidate, source);
                if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
                    eprintln!(
                        "    final-local segment={} span_points={} tolerance={:.1} segment_dev={:.1} dev={:.1} oncurves={} max_oncurves={}",
                        segment_index,
                        span.len(),
                        tolerance,
                        current_segment_deviation,
                        repaired_deviation,
                        oncurves,
                        max_oncurves,
                    );
                }
                if repaired_deviation > threshold || repaired_deviation > final_deviation * 0.80 {
                    continue;
                }

                let replace = best_repair
                    .as_ref()
                    .map(|(_, best_deviation, best_oncurves, _)| {
                        repair_candidate_score(repaired_deviation, oncurves)
                            < repair_candidate_score(*best_deviation, *best_oncurves)
                    })
                    .unwrap_or(true);
                if replace {
                    best_repair = Some((candidate, repaired_deviation, oncurves, segment_index));
                }
            }
        }
    }

    if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
        if let Some((_, deviation, oncurves, segment_index)) = best_repair.as_ref() {
            eprintln!(
                "    final-local selected segment={} dev={:.1} oncurves={}",
                segment_index, deviation, oncurves,
            );
        }
    }

    best_repair.map(|(repair, _, _, _)| repair)
}

fn candidate_source_spans(
    source: &[(f64, f64)],
    start_idx: usize,
    end_idx: usize,
) -> Vec<Vec<(f64, f64)>> {
    let total = source.len();
    let mut spans = Vec::new();

    let forward = extract_cyclic(source, start_idx, end_idx, total);
    if forward.len() >= 4 && forward.len() <= total.saturating_sub(1) {
        spans.push(forward);
    }

    let mut backward = extract_cyclic(source, end_idx, start_idx, total);
    backward.reverse();
    if backward.len() >= 4
        && backward.len() <= total.saturating_sub(1)
        && spans.first().map(|span| span != &backward).unwrap_or(true)
    {
        spans.push(backward);
    }

    spans
}

fn bounded_simplified_source_fallback(
    path: &BezPath,
    source: &[(f64, f64)],
    final_deviation: f64,
    threshold: f64,
) -> Option<BezPath> {
    let current_oncurves = count_path_oncurves(path);
    let max_oncurves = current_oncurves + 16;
    let mut best_repair: Option<(BezPath, f64, usize, &'static str)> = None;
    for tolerance_scale in [0.35, 0.30, 0.25, 0.18, 0.12] {
        let tolerance = (threshold * tolerance_scale).max(4.0);
        for (candidate_kind, fallback) in [
            ("span", source_polygon_refit_path(source, tolerance)),
            ("smooth", source_polygon_smooth_fit_path(source, tolerance)),
        ] {
            let oncurves = count_path_oncurves(&fallback);
            let repaired_deviation = symmetric_path_deviation(&fallback, source);
            if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
                eprintln!(
                    "    final-repair candidate kind={} tolerance={:.1} dev={:.1} oncurves={} max_oncurves={}",
                    candidate_kind, tolerance, repaired_deviation, oncurves, max_oncurves,
                );
            }
            if oncurves < current_oncurves || oncurves > max_oncurves {
                continue;
            }
            let max_repaired_deviation = if candidate_kind == "smooth" {
                threshold * 0.90
            } else {
                threshold
            };
            let min_improvement = if candidate_kind == "smooth" {
                final_deviation * 0.85
            } else {
                final_deviation * 0.65
            };
            if repaired_deviation > max_repaired_deviation || repaired_deviation > min_improvement {
                continue;
            }
            let replace = best_repair
                .as_ref()
                .map(|(_, best_deviation, best_oncurves, _)| {
                    let good_enough = threshold * FINAL_REPAIR_GOOD_ENOUGH_REL_TOLERANCE;
                    let candidate_good_enough = repaired_deviation <= good_enough;
                    let best_good_enough = *best_deviation <= good_enough;
                    if candidate_good_enough && best_good_enough {
                        oncurves < *best_oncurves
                            || (oncurves == *best_oncurves && repaired_deviation < *best_deviation)
                    } else if candidate_good_enough != best_good_enough {
                        candidate_good_enough
                    } else {
                        repair_candidate_score(repaired_deviation, oncurves)
                            < repair_candidate_score(*best_deviation, *best_oncurves)
                    }
                })
                .unwrap_or(true);
            if replace {
                best_repair = Some((fallback, repaired_deviation, oncurves, candidate_kind));
            }
        }
    }
    if std::env::var("IMG2BEZ_DEBUG_FINAL_VALIDATE").is_ok() {
        if let Some((_, deviation, oncurves, kind)) = best_repair.as_ref() {
            eprintln!(
                "    final-repair selected kind={} dev={:.1} oncurves={}",
                kind, deviation, oncurves,
            );
        }
    }
    best_repair.map(|(repair, _, _, _)| repair)
}

fn repair_candidate_score(deviation: f64, oncurves: usize) -> f64 {
    deviation + oncurves as f64 * FINAL_REPAIR_ONCURVE_SCORE_WEIGHT
}

fn count_path_oncurves(path: &BezPath) -> usize {
    path.elements()
        .iter()
        .filter(|element| {
            matches!(
                element,
                PathEl::MoveTo(_) | PathEl::LineTo(_) | PathEl::QuadTo(..) | PathEl::CurveTo(..)
            )
        })
        .count()
}

#[derive(Clone, Copy)]
struct PathSegment {
    start: Point,
    end: Point,
    element: PathEl,
}

fn path_segments(path: &BezPath) -> Vec<PathSegment> {
    let mut segments = Vec::new();
    let mut contour_start = None;
    let mut cursor = None;

    for &element in path.elements() {
        match element {
            PathEl::MoveTo(point) => {
                contour_start = Some(point);
                cursor = Some(point);
            }
            PathEl::LineTo(point) | PathEl::QuadTo(_, point) | PathEl::CurveTo(_, _, point) => {
                if let Some(start) = cursor {
                    segments.push(PathSegment {
                        start,
                        end: point,
                        element,
                    });
                }
                cursor = Some(point);
            }
            PathEl::ClosePath => {
                cursor = contour_start;
            }
        }
    }

    segments
}

fn nearest_source_index(point: Point, source: &[(f64, f64)]) -> usize {
    let mut best_index = 0usize;
    let mut best_distance = f64::MAX;
    for (idx, &(x, y)) in source.iter().enumerate() {
        let distance = distance_points(point, Point::new(x, y));
        if distance < best_distance {
            best_distance = distance;
            best_index = idx;
        }
    }
    best_index
}

fn segment_to_source_span_deviation(segment: &PathSegment, source_span: &[(f64, f64)]) -> f64 {
    let samples = sample_path_segment(segment);
    if samples.len() < 2 || source_span.len() < 2 {
        return 0.0;
    }

    let mut max_source_to_segment = 0.0_f64;
    for &(x, y) in source_span {
        max_source_to_segment =
            max_source_to_segment.max(distance_to_open_point_polyline(Point::new(x, y), &samples));
    }

    let mut max_segment_to_source = 0.0_f64;
    for sample in samples {
        max_segment_to_source =
            max_segment_to_source.max(distance_to_polyline(sample, source_span).0);
    }

    max_source_to_segment.max(max_segment_to_source)
}

fn sample_path_segment(segment: &PathSegment) -> Vec<Point> {
    let mut samples = vec![segment.start];
    match segment.element {
        PathEl::LineTo(point) | PathEl::QuadTo(_, point) => {
            push_line_samples(&mut samples, segment.start, point);
        }
        PathEl::CurveTo(p1, p2, p3) => {
            for i in 1..=FINAL_PATH_CURVE_SAMPLES {
                let t = i as f64 / FINAL_PATH_CURVE_SAMPLES as f64;
                samples.push(cubic_point(segment.start, p1, p2, p3, t));
            }
        }
        _ => {}
    }
    samples
}

fn distance_to_open_point_polyline(point: Point, polyline: &[Point]) -> f64 {
    let mut best = f64::MAX;
    for segment in polyline.windows(2) {
        best = best.min(distance_point_to_segment(point, segment[0], segment[1]));
    }
    best
}

fn rebuild_path_replacing_segment(
    path: &BezPath,
    target_segment: usize,
    replacement: &BezPath,
) -> Option<BezPath> {
    if replacement.elements().len() < 2 {
        return None;
    }

    let mut out = BezPath::new();
    let mut segment_index = 0usize;
    let mut replaced = false;

    for &element in path.elements() {
        match element {
            PathEl::LineTo(_) | PathEl::QuadTo(..) | PathEl::CurveTo(..) => {
                if segment_index == target_segment {
                    append_open_path(&mut out, replacement);
                    replaced = true;
                } else {
                    out.push(element);
                }
                segment_index += 1;
            }
            _ => out.push(element),
        }
    }

    if replaced {
        snap_and_merge_lines(&mut out);
        Some(out)
    } else {
        None
    }
}

fn source_polygon_is_rectilinear(source: &[(f64, f64)]) -> bool {
    if source.len() < 4 {
        return false;
    }

    let mut measured = 0usize;
    let mut rectilinear = 0usize;
    for i in 0..source.len() {
        let a = source[i];
        let b = source[(i + 1) % source.len()];
        let dx = (b.0 - a.0).abs();
        let dy = (b.1 - a.1).abs();
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-6 {
            continue;
        }
        measured += 1;
        if dx.min(dy) <= 2.0_f64.max(len * 0.08) {
            rectilinear += 1;
        }
    }

    measured >= 4 && rectilinear as f64 / measured as f64 >= 0.85
}

fn source_polygon_line_path(source: &[(f64, f64)]) -> BezPath {
    source_points_line_path(source)
}

fn source_polygon_refit_path(source: &[(f64, f64)], tolerance: f64) -> BezPath {
    let split_indices = simplify_closed_polyline_indices(source, tolerance);
    if split_indices.len() < 3 {
        return source_polygon_line_path(source);
    }

    let mut path = BezPath::new();
    let first = source[split_indices[0]];
    path.move_to(Point::new(first.0, first.1));

    for i in 0..split_indices.len() {
        let start = split_indices[i];
        let end = split_indices[(i + 1) % split_indices.len()];
        let segment = extract_cyclic(source, start, end, source.len());
        let end_point = source[end];
        if segment.len() <= 2 || final_repair_section_should_be_line(&segment) {
            path.line_to(Point::new(end_point.0, end_point.1));
            continue;
        }

        let fit_points = laplacian_smooth(&segment, FINAL_REPAIR_SMOOTH_ITERATIONS, false);
        let (section_path, _) =
            fit_validated_cubic_section_with_tangents(&fit_points, &segment, 0, None, None);
        append_open_path(&mut path, &section_path);
    }

    path.push(PathEl::ClosePath);
    snap_and_merge_lines(&mut path);
    path
}

fn source_polyline_refit_open_path(source: &[(f64, f64)], tolerance: f64) -> BezPath {
    let mut path = BezPath::new();
    if source.is_empty() {
        return path;
    }

    let split_indices = simplify_open_polyline_indices(source, tolerance);
    let first = source[split_indices[0]];
    path.move_to(Point::new(first.0, first.1));

    for window in split_indices.windows(2) {
        let start = window[0];
        let end = window[1];
        let segment = &source[start..=end];
        let end_point = source[end];
        if segment.len() <= 2 || final_repair_section_should_be_line(segment) {
            path.line_to(Point::new(end_point.0, end_point.1));
            continue;
        }

        let fit_points = laplacian_smooth(segment, FINAL_REPAIR_SMOOTH_ITERATIONS, false);
        let (section_path, _) =
            fit_validated_cubic_section_with_tangents(&fit_points, segment, 0, None, None);
        append_open_path(&mut path, &section_path);
    }

    snap_and_merge_lines(&mut path);
    path
}

fn source_polygon_smooth_fit_path(source: &[(f64, f64)], tolerance: f64) -> BezPath {
    let smoothed = laplacian_smooth(source, FINAL_REPAIR_SMOOTH_ITERATIONS + 1, true);
    let mut path = fit_smooth_closed(&smoothed, (tolerance * 0.25).max(1.5));
    snap_and_merge_lines(&mut path);
    path
}

fn final_repair_section_should_be_line(points: &[(f64, f64)]) -> bool {
    if points.len() <= 2 {
        return true;
    }
    let p0 = points[0];
    let pn = points[points.len() - 1];
    let chord = ((pn.0 - p0.0).powi(2) + (pn.1 - p0.1).powi(2)).sqrt();
    let tolerance = source_backed_line_tolerance(chord);
    collinear_deviation(points) <= tolerance
}

fn append_open_path(target: &mut BezPath, source: &BezPath) {
    for element in source.elements().iter().skip(1) {
        if matches!(element, PathEl::ClosePath) {
            continue;
        }
        target.push(*element);
    }
}

fn source_points_line_path(source: &[(f64, f64)]) -> BezPath {
    let mut path = BezPath::new();
    if let Some(&(x, y)) = source.first() {
        path.move_to(Point::new(x, y));
        for &(x, y) in source.iter().skip(1) {
            path.line_to(Point::new(x, y));
        }
        path.push(PathEl::ClosePath);
        snap_and_merge_lines(&mut path);
    }
    path
}

fn simplify_closed_polyline_indices(points: &[(f64, f64)], tolerance: f64) -> Vec<usize> {
    if points.len() <= 4 {
        return (0..points.len()).collect();
    }

    let mut open: Vec<(usize, (f64, f64))> = points.iter().copied().enumerate().collect();
    open.push((0, points[0]));
    let mut simplified = rdp_simplify_indices(&open, tolerance);
    if simplified.len() > 1 {
        let first = simplified[0];
        if let Some(&last) = simplified.last() {
            if first == last {
                simplified.pop();
            }
        }
    }
    if simplified.len() < 4 {
        (0..points.len()).collect()
    } else {
        simplified
    }
}

fn simplify_open_polyline_indices(points: &[(f64, f64)], tolerance: f64) -> Vec<usize> {
    if points.len() <= 2 {
        return (0..points.len()).collect();
    }

    let open: Vec<(usize, (f64, f64))> = points.iter().copied().enumerate().collect();
    let mut simplified = rdp_simplify_indices(&open, tolerance);
    simplified.sort_unstable();
    simplified.dedup();
    if !simplified.contains(&0) {
        simplified.insert(0, 0);
    }
    let last = points.len() - 1;
    if !simplified.contains(&last) {
        simplified.push(last);
    }
    simplified.sort_unstable();
    simplified
}

fn rdp_simplify_indices(points: &[(usize, (f64, f64))], tolerance: f64) -> Vec<usize> {
    if points.len() <= 2 {
        return points.iter().map(|(idx, _)| *idx).collect();
    }

    let first = points[0].1;
    let last = points[points.len() - 1].1;
    let mut max_distance = 0.0_f64;
    let mut split_index = 0usize;
    for (idx, &(_, point)) in points[1..points.len() - 1].iter().enumerate() {
        let distance = distance_tuple_to_segment(point, first, last);
        if distance > max_distance {
            max_distance = distance;
            split_index = idx + 1;
        }
    }

    if max_distance <= tolerance {
        return vec![points[0].0, points[points.len() - 1].0];
    }

    let mut left = rdp_simplify_indices(&points[..=split_index], tolerance);
    let right = rdp_simplify_indices(&points[split_index..], tolerance);
    left.pop();
    left.extend(right);
    left
}

fn distance_tuple_to_segment(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    distance_point_to_segment(
        Point::new(p.0, p.1),
        Point::new(a.0, a.1),
        Point::new(b.0, b.1),
    )
}

fn symmetric_path_deviation(path: &BezPath, source: &[(f64, f64)]) -> f64 {
    let samples = sample_bezpath(path);
    if samples.len() < 2 || source.len() < 2 {
        return 0.0;
    }

    let mut max_source_to_path = 0.0_f64;
    for &(x, y) in source {
        let d = distance_to_closed_point_polyline(Point::new(x, y), &samples);
        max_source_to_path = max_source_to_path.max(d);
    }

    let mut max_path_to_source = 0.0_f64;
    for sample in samples {
        let d = distance_to_closed_tuple_polyline(sample, source);
        max_path_to_source = max_path_to_source.max(d);
    }

    max_source_to_path.max(max_path_to_source)
}

fn sample_bezpath(path: &BezPath) -> Vec<Point> {
    let mut samples = Vec::new();
    let mut start = None;
    let mut cursor = None;

    for el in path.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                samples.push(p);
                start = Some(p);
                cursor = Some(p);
            }
            PathEl::LineTo(p) => {
                if let Some(from) = cursor {
                    push_line_samples(&mut samples, from, p);
                } else {
                    samples.push(p);
                }
                cursor = Some(p);
            }
            PathEl::CurveTo(p1, p2, p3) => {
                if let Some(p0) = cursor {
                    for i in 1..=FINAL_PATH_CURVE_SAMPLES {
                        let t = i as f64 / FINAL_PATH_CURVE_SAMPLES as f64;
                        samples.push(cubic_point(p0, p1, p2, p3, t));
                    }
                } else {
                    samples.push(p3);
                }
                cursor = Some(p3);
            }
            PathEl::QuadTo(_, p) => {
                if let Some(from) = cursor {
                    push_line_samples(&mut samples, from, p);
                } else {
                    samples.push(p);
                }
                cursor = Some(p);
            }
            PathEl::ClosePath => {
                if let (Some(from), Some(to)) = (cursor, start) {
                    push_line_samples(&mut samples, from, to);
                    cursor = Some(to);
                }
            }
        }
    }

    samples
}

fn push_line_samples(samples: &mut Vec<Point>, from: Point, to: Point) {
    let distance = distance_points(from, to);
    let steps = (distance / FINAL_PATH_LINE_SAMPLE_STEP).ceil().max(1.0) as usize;
    for i in 1..=steps {
        let t = i as f64 / steps as f64;
        samples.push(lerp_point(from, to, t));
    }
}

fn distance_to_closed_point_polyline(p: Point, polyline: &[Point]) -> f64 {
    let mut best = f64::MAX;
    for segment in polyline.windows(2) {
        best = best.min(distance_point_to_segment(p, segment[0], segment[1]));
    }
    if let (Some(&first), Some(&last)) = (polyline.first(), polyline.last()) {
        best = best.min(distance_point_to_segment(p, last, first));
    }
    best
}

fn distance_to_closed_tuple_polyline(p: Point, polyline: &[(f64, f64)]) -> f64 {
    let mut best = f64::MAX;
    for segment in polyline.windows(2) {
        best = best.min(distance_point_to_segment(
            p,
            Point::new(segment[0].0, segment[0].1),
            Point::new(segment[1].0, segment[1].1),
        ));
    }
    if let (Some(&(fx, fy)), Some(&(lx, ly))) = (polyline.first(), polyline.last()) {
        best = best.min(distance_point_to_segment(
            p,
            Point::new(lx, ly),
            Point::new(fx, fy),
        ));
    }
    best
}

fn polygon_bbox_diagonal(points: &[(f64, f64)]) -> f64 {
    let (min_x, min_y, max_x, max_y) = polygon_bbox(points);
    ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).sqrt()
}

fn polygon_bbox(points: &[(f64, f64)]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    for &(x, y) in points {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    (min_x, min_y, max_x, max_y)
}

/// Search a grid of (sa, sb) handle-length factors for the
/// combination that minimizes Hausdorff distance to the raw
/// polyline. Returns updated (best_sa, best_sb, best_err).
#[allow(clippy::too_many_arguments)]
fn grid_search_handles(
    p0: Point,
    u0: Point,
    p3: Point,
    u1: Point,
    chord: f64,
    raw_points: &[(f64, f64)],
    sa_lo: f64,
    sa_hi: f64,
    sb_lo: f64,
    sb_hi: f64,
    step: f64,
    mut best_sa: f64,
    mut best_sb: f64,
    mut best_err: f64,
) -> (f64, f64, f64) {
    let mut sa = sa_lo;
    while sa <= sa_hi + 1e-9 {
        let mut sb = sb_lo;
        while sb <= sb_hi + 1e-9 {
            if sa.max(sb) / sa.min(sb) <= MAX_HANDLE_RATIO {
                let a = chord * sa;
                let b = chord * sb;
                let p1 = Point::new(p0.x + u0.x * a, p0.y + u0.y * a);
                let p2 = Point::new(p3.x - u1.x * b, p3.y - u1.y * b);
                let err = max_polyline_deviation(p0, p1, p2, p3, raw_points);
                if err < best_err {
                    best_err = err;
                    best_sa = sa;
                    best_sb = sb;
                }
            }
            sb += step;
        }
        sa += step;
    }
    (best_sa, best_sb, best_err)
}

/// Clamp control points so they stay within the magic triangle.
///
/// The magic triangle is formed by the two on-curve points and the
/// intersection of the two handle direction lines. Each handle must
/// not extend past this intersection point (measured along its own
/// direction). If a handle overshoots, it is shortened to 95% of the
/// distance to the intersection.
fn clamp_to_magic_triangle(p0: Point, cp1: &mut Point, cp2: &mut Point, p3: Point) {
    let u0 = Point::new(cp1.x - p0.x, cp1.y - p0.y);
    let u1 = Point::new(cp2.x - p3.x, cp2.y - p3.y);

    let len0 = (u0.x * u0.x + u0.y * u0.y).sqrt();
    let len1 = (u1.x * u1.x + u1.y * u1.y).sqrt();
    if len0 < 1e-10 || len1 < 1e-10 {
        return;
    }

    // Find intersection of the two handle rays using parametric form:
    // p0 + t * u0 = p3 + s * u1
    // Solve for t: cross(u0, u1) * t = cross(p3-p0, u1)
    let cross_uv = u0.x * u1.y - u0.y * u1.x;
    if cross_uv.abs() < 1e-10 {
        return; // parallel handles, no triangle
    }

    let dp = Point::new(p3.x - p0.x, p3.y - p0.y);
    let t = (dp.x * u1.y - dp.y * u1.x) / cross_uv;
    let s = (dp.x * u0.y - dp.y * u0.x) / cross_uv;

    // t is the parameter for ray from p0 along u0.
    // s is the parameter for ray from p3 along u1.
    // Both must be positive for a valid triangle.
    // Handle extends from 0 to 1 in its parameter (len0/len1 normalized).
    // If t < 1 (handle overshoots intersection), clamp to 95% of t.
    if t > 0.0 {
        let max_len = t * len0 * 0.95;
        if len0 > max_len {
            let scale = max_len / len0;
            *cp1 = Point::new(p0.x + u0.x * scale, p0.y + u0.y * scale);
        }
    }
    if s > 0.0 {
        let max_len = s * len1 * 0.95;
        if len1 > max_len {
            let scale = max_len / len1;
            *cp2 = Point::new(p3.x + u1.x * scale, p3.y + u1.y * scale);
        }
    }
}

/// Maximum geometric distance from interior polyline points to the cubic curve.
/// Uses nearest-point (one-sided Hausdorff) rather than parametric correspondence,
/// which gives more accurate error measurement for handle optimization.
fn max_polyline_deviation(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    polyline: &[(f64, f64)],
) -> f64 {
    let n = polyline.len();
    if n <= 2 {
        return 0.0;
    }

    // Sample the cubic densely.
    let mut samples = [(0.0_f64, 0.0_f64); CURVE_DEVIATION_SAMPLES + 1];
    for (i, sample) in samples.iter_mut().enumerate() {
        let t = i as f64 / CURVE_DEVIATION_SAMPLES as f64;
        let mt = 1. - t;
        *sample = (
            mt * mt * mt * p0.x
                + 3. * mt * mt * t * p1.x
                + 3. * mt * t * t * p2.x
                + t * t * t * p3.x,
            mt * mt * mt * p0.y
                + 3. * mt * mt * t * p1.y
                + 3. * mt * t * t * p2.y
                + t * t * t * p3.y,
        );
    }

    // For each interior polyline point, find minimum distance to any curve sample.
    let mut max_d = 0.0_f64;
    for &(px, py) in &polyline[1..n - 1] {
        let mut min_d_sq = f64::MAX;
        for &(cx, cy) in &samples {
            let d_sq = (cx - px) * (cx - px) + (cy - py) * (cy - py);
            if d_sq < min_d_sq {
                min_d_sq = d_sq;
            }
        }
        max_d = max_d.max(min_d_sq.sqrt());
    }
    max_d
}

/// Convert (x, y) tuples to a line-segment BezPath.
fn points_to_path(points: &[(f64, f64)], closed: bool) -> BezPath {
    let mut path = BezPath::new();
    if let Some(&(x, y)) = points.first() {
        path.move_to(Point::new(x, y));
        for &(x, y) in &points[1..] {
            path.line_to(Point::new(x, y));
        }
        if closed {
            path.push(PathEl::ClosePath);
        }
    }
    path
}

// ── Polygon smoothing ────────────────────────────────────

/// Laplacian smoothing: each interior point is replaced by the average
/// of itself and its two neighbors for `iterations` passes.
///
/// - `closed = false`: endpoints are kept fixed (open segment between corners).
/// - `closed = true`: all points are averaged cyclically (no corners).
fn laplacian_smooth(points: &[(f64, f64)], iterations: usize, closed: bool) -> Vec<(f64, f64)> {
    if iterations == 0 || points.len() < 3 {
        return points.to_vec();
    }
    let mut pts = points.to_vec();
    let n = pts.len();
    let start = if closed { 0 } else { 1 };
    let end = if closed { n } else { n - 1 };
    for _ in 0..iterations {
        let prev = pts.clone();
        for i in start..end {
            let p = if i == 0 { n - 1 } else { i - 1 };
            let nx = (i + 1) % n;
            pts[i].0 = (prev[p].0 + prev[i].0 + prev[nx].0) / 3.;
            pts[i].1 = (prev[p].1 + prev[i].1 + prev[nx].1) / 3.;
        }
    }
    pts
}

// ── Helpers ──────────────────────────────────────────────

/// Find vertices at straight-to-curve transitions.
///
/// Smooths the alpha values over a 5-vertex window first, then finds
/// where the smoothed alpha crosses the threshold. This filters out
/// single-vertex noise and only fires at real structural boundaries
/// (where stems/crossbars meet curves).
fn find_curvature_transitions(alphas: &[f64], threshold: f64) -> Vec<usize> {
    let m = alphas.len();
    if m < 5 {
        return vec![];
    }

    let smoothed = smooth_alphas_window5(alphas);

    let mut transitions = Vec::new();
    for j in 0..m {
        let prev = if j == 0 { m - 1 } else { j - 1 };
        let prev_straight = smoothed[prev] < threshold;
        let curr_straight = smoothed[j] < threshold;
        if prev_straight != curr_straight {
            transitions.push(j);
        }
    }
    transitions
}

/// 5-vertex cyclic moving average of per-vertex alphas.
fn smooth_alphas_window5(alphas: &[f64]) -> Vec<f64> {
    let m = alphas.len();
    (0..m)
        .map(|j| {
            let mut sum = 0.0;
            for k in 0..5 {
                sum += alphas[(j + m - 2 + k) % m];
            }
            sum / 5.0
        })
        .collect()
}

/// Direction change (degrees, 0-180) of the polygon at vertex j.
fn vertex_turn_degrees(v: &[(f64, f64)], j: usize, m: usize) -> f64 {
    let i = (j + m - 1) % m;
    let k = (j + 1) % m;
    let ux = v[j].0 - v[i].0;
    let uy = v[j].1 - v[i].1;
    let wx = v[k].0 - v[j].0;
    let wy = v[k].1 - v[j].1;
    let cross = ux * wy - uy * wx;
    let dot = ux * wx + uy * wy;
    if cross == 0.0 && dot == 0.0 {
        return 0.0;
    }
    cross.atan2(dot).abs().to_degrees()
}

/// Drop transition crossings whose local flat is an overshoot flat.
///
/// On large smooth curves the smoothed alpha hovers just below the
/// transition threshold almost everywhere, producing crossings that chop
/// the locally flat extremum of a round shape (e.g. the top of an `o`)
/// into stray line segments. Those are the only crossings worth
/// rejecting: other "weak" crossings mark genuine structure — straight
/// feature boundaries or inflection regions (an `s` spine) where type
/// outlines place points. Judge each crossing by the longer of its two
/// collinear probes; short axis-aligned flats at the contour's bbox
/// extreme are overshoot flats, not deliberate straights.
fn filter_weak_transitions(
    transitions: &[usize],
    corner_set: &HashSet<usize>,
    v: &[(f64, f64)],
    m: usize,
) -> Vec<usize> {
    transitions
        .iter()
        .copied()
        .filter(|&j| {
            // A crossing near an accepted corner bounds a real feature
            // (e.g. the tangent point of a terminal cut whose other end
            // is the cut's corner cluster) even when its flat sits at a
            // bbox extreme. Overshoot flats never have corners nearby.
            let near_corner = corner_set.iter().any(|&c| {
                let d = j.abs_diff(c);
                d.min(m - d) <= CORNER_NEIGHBOR_READMIT_VERTICES
            });
            if near_corner {
                return true;
            }
            let (fwd_chord, fwd_pts) = straight_probe(v, j, m, true);
            let (bwd_chord, bwd_pts) = straight_probe(v, j, m, false);
            let fwd_overshoot =
                fwd_chord <= OVERSHOOT_FLAT_MAX_SPAN && is_overshoot_flat(&fwd_pts, v);
            let bwd_overshoot =
                bwd_chord <= OVERSHOOT_FLAT_MAX_SPAN && is_overshoot_flat(&bwd_pts, v);
            let genuine = !fwd_overshoot && !bwd_overshoot;
            if !genuine && std::env::var("IMG2BEZ_DEBUG_SPLITS").is_ok() {
                eprintln!(
                    "    dropped transition [{}] ({:.1},{:.1}) probes fwd={:.1} bwd={:.1} \
                     (overshoot flat)",
                    j, v[j].0, v[j].1, fwd_chord, bwd_chord,
                );
            }
            genuine
        })
        .collect()
}

/// Greedily extend a collinear span from vertex `j` in one direction.
///
/// Returns the chord length of the longest prefix that stays within
/// TRANSITION_STRAIGHT_TOLERANCE of a straight line, plus its points.
fn straight_probe(v: &[(f64, f64)], j: usize, m: usize, forward: bool) -> (f64, Vec<(f64, f64)>) {
    let mut pts = vec![v[j]];
    let mut i = j;
    loop {
        let next = if forward {
            (i + 1) % m
        } else {
            (i + m - 1) % m
        };
        if next == j {
            break;
        }
        pts.push(v[next]);
        if pts.len() > 2 && collinear_deviation(&pts) > TRANSITION_STRAIGHT_TOLERANCE {
            pts.pop();
            break;
        }
        i = next;
    }
    (tuple_distance(pts[0], pts[pts.len() - 1]), pts)
}

/// Length of the longer of the two polygon segments adjacent to vertex j.
fn max_flank_length(v: &[(f64, f64)], j: usize, m: usize) -> f64 {
    let i = (j + m - 1) % m;
    let k = (j + 1) % m;
    tuple_distance(v[i], v[j]).max(tuple_distance(v[j], v[k]))
}

/// True if `run` is a near-axis-aligned flat sitting at its contour's
/// corresponding bbox extreme — the locally flat top/bottom/side of a
/// round shape (overshoot region). Type outlines draw these as curves
/// with a single extremum point, never as line segments.
fn is_overshoot_flat(run: &[(f64, f64)], contour: &[(f64, f64)]) -> bool {
    if run.len() < 2 {
        return false;
    }
    let first = run[0];
    let last = run[run.len() - 1];
    let dx = (last.0 - first.0).abs();
    let dy = (last.1 - first.1).abs();
    let (x0, y0, x1, y1) = polygon_bbox(contour);
    let max_off_axis = (TRANSITION_EXTREME_AXIS_MAX_DEG.to_radians()).tan();
    if dx > dy && dy <= dx * max_off_axis {
        // Near-horizontal: at the top or bottom of the contour?
        run.iter()
            .all(|p| p.1 - y0 <= TRANSITION_EXTREME_BAND || y1 - p.1 <= TRANSITION_EXTREME_BAND)
    } else if dy > dx && dx <= dy * max_off_axis {
        // Near-vertical: at the left or right side of the contour?
        run.iter()
            .all(|p| p.0 - x0 <= TRANSITION_EXTREME_BAND || x1 - p.0 <= TRANSITION_EXTREME_BAND)
    } else {
        false
    }
}

/// Estimate the unit tangent direction at one end of a smoothed polygon section.
///
/// Uses a window of up to 1/3 of the section (clamped to 5 vertices) for
/// stable direction estimation. Returns `None` if the section is degenerate
/// (all points coincide).
///
/// `from_start = true`: tangent at the first point (outgoing direction).
/// `from_start = false`: tangent at the last point (incoming direction).
fn estimate_tangent(points: &[(f64, f64)], from_start: bool) -> Option<Point> {
    let n = points.len();
    let k = (n / 3).clamp(1, 5);
    let (dx, dy) = if from_start {
        (points[k].0 - points[0].0, points[k].1 - points[0].1)
    } else {
        (
            points[n - 1].0 - points[n - 1 - k].0,
            points[n - 1].1 - points[n - 1 - k].1,
        )
    };
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-10 {
        return None;
    }
    Some(Point::new(dx / len, dy / len))
}

/// Build candidate tangent directions for curve fitting.
///
/// Snap a unit tangent vector to exact H or V if it's within ~40°.
///
/// tan(40°) ≈ 0.839. If the minor component is less than 0.839 of the
/// major component, the tangent is close enough to an axis to try an H/V
/// handle first. Candidate fitting can still choose a diagonal handle when
/// the snapped version visibly diverges from the raster outline.
fn snap_tangent_hv(u: Point) -> Point {
    let ax = u.x.abs();
    let ay = u.y.abs();
    if ax < 1e-10 && ay < 1e-10 {
        return u;
    }
    if ax > ay && ay / ax < TAN_40_DEG {
        // Nearly horizontal: snap to pure horizontal.
        Point::new(u.x.signum(), 0.0)
    } else if ay > ax && ax / ay < TAN_40_DEG {
        // Nearly vertical: snap to pure vertical.
        Point::new(0.0, u.y.signum())
    } else {
        u // Genuinely diagonal — keep as-is (corner/inflection).
    }
}

/// Snap nearly-H/V lines to exact H/V and merge consecutive collinear lines.
///
/// For each LineTo, if the x-delta is much smaller than the y-delta,
/// it's a vertical line — snap x to match. Vice versa for horizontal.
/// Then merge consecutive lines going the same direction into one.
fn snap_and_merge_lines(path: &mut BezPath) {
    let els = path.elements().to_vec();
    let mut out = BezPath::new();
    let hv_ratio = HV_LINE_SNAP_RATIO;

    // First pass: snap nearly-H/V lines.
    let mut snapped: Vec<PathEl> = Vec::new();
    let mut cursor = Point::new(0.0, 0.0);
    for &el in &els {
        match el {
            PathEl::MoveTo(p) => {
                cursor = p;
                snapped.push(el);
            }
            PathEl::LineTo(p) => {
                let dx = (p.x - cursor.x).abs();
                let dy = (p.y - cursor.y).abs();
                let snapped_p = if dx > 0.0 && dy > 0.0 {
                    if dx / dy < hv_ratio {
                        // Nearly vertical: snap x to cursor x.
                        Point::new(cursor.x, p.y)
                    } else if dy / dx < hv_ratio {
                        // Nearly horizontal: snap y to cursor y.
                        Point::new(p.x, cursor.y)
                    } else {
                        p
                    }
                } else {
                    p
                };
                cursor = snapped_p;
                snapped.push(PathEl::LineTo(snapped_p));
            }
            PathEl::CurveTo(c1, c2, p) => {
                cursor = p;
                snapped.push(PathEl::CurveTo(c1, c2, p));
            }
            other => snapped.push(other),
        }
    }

    // Second pass: merge consecutive collinear lines.
    // Merges both H/V lines and nearly-collinear diagonal lines.
    let collinear_tol = COLLINEAR_MERGE_TOLERANCE;
    let mut i = 0;
    while i < snapped.len() {
        match snapped[i] {
            PathEl::LineTo(p1) => {
                let start = cursor_before(&snapped, i);
                let mut end = p1;
                // Greedily extend: try to merge the next LineTo if
                // all intermediate points stay collinear with start→end.
                while i + 1 < snapped.len() {
                    if let PathEl::LineTo(p2) = snapped[i + 1] {
                        // Check if 'end' (current middle point) stays
                        // close to the line from 'start' to 'p2'.
                        let dev = point_line_dist(end, start, p2);
                        if dev < collinear_tol {
                            end = p2;
                            i += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                out.push(PathEl::LineTo(end));
            }
            PathEl::MoveTo(p) => {
                out.push(PathEl::MoveTo(p));
            }
            PathEl::CurveTo(c1, c2, p) => {
                out.push(PathEl::CurveTo(c1, c2, p));
            }
            other => out.push(other),
        }
        i += 1;
    }

    *path = out;
}

/// Get the cursor position before element at index `i`.
#[inline]
fn cursor_before(els: &[PathEl], i: usize) -> Point {
    for j in (0..i).rev() {
        match els[j] {
            PathEl::MoveTo(p) | PathEl::LineTo(p) | PathEl::CurveTo(_, _, p) => return p,
            _ => {}
        }
    }
    Point::new(0.0, 0.0)
}

/// Perpendicular distance from point `p` to the line through `a` and `b`.
#[inline]
fn point_line_dist(p: Point, a: Point, b: Point) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-10 {
        return ((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt();
    }
    ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / len
}

/// Merge non-corner split-point indices that are within `min_gap` of each other.
/// Corners are always kept (they represent real structural features).
/// Non-corner transitions too close to a kept point are dropped.
fn merge_nearby_preserve_corners(
    sorted: Vec<usize>,
    min_gap: usize,
    total: usize,
    corners: &HashSet<usize>,
) -> Vec<usize> {
    if sorted.len() <= 1 {
        return sorted;
    }
    let mut result = vec![sorted[0]];
    for &idx in &sorted[1..] {
        let gap = idx - result[result.len() - 1];
        if corners.contains(&idx) {
            // Always keep corners, even if close to previous point.
            result.push(idx);
        } else if gap > min_gap {
            result.push(idx);
        }
        // else: non-corner too close to previous — drop it.
    }
    // Check wrap-around: only drop last if it's NOT a corner.
    if result.len() > 1 {
        let last = result[result.len() - 1];
        let first = result[0];
        if total - last + first <= min_gap && !corners.contains(&last) {
            result.pop();
        }
    }
    result
}

/// Maximum deviation of interior points from the line connecting
/// first and last point. Returns 0.0 for ≤2 points.
/// Used to detect straight sections (stems, crossbars).
fn collinear_deviation(points: &[(f64, f64)]) -> f64 {
    let n = points.len();
    if n <= 2 {
        return 0.0;
    }
    let (ax, ay) = points[0];
    let (bx, by) = points[n - 1];
    let dx = bx - ax;
    let dy = by - ay;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-10 {
        return points
            .iter()
            .map(|&(px, py)| ((px - ax).powi(2) + (py - ay).powi(2)).sqrt())
            .fold(0.0_f64, f64::max);
    }
    let mut max_d = 0.0_f64;
    for &(px, py) in &points[1..n - 1] {
        let cross = ((px - ax) * dy - (py - ay) * dx).abs();
        max_d = max_d.max(cross / len);
    }
    max_d
}

/// Extract a cyclic sub-sequence from `start` to `end` (inclusive).
///
/// When `start == end` (single corner case), returns the full cycle:
/// all `total` vertices starting from `start` plus wrapping back to `start`.
fn extract_cyclic(
    points: &[(f64, f64)],
    start: usize,
    end: usize,
    total: usize,
) -> Vec<(f64, f64)> {
    let mut result = Vec::new();
    let mut i = start;
    let mut first = true;
    loop {
        result.push(points[i]);
        if i == end && !first {
            break;
        }
        first = false;
        i = (i + 1) % total;
    }
    result
}

/// Compute the alpha (smoothness) parameter for vertex j with neighbors i and k.
///
/// Measures how far vertex j deviates from the line i→k, normalized by
/// the cardinal-snapped perpendicular distance. Higher alpha = smoother
/// (more "round"), lower alpha = sharper corner.
///
/// The raw alpha ranges [0, 1). Dividing by 0.75 rescales so that the
/// default `alphamax = 1.0` corresponds to a 3/4-pixel deviation
/// threshold — a good balance between preserving intentional corners
/// and smoothing pixel staircase artifacts.
fn compute_alpha(vi: (f64, f64), vj: (f64, f64), vk: (f64, f64)) -> f64 {
    // Cross product of (j-i, k-i) = twice signed area of triangle ijk.
    let dpara = (vj.0 - vi.0) * (vk.1 - vi.1) - (vj.1 - vi.1) * (vk.0 - vi.0);

    // Denominator: perpendicular distance using cardinal-snapped direction.
    let dorth = dorth_infty(vi, vk);
    let ddenom = dorth.1 * (vk.0 - vi.0) - dorth.0 * (vk.1 - vi.1);

    if ddenom.abs() < 1e-10 {
        return 4. / 3.; // degenerate: treat as very smooth
    }

    let dd = (dpara / ddenom).abs();
    let alpha = if dd > 1. { 1. - 1. / dd } else { 0. };
    alpha / 0.75
}

/// 90-degree CCW rotation of direction from p0 to p2, snapped to cardinal.
#[inline]
fn dorth_infty(p0: (f64, f64), p2: (f64, f64)) -> (f64, f64) {
    let dx = p2.0 - p0.0;
    let dy = p2.1 - p0.1;
    (-fsign(dy), fsign(dx))
}

/// Sign function for f64.
#[inline]
fn fsign(x: f64) -> f64 {
    if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::PathEl;

    #[test]
    fn rectangle_polygon_all_lines() {
        let poly = Polygon {
            vertices: vec![(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)],
            sign: 1,
        };
        let path = polygon_to_bezpath_with_diagnostics(&poly, &CurveParams::default()).0;
        for el in path.elements() {
            match el {
                PathEl::MoveTo(_) | PathEl::LineTo(_) | PathEl::ClosePath => {}
                PathEl::CurveTo(..) | PathEl::QuadTo(..) => {
                    panic!("Rectangle polygon should produce only lines, found a curve");
                }
            }
        }
    }

    #[test]
    fn output_path_is_closed() {
        let poly = Polygon {
            vertices: vec![(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)],
            sign: 1,
        };
        let path = polygon_to_bezpath_with_diagnostics(&poly, &CurveParams::default()).0;
        let elements = path.elements();
        assert!(!elements.is_empty(), "Path should not be empty");
        assert!(
            matches!(elements[0], PathEl::MoveTo(_)),
            "First element should be MoveTo"
        );
        assert!(
            matches!(elements.last().unwrap(), PathEl::ClosePath),
            "Last element should be ClosePath"
        );
    }

    #[test]
    fn smooth_polygon_produces_curves() {
        // Create a polygon with 48 vertices forming a circle (radius 200).
        // 48 vertices gives alpha ≈ 0.46 per vertex (< alphamax 1.0),
        // so vertices are smooth, not corners.
        let n = 48;
        let r = 200.0;
        let vertices: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                (r + r * angle.cos(), r + r * angle.sin())
            })
            .collect();
        let poly = Polygon { vertices, sign: 1 };
        let path = polygon_to_bezpath_with_diagnostics(&poly, &CurveParams::default()).0;
        let has_curve = path
            .elements()
            .iter()
            .any(|el| matches!(el, PathEl::CurveTo(..)));
        assert!(
            has_curve,
            "Smooth circular polygon should produce at least one CurveTo"
        );
    }

    #[test]
    fn short_clean_diagonal_gain_keeps_hv_structure() {
        // A short section can numerically prefer a diagonal tangent while still
        // reducing editable point structure. Keep the H/V handle unless the
        // section is long enough to be visually meaningful.
        assert_eq!(diagonal_candidate_reason(4.80, 0.43, 71.4, false), None);
        assert_eq!(diagonal_candidate_reason(12.05, 1.07, 147.5, false), None);
    }

    #[test]
    fn longer_clean_diagonal_gain_can_override_snap() {
        // This mirrors the visible smooth curve case from the ampersand trace:
        // snapped H/V was much farther from the source outline, and the section
        // is long enough that the handle direction matters.
        assert_eq!(
            diagonal_candidate_reason(7.40, 1.87, 184.9, false),
            Some(DiagonalCandidateReason::Clean)
        );
    }

    #[test]
    fn large_visible_oversnap_can_override_at_corner_join() {
        // Corner-to-curve joins can need a diagonal handle even when they are
        // shorter than the broad clean-gain rule. Keep this limited to tight
        // fits so a loose diagonal candidate does not damage editable point
        // structure just because it has lower error than a snapped handle.
        assert_eq!(
            diagonal_candidate_reason(6.05, 1.15, 139.3, true),
            Some(DiagonalCandidateReason::Visible)
        );
        assert_eq!(
            diagonal_candidate_reason(5.21, 2.43, 192.3, true),
            Some(DiagonalCandidateReason::Visible)
        );
        assert_eq!(diagonal_candidate_reason(6.05, 1.15, 139.3, false), None);
        assert_eq!(
            diagonal_candidate_reason(7.09, 3.90, 231.8, true),
            Some(DiagonalCandidateReason::Visible)
        );
        assert_eq!(diagonal_candidate_reason(7.09, 4.10, 231.8, true), None);
    }

    #[test]
    fn tight_local_oversnap_can_override_without_join_context() {
        // App-style traces expose short smooth sections where the H/V snap
        // visibly pulls away from the raster even without adjacent line/corner
        // context. Allow only tight, clearly better diagonal fits.
        assert_eq!(
            diagonal_candidate_reason(6.03, 1.48, 114.3, false),
            Some(DiagonalCandidateReason::Clean)
        );
        assert_eq!(
            diagonal_candidate_reason(5.21, 1.19, 52.5, false),
            Some(DiagonalCandidateReason::Clean)
        );
        assert_eq!(diagonal_candidate_reason(5.21, 1.19, 52.5, true), None);
        assert_eq!(diagonal_candidate_reason(5.14, 1.60, 74.7, false), None);
        assert_eq!(diagonal_candidate_reason(4.20, 1.57, 58.2, false), None);
        assert_eq!(diagonal_candidate_reason(6.03, 2.10, 114.3, false), None);
    }

    #[test]
    fn adjacent_line_sections_allow_visible_oversnap_rescue() {
        let sections = vec![
            SectionInfo {
                is_line: true,
                raw: Vec::new(),
                smoothed: Vec::new(),
            },
            SectionInfo {
                is_line: false,
                raw: Vec::new(),
                smoothed: Vec::new(),
            },
            SectionInfo {
                is_line: false,
                raw: Vec::new(),
                smoothed: Vec::new(),
            },
            SectionInfo {
                is_line: false,
                raw: Vec::new(),
                smoothed: Vec::new(),
            },
        ];
        let split_points = vec![10, 20, 30, 40];
        let corner_set = HashSet::new();

        assert!(visible_oversnap_allowed_for_section(
            &sections,
            &split_points,
            1,
            &corner_set
        ));
        assert!(!visible_oversnap_allowed_for_section(
            &sections,
            &split_points,
            2,
            &corner_set
        ));
    }

    #[test]
    fn rejected_diagonal_near_miss_is_diagnostic_only() {
        assert_eq!(diagonal_candidate_reason(5.9, 3.4, 140.0, false), None);
        assert!(diagonal_candidate_near_miss(5.9, 3.4));
        assert!(!diagonal_candidate_near_miss(5.9, 5.0));
        assert!(!diagonal_candidate_near_miss(12.0, 9.0));
    }

    #[test]
    fn dense_staircase_filter_only_runs_on_overdense_contours() {
        let vertices: Vec<(f64, f64)> = (0..200)
            .map(|i| {
                let x = i as f64 * 4.0;
                let y = (i as f64 / 12.0).sin() * 24.0;
                (x, y)
            })
            .collect();
        let split_points: Vec<usize> = (0..200).step_by(5).collect();
        let mut alphas = vec![0.96; 200];
        alphas[50] = 0.99;

        let (filtered, removed) = filter_dense_staircase_corners(
            &split_points,
            &vertices,
            &alphas,
            0.8,
            130,
            vertices.len(),
        );

        assert!(removed > 0);
        assert!(filtered.len() < split_points.len());
        assert!(filtered.contains(&50));

        let (unchanged, low_density_removed) = filter_dense_staircase_corners(
            &split_points,
            &vertices,
            &alphas,
            0.8,
            20,
            vertices.len(),
        );

        assert_eq!(low_density_removed, 0);
        assert_eq!(unchanged, split_points);
    }

    #[test]
    fn final_outline_guard_repairs_major_rectilinear_miss() {
        let source = vec![(0.0, 0.0), (0.0, 120.0), (120.0, 120.0), (120.0, 0.0)];
        let mut bad = BezPath::new();
        bad.move_to(Point::new(0.0, 0.0));
        bad.curve_to(
            Point::new(80.0, 0.0),
            Point::new(120.0, 40.0),
            Point::new(120.0, 120.0),
        );
        bad.line_to(Point::new(120.0, 0.0));
        bad.push(PathEl::ClosePath);

        let mut diagnostics = TraceDiagnostics::default();
        validate_or_repair_final_outline_divergence(&mut bad, &source, &mut diagnostics);
        let (curves, lines) = count_path_segments(&bad);

        assert_eq!(diagnostics.final_outline_divergences, 1);
        assert_eq!(diagnostics.final_outline_repairs, 1);
        assert_eq!(curves, 0);
        assert!(lines >= 3);
    }

    #[test]
    fn final_outline_guard_refits_major_curved_miss() {
        let source: Vec<(f64, f64)> = (0..40)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / 40.0;
                (120.0 + 100.0 * angle.cos(), 120.0 + 80.0 * angle.sin())
            })
            .collect();
        let mut bad = BezPath::new();
        bad.move_to(Point::new(20.0, 20.0));
        bad.line_to(Point::new(220.0, 20.0));
        bad.line_to(Point::new(220.0, 220.0));
        bad.line_to(Point::new(20.0, 220.0));
        bad.push(PathEl::ClosePath);

        let mut diagnostics = TraceDiagnostics::default();
        validate_or_repair_final_outline_divergence(&mut bad, &source, &mut diagnostics);
        let (curves, _) = count_path_segments(&bad);
        let threshold = FINAL_DIVERGENCE_ABS_TOLERANCE
            .max(polygon_bbox_diagonal(&source) * FINAL_DIVERGENCE_REL_TOLERANCE);

        assert_eq!(diagnostics.final_outline_divergences, 1);
        assert_eq!(diagnostics.final_outline_repairs, 1);
        assert!(curves > 0);
        assert!(symmetric_path_deviation(&bad, &source) <= threshold);
    }

    #[test]
    fn final_source_backed_line_repair_converts_clear_line_span() {
        let source = vec![
            (0.0, 0.0),
            (0.0, 40.0),
            (0.0, 80.0),
            (0.0, 120.0),
            (120.0, 120.0),
            (120.0, 0.0),
        ];
        let mut path = BezPath::new();
        path.move_to(Point::new(0.0, 0.0));
        path.curve_to(
            Point::new(40.0, 5.0),
            Point::new(60.0, 115.0),
            Point::new(0.0, 120.0),
        );
        path.line_to(Point::new(120.0, 120.0));
        path.line_to(Point::new(120.0, 0.0));
        path.push(PathEl::ClosePath);

        let repairs = straighten_source_backed_curve_segments(&mut path, &source);
        let (curves, lines) = count_path_segments(&path);

        assert_eq!(repairs, 1);
        assert_eq!(curves, 0);
        assert!(lines >= 3);
    }

    #[test]
    fn near_linear_curve_cleanup_keeps_bowed_curve() {
        let mut path = BezPath::new();
        path.move_to(Point::new(0.0, 0.0));
        path.curve_to(
            Point::new(40.0, 3.0),
            Point::new(80.0, -3.0),
            Point::new(120.0, 0.0),
        );
        path.curve_to(
            Point::new(150.0, 80.0),
            Point::new(190.0, 80.0),
            Point::new(220.0, 0.0),
        );
        path.push(PathEl::ClosePath);

        let repairs = straighten_nearly_linear_curve_segments(&mut path);
        let (curves, lines) = count_path_segments(&path);

        assert_eq!(repairs, 1);
        assert_eq!(curves, 1);
        assert_eq!(lines, 1);
    }

    #[test]
    fn final_repair_curveifies_smooth_line_chain() {
        let mut path = BezPath::new();
        path.move_to(Point::new(100.0, 0.0));
        path.line_to(Point::new(96.0, 28.0));
        path.line_to(Point::new(82.0, 58.0));
        path.line_to(Point::new(58.0, 82.0));
        path.line_to(Point::new(28.0, 96.0));
        path.line_to(Point::new(0.0, 100.0));
        path.push(PathEl::ClosePath);

        let repairs = curveify_smooth_line_chains(&mut path);
        let (curves, lines) = count_path_segments(&path);

        assert_eq!(repairs, 1);
        assert!(curves > 0);
        assert!(lines < 5);
    }

    #[test]
    fn final_repair_curveify_keeps_rectilinear_chain() {
        let mut path = BezPath::new();
        path.move_to(Point::new(0.0, 0.0));
        path.line_to(Point::new(0.0, 100.0));
        path.line_to(Point::new(100.0, 100.0));
        path.line_to(Point::new(100.0, 0.0));
        path.push(PathEl::ClosePath);

        let repairs = curveify_smooth_line_chains(&mut path);
        let (curves, lines) = count_path_segments(&path);

        assert_eq!(repairs, 0);
        assert_eq!(curves, 0);
        assert_eq!(lines, 3);
    }
}
