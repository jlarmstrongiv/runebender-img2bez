//! Corner and extrema detection with minimal Bezier curve fitting from an optimal polygon.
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
const FINAL_DIVERGENCE_REL_TOLERANCE: f64 = 0.035;
const FINAL_PATH_LINE_SAMPLE_STEP: f64 = 6.0;
const FINAL_PATH_CURVE_SAMPLES: usize = 64;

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
const DIAGONAL_TANGENT_VISIBLE_SNAPPED_ERR: f64 = 6.0;
const DIAGONAL_TANGENT_VISIBLE_GAIN: f64 = 2.0;
const DIAGONAL_TANGENT_VISIBLE_MAX_ERR: f64 = 5.0;
const DIAGONAL_TANGENT_VISIBLE_MIN_CHORD: f64 = 220.0;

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
pub fn polygon_to_bezpath(poly: &Polygon, params: &CurveParams) -> BezPath {
    polygon_to_bezpath_with_diagnostics(poly, params).0
}

/// Convert a polygon to a BezPath and report post-fit validation counters.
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

    // Find corner indices (sharp turns).
    let corners: Vec<usize> = (0..m).filter(|&j| alphas[j] >= params.alphamax).collect();

    // Find curvature transitions: where the polygon changes from
    // straight (alpha ≈ 0) to curved or vice versa. These are
    // the natural split points at stem/crossbar boundaries.
    let transition_threshold = if m >= COMPLEX_CONTOUR_MIN_VERTICES {
        COMPLEX_CONTOUR_TRANSITION_THRESHOLD
    } else {
        CURVATURE_TRANSITION_THRESHOLD
    };
    let transitions = find_curvature_transitions(&alphas, transition_threshold);

    // Build split points: corners + ALL transitions.
    // Corners and transitions serve different structural purposes:
    // corners mark sharp angular changes, transitions mark where
    // straight sections meet curved sections. Both are needed even
    // when they're near each other (e.g., a chamfered corner adjacent
    // to a stem/curve boundary).
    let corner_set: HashSet<usize> = corners.iter().copied().collect();
    let mut base_splits: Vec<usize> = corners
        .iter()
        .copied()
        .chain(transitions.iter().copied())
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
        for &ci in &corners {
            eprintln!(
                "    corner[{}] = ({:.1}, {:.1})  alpha={:.3}",
                ci, v[ci].0, v[ci].1, alphas[ci]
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

    // Pass 0: remove false-corner clusters (staircase artifacts from low alphamax).
    // Moderate corners with very short sections on both sides are suppressed.
    let mut split_points = filter_false_corners(&split_points, v, &alphas, params.alphamax);

    if split_points.is_empty() {
        let smoothed = laplacian_smooth(v, params.smooth_iterations, true);
        return (
            fit_smooth_closed(&smoothed, params.accuracy),
            TraceDiagnostics::default(),
        );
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
    split_long_curve_sections(&mut sections, &mut split_points, m, debug_splits);
    num_splits = split_points.len();

    // Pass 2: emit path elements.
    let mut path = BezPath::new();
    let mut diagnostics = TraceDiagnostics::default();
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
                corner_set.contains(&split_points[si]) || corner_set.contains(&end_idx);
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

    // Snap nearly-H/V lines to exact H/V, and merge consecutive
    // collinear lines into single lines.
    snap_and_merge_lines(&mut path);
    validate_final_outline_divergence(&path, v, &mut diagnostics);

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
        for k in 1..n - 1 {
            let ex = segment[k].0 - p0.0;
            let ey = segment[k].1 - p0.1;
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
) {
    let mut new_sections: Vec<SectionInfo> = Vec::new();
    let mut new_split_points: Vec<usize> = Vec::new();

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

        if chord < PASS15_MIN_SECTION_CHORD || n < PASS15_MIN_CURVE_POINTS + 4 {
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
            while end < n && collinear_deviation(&sm[i..=end]) <= PASS15_STRAIGHT_TOLERANCE {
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

        if best_chord < PASS15_MIN_STRAIGHT_CHORD {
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
        if adj_chord < PASS15_MIN_STRAIGHT_CHORD {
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
            let first_is_short = adj_start < PASS15_SHORT_SUBSECTION;
            let last_is_short = n - adj_end <= PASS15_SHORT_SUBSECTION;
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
                            "      final near-miss rejected p0=({:.1},{:.1}) p3=({:.1},{:.1}) chord={:.1} snapped_err={:.2} candidate_err={:.2} gain={:.2} u0=({:.3},{:.3}) u1=({:.3},{:.3})",
                            p0.x,
                            p0.y,
                            p3.x,
                            p3.y,
                            chord,
                            snapped.err,
                            candidate.err,
                            snapped.err - candidate.err,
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

fn split_cubic_segment(
    segment: (Point, Point, Point, Point),
    t: f64,
) -> ((Point, Point, Point, Point), (Point, Point, Point, Point)) {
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

fn validate_final_outline_divergence(
    path: &BezPath,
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
            "  final-validate dev={:.1} threshold={:.1}",
            final_deviation, threshold,
        );
    }

    if final_deviation > threshold {
        diagnostics.final_outline_divergences += 1;
    }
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
    ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).sqrt()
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

    // Smooth alphas with a 5-vertex cyclic moving average.
    let smoothed: Vec<f64> = (0..m)
        .map(|j| {
            let mut sum = 0.0;
            for k in 0..5 {
                sum += alphas[(j + m - 2 + k) % m];
            }
            sum / 5.0
        })
        .collect();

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
        let path = polygon_to_bezpath(&poly, &CurveParams::default());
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
        let path = polygon_to_bezpath(&poly, &CurveParams::default());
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
        let path = polygon_to_bezpath(&poly, &CurveParams::default());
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
        // Corner-to-curve joins can need a diagonal outgoing handle even when
        // the improvement is smaller than the broad clean-gain rule.
        assert_eq!(
            diagonal_candidate_reason(7.09, 4.54, 231.8, true),
            Some(DiagonalCandidateReason::Visible)
        );
        assert_eq!(diagonal_candidate_reason(7.09, 4.54, 231.8, false), None);
    }

    #[test]
    fn rejected_diagonal_near_miss_is_diagnostic_only() {
        assert_eq!(diagonal_candidate_reason(5.9, 3.4, 140.0, false), None);
        assert!(diagonal_candidate_near_miss(5.9, 3.4));
        assert!(!diagonal_candidate_near_miss(5.9, 5.0));
        assert!(!diagonal_candidate_near_miss(12.0, 9.0));
    }

    #[test]
    fn final_outline_guard_flags_major_right_angle_miss_without_replacing_path() {
        let source = vec![(0.0, 0.0), (0.0, 120.0), (120.0, 120.0)];
        let mut bad = BezPath::new();
        bad.move_to(Point::new(0.0, 0.0));
        bad.curve_to(
            Point::new(80.0, 0.0),
            Point::new(120.0, 40.0),
            Point::new(120.0, 120.0),
        );
        bad.push(PathEl::ClosePath);

        let mut diagnostics = TraceDiagnostics::default();
        let original_elements = bad.elements().to_vec();
        validate_final_outline_divergence(&bad, &source, &mut diagnostics);

        assert_eq!(diagnostics.final_outline_divergences, 1);
        assert_eq!(bad.elements(), original_elements.as_slice());
    }
}
