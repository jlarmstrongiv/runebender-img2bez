// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Smooth-only curve fitting: all on-curve points at extrema with H/V handles.
//!
//! Every on-curve point sits at a local x or y extremum of the outline (or at
//! an inflection point). Handles extend horizontally from Y-extrema and
//! vertically from X-extrema, matching professional type design convention.

use kurbo::{BezPath, CubicBez, ParamCurve, PathEl, Point};

use super::polygon::Polygon;

/// Which axis this on-curve point's handles align to.
#[derive(Debug, Clone, Copy, PartialEq)]
enum HandleAxis {
    /// Handles extend horizontally (point is a Y-extremum: top or bottom).
    H,
    /// Handles extend vertically (point is an X-extremum: left or right).
    V,
}

/// A candidate on-curve point.
#[derive(Debug, Clone)]
struct OnCurve {
    index: usize,
    pos: Point,
    axis: HandleAxis,
}

/// Convert a polygon to a smooth-only BezPath.
pub fn polygon_to_smooth_bezpath(poly: &Polygon, accuracy: f64) -> BezPath {
    let n = poly.vertices.len();
    if n < 4 {
        // Too few vertices — return a minimal closed triangle to avoid panics.
        let mut path = BezPath::new();
        if n >= 3 {
            let pts: Vec<kurbo::Point> = poly
                .vertices
                .iter()
                .map(|&(x, y)| kurbo::Point::new(x, y))
                .collect();
            path.move_to(pts[0]);
            path.line_to(pts[1]);
            path.line_to(pts[2]);
            path.close_path();
        }
        return path;
    }

    let points: Vec<Point> = poly
        .vertices
        .iter()
        .map(|&(x, y)| Point::new(x, y))
        .collect();

    // Find on-curve point locations: extrema + inflection points.
    let mut oncurves = find_oncurve_points(&points);

    if oncurves.len() < 3 {
        // Not enough structure — fall back to simple closed polygon.
        let mut path = BezPath::new();
        path.move_to(points[0]);
        for p in &points[1..] {
            path.line_to(*p);
        }
        if points.len() >= 3 {
            path.close_path();
        }
        return path;
    }

    // Ensure consecutive on-curve points alternate H/V where possible.
    fix_alternation(&mut oncurves, &points);

    // Fit cubic bezier segments between consecutive on-curve points.
    let mut path = BezPath::new();
    path.move_to(oncurves[0].pos);

    for i in 0..oncurves.len() {
        let e0 = &oncurves[i];
        let e1 = &oncurves[(i + 1) % oncurves.len()];

        let segment_points = collect_segment(&points, e0.index, e1.index);
        let (c1, c2) = fit_hv_cubic(e0, e1, &segment_points, accuracy);

        path.push(PathEl::CurveTo(c1, c2, e1.pos));
    }

    path.close_path();
    path
}

// ============================================================================
// On-curve point detection
// ============================================================================

/// Find all on-curve points: local extrema + inflection points.
fn find_oncurve_points(points: &[Point]) -> Vec<OnCurve> {
    let n = points.len();
    let mut candidates: Vec<OnCurve> = Vec::new();

    // Pass 1: Find local extrema with a window of k=2 neighbors.
    // A point is a Y-extremum if it's the highest or lowest in its window.
    // A point is an X-extremum if it's the leftmost or rightmost.
    let k = 2;
    for i in 0..n {
        let curr = points[i];

        let mut is_y_max = true;
        let mut is_y_min = true;
        let mut is_x_max = true;
        let mut is_x_min = true;

        for d in 1..=k {
            let prev = points[(i + n - d) % n];
            let next = points[(i + d) % n];

            if prev.y > curr.y || next.y > curr.y {
                is_y_max = false;
            }
            if prev.y < curr.y || next.y < curr.y {
                is_y_min = false;
            }
            if prev.x > curr.x || next.x > curr.x {
                is_x_max = false;
            }
            if prev.x < curr.x || next.x < curr.x {
                is_x_min = false;
            }
        }

        // Must actually change direction (not just flat).
        let prev1 = points[(i + n - 1) % n];
        let next1 = points[(i + 1) % n];

        if (is_y_max && (curr.y > prev1.y || curr.y > next1.y))
            || (is_y_min && (curr.y < prev1.y || curr.y < next1.y))
        {
            candidates.push(OnCurve {
                index: i,
                pos: curr,
                axis: HandleAxis::H, // Y-extremum → horizontal handles
            });
        } else if (is_x_max && (curr.x > prev1.x || curr.x > next1.x))
            || (is_x_min && (curr.x < prev1.x || curr.x < next1.x))
        {
            candidates.push(OnCurve {
                index: i,
                pos: curr,
                axis: HandleAxis::V, // X-extremum → vertical handles
            });
        }
    }

    // Pass 2: Find inflection points (where curvature changes sign).
    let inflections = find_inflections(points);
    for idx in inflections {
        // Only add if not too close to an existing candidate.
        let too_close = candidates
            .iter()
            .any(|c| vertex_distance(c.index, idx, n) < 3);
        if !too_close {
            let p = points[idx];
            // Classify: use the dominant direction of travel at this point.
            let prev = points[(idx + n - 1) % n];
            let next = points[(idx + 1) % n];
            let dx = (next.x - prev.x).abs();
            let dy = (next.y - prev.y).abs();
            let axis = if dy > dx {
                HandleAxis::H // traveling vertically → horizontal handles
            } else {
                HandleAxis::V // traveling horizontally → vertical handles
            };
            candidates.push(OnCurve {
                index: idx,
                pos: p,
                axis,
            });
        }
    }

    // Sort by index around the contour.
    candidates.sort_by_key(|c| c.index);

    // Deduplicate: merge candidates within 2 vertices of each other.
    deduplicate(&mut candidates, n);

    candidates
}

/// Find inflection points: where the cross product of edge vectors changes sign.
fn find_inflections(points: &[Point]) -> Vec<usize> {
    let n = points.len();
    if n < 4 {
        return vec![];
    }

    // Compute cross products at each vertex.
    let crosses: Vec<f64> = (0..n)
        .map(|i| {
            let prev = points[(i + n - 1) % n];
            let curr = points[i];
            let next = points[(i + 1) % n];
            let e1x = curr.x - prev.x;
            let e1y = curr.y - prev.y;
            let e2x = next.x - curr.x;
            let e2y = next.y - curr.y;
            e1x * e2y - e1y * e2x
        })
        .collect();

    // Find sign changes: track the last nonzero cross product sign and
    // detect when it flips. This handles zero-crossings (straight sections
    // between two curves bending in opposite directions).
    let mut inflections = Vec::new();
    let mut last_nonzero_sign: Option<f64> = None;
    let mut last_nonzero_idx: usize = 0;

    for (i, &ci) in crosses.iter().enumerate() {
        if ci.abs() < 1e-6 {
            continue; // skip zero/near-zero (straight section)
        }

        if let Some(prev_sign) = last_nonzero_sign {
            if ci * prev_sign < 0.0 {
                // Sign changed! Place inflection at the midpoint between
                // the last nonzero and this one.
                let mid = if i >= last_nonzero_idx {
                    last_nonzero_idx + (i - last_nonzero_idx) / 2
                } else {
                    (last_nonzero_idx + (n - last_nonzero_idx + i) / 2) % n
                };
                inflections.push(mid);
            }
        }

        last_nonzero_sign = Some(ci);
        last_nonzero_idx = i;
    }

    inflections
}

/// Remove candidates that are too close together (within min_gap vertices).
fn deduplicate(candidates: &mut Vec<OnCurve>, n: usize) {
    if candidates.len() <= 4 {
        return;
    }

    let min_gap = 3; // at least 3 polygon vertices between on-curve points

    let mut keep = vec![true; candidates.len()];
    for i in 0..candidates.len() {
        if !keep[i] {
            continue;
        }
        let j = (i + 1) % candidates.len();
        if !keep[j] {
            continue;
        }
        if j == i {
            continue;
        }

        let gap = vertex_distance(candidates[i].index, candidates[j].index, n);
        if gap < min_gap {
            // Remove the one that's less significant: prefer extrema over inflections,
            // and larger deviations over smaller ones.
            keep[j] = false; // simple: keep the first, remove the second
        }
    }

    let mut idx = 0;
    candidates.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

/// Circular distance between two vertex indices.
fn vertex_distance(a: usize, b: usize, n: usize) -> usize {
    let forward = if b >= a { b - a } else { n - a + b };
    let backward = n - forward;
    forward.min(backward)
}

// ============================================================================
// Handle axis alternation
// ============================================================================

/// When two consecutive on-curve points have the same handle axis (both H or
/// both V), insert an additional point between them with the opposite axis.
/// Single pass only — no iteration to avoid performance issues.
fn fix_alternation(oncurves: &mut Vec<OnCurve>, points: &[Point]) {
    let n = points.len();
    let len = oncurves.len();
    if len < 2 {
        return;
    }

    let mut to_insert: Vec<(usize, OnCurve)> = Vec::new();

    for i in 0..len {
        let j = (i + 1) % len;
        if oncurves[i].axis == oncurves[j].axis {
            let mid_idx = midpoint_index(oncurves[i].index, oncurves[j].index, n);
            let opposite = match oncurves[i].axis {
                HandleAxis::H => HandleAxis::V,
                HandleAxis::V => HandleAxis::H,
            };
            let best = find_best_intermediate(points, mid_idx, opposite, n);

            // Only insert if it's actually between i and j (not duplicating).
            let gap = vertex_distance(oncurves[i].index, oncurves[j].index, n);
            if gap > 4 {
                to_insert.push((
                    j,
                    OnCurve {
                        index: best,
                        pos: points[best],
                        axis: opposite,
                    },
                ));
            }
        }
    }

    // Insert in reverse order to preserve indices.
    to_insert.sort_by(|a, b| b.0.cmp(&a.0));
    for (pos, point) in to_insert {
        let insert_at = pos.min(oncurves.len());
        oncurves.insert(insert_at, point);
    }

    // Re-sort by index.
    oncurves.sort_by_key(|c| c.index);

    // Final dedup — remove any that ended up too close.
    deduplicate(oncurves, n);
}

/// Find the midpoint index between two indices on a circular polygon.
fn midpoint_index(a: usize, b: usize, n: usize) -> usize {
    if b >= a {
        a + (b - a) / 2
    } else {
        (a + (n - a + b) / 2) % n
    }
}

/// Find the best vertex near target_idx for the given axis type.
/// Searches within ±search_radius vertices for the best extremum of the given type.
fn find_best_intermediate(
    points: &[Point],
    target_idx: usize,
    axis: HandleAxis,
    n: usize,
) -> usize {
    let search_radius = (n / 8).max(3);
    let mut best_idx = target_idx;
    let mut best_score = f64::MIN;

    for d in 0..=search_radius {
        for &sign in &[0isize, 1, -1] {
            let idx = if sign == 0 {
                target_idx
            } else {
                (target_idx as isize + sign * d as isize).rem_euclid(n as isize) as usize
            };

            let prev = points[(idx + n - 1) % n];
            let curr = points[idx];
            let next = points[(idx + 1) % n];

            // Score: how well does this vertex work as the given axis type?
            let score = match axis {
                HandleAxis::V => {
                    // Want X-extremum: curr.x should be max or min relative to neighbors.
                    let dx_prev = (curr.x - prev.x).abs();
                    let dx_next = (curr.x - next.x).abs();
                    dx_prev + dx_next
                }
                HandleAxis::H => {
                    // Want Y-extremum: curr.y should be max or min relative to neighbors.
                    let dy_prev = (curr.y - prev.y).abs();
                    let dy_next = (curr.y - next.y).abs();
                    dy_prev + dy_next
                }
            };

            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
    }

    best_idx
}

// ============================================================================
// Cubic fitting with H/V handle constraints
// ============================================================================

/// Collect polygon vertices between two on-curve indices (exclusive).
fn collect_segment(points: &[Point], from: usize, to: usize) -> Vec<Point> {
    let n = points.len();
    let mut result = Vec::new();
    let mut i = (from + 1) % n;
    while i != to {
        result.push(points[i]);
        i = (i + 1) % n;
    }
    result
}

/// Fit a cubic bezier with H/V handle constraints.
///
/// At each on-curve point, both handles extend along the same axis:
/// - HandleAxis::H → both handles are horizontal (y matches on-curve)
/// - HandleAxis::V → both handles are vertical (x matches on-curve)
///
/// The handle extends from the on-curve point toward the interior of the
/// segment, and on the other side toward the previous segment. Both handles
/// at each on-curve point are collinear (smooth point).
fn fit_hv_cubic(
    start: &OnCurve,
    end: &OnCurve,
    interior_points: &[Point],
    _accuracy: f64,
) -> (Point, Point) {
    let dx = end.pos.x - start.pos.x;
    let dy = end.pos.y - start.pos.y;
    let chord = (dx * dx + dy * dy).sqrt().max(1.0);

    // Handle direction signs: the outgoing handle from start extends
    // toward end, and the incoming handle at end extends toward start.
    let h0_sign = match start.axis {
        HandleAxis::H => dx.signum(), // horizontal toward end
        HandleAxis::V => dy.signum(), // vertical toward end
    };
    let h3_sign = match end.axis {
        HandleAxis::H => -dx.signum(), // horizontal back toward start
        HandleAxis::V => -dy.signum(), // vertical back toward start
    };

    // Avoid zero-length handles.
    let h0_sign = if h0_sign == 0.0 { 1.0 } else { h0_sign };
    let h3_sign = if h3_sign == 0.0 { -1.0 } else { h3_sign };

    // Grid search for optimal handle lengths.
    let mut best_h0 = chord / 3.0;
    let mut best_h3 = chord / 3.0;
    let mut best_err = f64::MAX;

    // Include the endpoints in error computation for better edge behavior.
    let all_targets: Vec<Point> = {
        let mut v = Vec::with_capacity(interior_points.len() + 2);
        v.push(start.pos);
        v.extend_from_slice(interior_points);
        v.push(end.pos);
        v
    };
    let fit_targets = if interior_points.is_empty() {
        &all_targets[..0] // no interior points — skip error computation
    } else {
        interior_points
    };

    // Coarse: 10% to 70% of chord in 10% steps (7x7 = 49 evaluations).
    for i in 1..=7 {
        let h0 = chord * i as f64 * 0.1;
        for j in 1..=7 {
            let h3 = chord * j as f64 * 0.1;
            let (c1, c2) = make_handles(start, end, h0 * h0_sign, h3 * h3_sign);
            let err = max_distance(start.pos, c1, c2, end.pos, fit_targets);
            if err < best_err {
                best_err = err;
                best_h0 = h0;
                best_h3 = h3;
            }
        }
    }

    // Fine: ±10% in 5% steps (5x5 = 25 evaluations).
    let ref_h0 = best_h0;
    let ref_h3 = best_h3;
    for di in -2..=2 {
        let h0 = ref_h0 * (1.0 + di as f64 * 0.05);
        if h0 <= 0.0 {
            continue;
        }
        for dj in -2..=2 {
            let h3 = ref_h3 * (1.0 + dj as f64 * 0.05);
            if h3 <= 0.0 {
                continue;
            }
            let (c1, c2) = make_handles(start, end, h0 * h0_sign, h3 * h3_sign);
            let err = max_distance(start.pos, c1, c2, end.pos, fit_targets);
            if err < best_err {
                best_err = err;
                best_h0 = h0;
                best_h3 = h3;
            }
        }
    }

    make_handles(start, end, best_h0 * h0_sign, best_h3 * h3_sign)
}

/// Build control points from on-curve positions and handle offsets.
fn make_handles(start: &OnCurve, end: &OnCurve, h0: f64, h3: f64) -> (Point, Point) {
    let c1 = match start.axis {
        HandleAxis::H => Point::new(start.pos.x + h0, start.pos.y),
        HandleAxis::V => Point::new(start.pos.x, start.pos.y + h0),
    };
    let c2 = match end.axis {
        HandleAxis::H => Point::new(end.pos.x + h3, end.pos.y),
        HandleAxis::V => Point::new(end.pos.x, end.pos.y + h3),
    };
    (c1, c2)
}

/// Maximum distance from any target point to the cubic bezier curve.
fn max_distance(p0: Point, p1: Point, p2: Point, p3: Point, targets: &[Point]) -> f64 {
    if targets.is_empty() {
        return 0.0;
    }

    let cubic = CubicBez::new(p0, p1, p2, p3);
    let mut max_dist = 0.0_f64;
    let samples = 16;

    for pt in targets {
        let mut min_d_sq = f64::MAX;
        for k in 0..=samples {
            let t = k as f64 / samples as f64;
            let curve_pt = cubic.eval(t);
            let d_sq = (curve_pt.x - pt.x).powi(2) + (curve_pt.y - pt.y).powi(2);
            min_d_sq = min_d_sq.min(d_sq);
        }
        max_dist = max_dist.max(min_d_sq.sqrt());
    }

    max_dist
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_has_four_extrema() {
        let n = 32;
        let points: Vec<Point> = (0..n)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                Point::new(50.0 + 40.0 * angle.cos(), 50.0 + 40.0 * angle.sin())
            })
            .collect();

        let oncurves = find_oncurve_points(&points);
        assert!(
            oncurves.len() >= 4,
            "Circle should have at least 4 on-curve points, got {}",
            oncurves.len()
        );

        // Should alternate H and V.
        for i in 0..oncurves.len() {
            let j = (i + 1) % oncurves.len();
            assert_ne!(
                oncurves[i].axis, oncurves[j].axis,
                "Consecutive on-curve points should alternate H/V"
            );
        }
    }

    #[test]
    fn smooth_bezpath_has_no_lines() {
        let poly = Polygon {
            vertices: vec![
                (50.0, 0.0),
                (75.0, 25.0),
                (100.0, 50.0),
                (75.0, 75.0),
                (50.0, 100.0),
                (25.0, 75.0),
                (0.0, 50.0),
                (25.0, 25.0),
            ],
            sign: 1,
        };

        let path = polygon_to_smooth_bezpath(&poly, 1.0);
        for el in path.elements() {
            assert!(
                !matches!(el, PathEl::LineTo(_)),
                "Smooth path should not contain LineTo segments"
            );
        }
    }

    #[test]
    fn s_curve_gets_inflection_point() {
        // S-shape: curves CCW (positive cross), then reverses to CW (negative cross).
        let points: Vec<Point> = vec![
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(40.0, 10.0), // turning left (CCW)
            Point::new(50.0, 25.0),
            Point::new(60.0, 40.0), // inflection: cross product sign changes here
            Point::new(70.0, 25.0), // turning right (CW)
            Point::new(80.0, 10.0),
            Point::new(100.0, 0.0),
            Point::new(120.0, 0.0),
        ];

        let inflections = find_inflections(&points);
        assert!(
            !inflections.is_empty(),
            "S-curve should have at least one inflection point"
        );
    }
}
