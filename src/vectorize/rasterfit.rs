// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Raster-loss refinement of fitted contours.
//!
//! The typefit pipeline fits curves to the extracted iso-contour — a
//! boundary-sample objective. This module re-scores candidate outlines
//! directly against the source grayscale, the way differentiable vector
//! graphics systems (diffvg) do, using the prefilter approximation: near
//! the outline, a pixel's ink coverage is a linear ramp in its signed
//! distance to the path. The initial outline is already sub-pixel
//! accurate, so no autodiff is needed — the few remaining continuous
//! degrees of freedom are solved by golden-section search on the band
//! loss.
//!
//! Type-design structure is preserved by construction: handle DIRECTIONS
//! never change (H/V handles stay exactly H/V), on-curve points never
//! move, and corner/extremum/tangent joints are never touched. Two
//! refinements run, gated by `TracingConfig::refine_raster`:
//!
//! 1. **Merge.** Adjacent same-turning cubics whose shared joint was
//!    created by fit subdivision (kind `Inflection`) are replaced by one
//!    cubic when the refined single cubic reproduces the raster nearly as
//!    well — the single long tense cubic a designer draws on bowed
//!    diagonals, instead of two timid ones.
//! 2. **Polish.** Each remaining cubic's two handle lengths are
//!    re-optimized against the raster band loss, replacing the fit to the
//!    (smoothed) iso-contour with a fit to the actual image.

use image::GrayImage;
use kurbo::{Point, Vec2};

use super::typefit::{FittedContour, SplitKind};

/// Half-width (px) of the pixel band around the outline scored by the loss.
const BAND_RADIUS: f64 = 2.0;

/// Handle-length search range as fractions of the chord. The lower bound
/// avoids degenerate handles; the upper bound allows the strong tension of
/// squarish bowls (~0.9) with margin, while still excluding loops.
const MIN_HANDLE_FRAC: f64 = 0.02;
const MAX_HANDLE_FRAC: f64 = 1.1;

/// Golden-section iterations per line search (interval shrinks to ~4e-4
/// of the range) and coordinate-descent sweeps over the search directions.
const GOLDEN_ITERS: usize = 16;
const DESCENT_SWEEPS: usize = 2;

/// Merge acceptance. A merge is accepted when the optimized single cubic
/// either (a) reproduces the raster well in absolute terms — band loss at
/// most MERGE_ABS_OK, the "a designer would draw one cubic here" signal —
/// or (b) loses almost nothing relative to the RE-OPTIMIZED two-cubic
/// pair it replaces (factor + floor). Comparing against the re-optimized
/// pair keeps the relative test fair; without it every candidate looks
/// good simply because the single cubic was optimized and the pair was
/// not. The absolute test is what matters in practice: references keep a
/// pair only where one cubic visibly cannot make the shape (measured
/// merged losses: good merges 0.01-0.04, bad ones 0.06+).
const MERGE_ABS_OK: f64 = 0.04;
const MERGE_LOSS_FACTOR: f64 = 1.3;
const MERGE_LOSS_FLOOR: f64 = 1e-3;

/// Polish dead-band: leave a cubic alone unless its current band loss is
/// at least POLISH_MIN_BASE_LOSS, optimization reduces it to
/// POLISH_MIN_GAIN of that or less, AND the result actually fits the
/// raster (at most POLISH_RESULT_MAX). The first two guards skip handles
/// the contour fit already placed well (perturbing them ripples through
/// harmonization and can tip near-axis handles off-axis); the last skips
/// mis-segmented sections where no handle length can fix the fit and
/// polish would just shuffle handles around the misfit.
const POLISH_MIN_BASE_LOSS: f64 = 0.02;
const POLISH_MIN_GAIN: f64 = 0.7;
const POLISH_RESULT_MAX: f64 = 0.02;

/// Never merge a pair whose combined turn exceeds this (radians, ~100°):
/// one cubic segment per quadrant is the unit type designers draw in.
const MERGE_MAX_TURN: f64 = 1.75;

/// Segments turning less than this (radians) are direction-ambiguous;
/// they may merge with either turn sign.
const TURN_SIGN_MIN: f64 = 0.05;

/// The source image as an ink-coverage field, sampled in the same y-up
/// pixel space the contours live in.
pub(crate) struct RasterTarget {
    /// Row-major (y-down) coverage in [0, 1]; 1 = full ink.
    cov: Vec<f32>,
    w: usize,
    h: usize,
}

impl RasterTarget {
    pub(crate) fn new(img: &GrayImage, invert: bool) -> Self {
        let (w, h) = img.dimensions();
        let (mut lo, mut hi) = (255u8, 0u8);
        for p in img.pixels() {
            lo = lo.min(p.0[0]);
            hi = hi.max(p.0[0]);
        }
        let range = ((hi as f32) - (lo as f32)).max(1.0);
        let cov = img
            .pixels()
            .map(|p| {
                // Dark = ink by default (matching the threshold convention).
                let c = ((hi as f32) - (p.0[0] as f32)) / range;
                if invert { 1.0 - c } else { c }
            })
            .collect();
        Self {
            cov,
            w: w as usize,
            h: h as usize,
        }
    }

    /// Bilinear coverage at a y-up point (pixel centers at integer + 0.5).
    fn coverage(&self, x: f64, y_up: f64) -> f64 {
        let u = x - 0.5;
        let v = (self.h as f64 - y_up) - 0.5;
        let x0 = u.floor();
        let y0 = v.floor();
        let fx = u - x0;
        let fy = v - y0;
        let at = |ix: f64, iy: f64| -> f64 {
            let ix = (ix.max(0.0) as usize).min(self.w - 1);
            let iy = (iy.max(0.0) as usize).min(self.h - 1);
            self.cov[iy * self.w + ix] as f64
        };
        let c00 = at(x0, y0);
        let c10 = at(x0 + 1.0, y0);
        let c01 = at(x0, y0 + 1.0);
        let c11 = at(x0 + 1.0, y0 + 1.0);
        c00 * (1.0 - fx) * (1.0 - fy)
            + c10 * fx * (1.0 - fy)
            + c01 * (1.0 - fx) * fy
            + c11 * fx * fy
    }
}

/// A pixel-center sample in the loss band.
struct BandPt {
    p: Point,
    /// Source coverage at this pixel.
    src: f64,
    /// Signed distance to the FIXED neighbor geometry (segments adjacent
    /// to the one being optimized). Near a joint the nearest outline may
    /// be a neighbor, not the candidate; the loss takes whichever is
    /// closer. ±infinity magnitude when no neighbor is nearby.
    fixed_sd: f64,
}

/// Refine a fitted contour against the source raster. See module docs.
pub(super) fn refine_contour(mut c: FittedContour, rt: &RasterTarget) -> FittedContour {
    if c.segs.len() < 2 {
        return c;
    }
    let debug = std::env::var("IMG2BEZ_DEBUG_TYPEFIT").is_ok();
    let ink_left = match ink_is_left(rt, &c) {
        Some(side) => side,
        None => return c, // boundary band carries no usable gradient
    };

    // Pass 1: merge fitter-created joints where one cubic suffices.
    loop {
        let n = c.segs.len();
        if n < 3 {
            break;
        }
        let polys = all_polylines(&c);
        let mut merged_any = false;
        for i in 0..n {
            let p = (i + n - 1) % n;
            if c.is_line[p] || c.is_line[i] || c.joint_kind[i] != SplitKind::Inflection {
                continue;
            }
            // Same turn direction required (merging across a genuine
            // inflection would erase real structure); near-straight
            // segments are direction-ambiguous and may merge either way.
            let tp = poly_turn(&polys[p]);
            let ti = poly_turn(&polys[i]);
            if tp * ti < 0.0 && tp.abs() > TURN_SIGN_MIN && ti.abs() > TURN_SIGN_MIN {
                continue;
            }
            if (tp + ti).abs() > MERGE_MAX_TURN {
                continue;
            }
            let a = c.segs[p][0];
            let b = c.segs[i][3];
            let u0 = c.segs[p][1] - a;
            let u1 = c.segs[i][2] - b;
            if u0.hypot() < 1e-9 || u1.hypot() < 1e-9 {
                continue;
            }
            let mut region = polys[p].clone();
            region.extend_from_slice(&polys[i][1..]);
            let fixed = [&polys[(p + n - 1) % n], &polys[(i + 1) % n]];
            let band = collect_band(rt, &region, &fixed);
            if band.len() < 16 {
                continue;
            }
            let loss_pair = band_loss(&band, &region, ink_left);
            let chord = (b - a).hypot();
            let init = chord / 3.0;
            let (merged, loss_merged) = optimize_handles(
                a,
                u0.normalize(),
                u1.normalize(),
                b,
                (init, init),
                &band,
                ink_left,
                &[],
                &[],
            );
            // Fair baseline: give the pair the same optimization budget
            // (handle lengths only, shared joint and directions fixed).
            let joint = c.segs[i][0];
            let u1p = c.segs[p][2] - joint;
            let u0i = c.segs[i][1] - joint;
            let loss_pair = if u1p.hypot() < 1e-9 || u0i.hypot() < 1e-9 {
                loss_pair
            } else {
                let (sp, _) = optimize_handles(
                    a,
                    u0.normalize(),
                    u1p.normalize(),
                    joint,
                    (u0.hypot(), u1p.hypot()),
                    &band,
                    ink_left,
                    &[],
                    &polys[i],
                );
                let poly_p = sample_cubic(&sp);
                let (_, loss_pair_opt) = optimize_handles(
                    joint,
                    u0i.normalize(),
                    u1.normalize(),
                    b,
                    (u0i.hypot(), u1.hypot()),
                    &band,
                    ink_left,
                    &poly_p,
                    &[],
                );
                loss_pair.min(loss_pair_opt)
            };
            let accept = loss_merged <= MERGE_ABS_OK
                || loss_merged <= MERGE_LOSS_FACTOR * loss_pair + MERGE_LOSS_FLOOR;
            if debug {
                eprintln!(
                    "    rasterfit: {} merge at ({:.1}, {:.1}) pair_opt={:.5} merged={:.5}",
                    if accept { "ACCEPT" } else { "reject" },
                    c.segs[i][0].x,
                    c.segs[i][0].y,
                    loss_pair,
                    loss_merged
                );
            }
            if accept {
                c.segs[p] = merged;
                c.segs.remove(i);
                c.is_line.remove(i);
                c.joint_kind.remove(i);
                merged_any = true;
                break;
            }
        }
        if !merged_any {
            break;
        }
    }

    // Pass 2: polish handle lengths of every remaining cubic.
    let n = c.segs.len();
    let polys = all_polylines(&c);
    for i in 0..n {
        if c.is_line[i] {
            continue;
        }
        let seg = c.segs[i];
        let u0 = seg[1] - seg[0];
        let u1 = seg[2] - seg[3];
        if u0.hypot() < 1e-9 || u1.hypot() < 1e-9 {
            continue;
        }
        let fixed = [&polys[(i + n - 1) % n], &polys[(i + 1) % n]];
        let band = collect_band(rt, &polys[i], &fixed);
        if band.len() < 16 {
            continue;
        }
        let base = band_loss(&band, &polys[i], ink_left);
        if base < POLISH_MIN_BASE_LOSS {
            continue; // already fits the raster well: leave it alone
        }
        let (opt, loss) = optimize_handles(
            seg[0],
            u0.normalize(),
            u1.normalize(),
            seg[3],
            (u0.hypot(), u1.hypot()),
            &band,
            ink_left,
            &[],
            &[],
        );
        if loss <= POLISH_MIN_GAIN * base && loss <= POLISH_RESULT_MAX {
            if debug {
                eprintln!(
                    "    rasterfit: polish seg at ({:.1}, {:.1}) loss {:.5} -> {:.5}",
                    seg[0].x, seg[0].y, base, loss
                );
            }
            c.segs[i] = opt;
        }
    }
    c
}

/// Which side of the travel direction the ink is on, determined by
/// sampling coverage on both sides of the initial outline. None when the
/// two sides are indistinguishable.
fn ink_is_left(rt: &RasterTarget, c: &FittedContour) -> Option<bool> {
    let mut left = 0.0;
    let mut right = 0.0;
    for seg in &c.segs {
        for k in 1..4 {
            let t = k as f64 * 0.25;
            let p = cubic_pt(seg, t);
            let d = cubic_deriv(seg, t);
            if d.hypot() < 1e-9 {
                continue;
            }
            let nrm = Vec2::new(-d.y, d.x) * (1.0 / d.hypot());
            for off in [0.75, 1.5] {
                left += rt.coverage(p.x + nrm.x * off, p.y + nrm.y * off);
                right += rt.coverage(p.x - nrm.x * off, p.y - nrm.y * off);
            }
        }
    }
    if (left - right).abs() < 1e-6 {
        return None;
    }
    Some(left > right)
}

/// Sampled polyline for each segment (2 points for lines).
fn all_polylines(c: &FittedContour) -> Vec<Vec<Point>> {
    c.segs
        .iter()
        .zip(&c.is_line)
        .map(|(seg, &line)| {
            if line {
                vec![seg[0], seg[3]]
            } else {
                sample_cubic(seg)
            }
        })
        .collect()
}

fn cubic_pt(seg: &[Point; 4], t: f64) -> Point {
    let mt = 1.0 - t;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * t;
    let b2 = 3.0 * mt * t * t;
    let b3 = t * t * t;
    Point::new(
        b0 * seg[0].x + b1 * seg[1].x + b2 * seg[2].x + b3 * seg[3].x,
        b0 * seg[0].y + b1 * seg[1].y + b2 * seg[2].y + b3 * seg[3].y,
    )
}

fn cubic_deriv(seg: &[Point; 4], t: f64) -> Vec2 {
    let mt = 1.0 - t;
    (seg[1] - seg[0]) * (3.0 * mt * mt)
        + (seg[2] - seg[1]) * (6.0 * mt * t)
        + (seg[3] - seg[2]) * (3.0 * t * t)
}

fn sample_cubic(seg: &[Point; 4]) -> Vec<Point> {
    let chord = (seg[3] - seg[0]).hypot();
    let n = ((chord / 3.0) as usize).clamp(8, 64);
    (0..=n)
        .map(|k| cubic_pt(seg, k as f64 / n as f64))
        .collect()
}

/// Total signed turn (radians) along a polyline.
fn poly_turn(poly: &[Point]) -> f64 {
    let mut s = 0.0;
    for w in poly.windows(3) {
        let u = w[1] - w[0];
        let v = w[2] - w[1];
        s += u.cross(v).atan2(u.dot(v));
    }
    s
}

/// Signed distance (positive left of travel) from `p` to a polyline.
fn signed_dist(p: Point, poly: &[Point]) -> f64 {
    let mut best_d2 = f64::INFINITY;
    let mut best_sign = 1.0;
    for w in poly.windows(2) {
        let a = w[0];
        let ab = w[1] - a;
        let len2 = ab.dot(ab);
        if len2 < 1e-18 {
            continue;
        }
        let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
        let proj = a + ab * t;
        let d2 = (p - proj).hypot2();
        if d2 < best_d2 {
            best_d2 = d2;
            best_sign = if ab.cross(p - a) >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    best_sign * best_d2.sqrt()
}

/// Pixel-center samples within BAND_RADIUS of `region`, with their source
/// coverage and the signed distance to the fixed neighbor polylines.
/// Membership comes from the INITIAL geometry and is reused across all
/// candidate evaluations, so losses are directly comparable.
fn collect_band(rt: &RasterTarget, region: &[Point], fixed: &[&Vec<Point>]) -> Vec<BandPt> {
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for q in region {
        x0 = x0.min(q.x);
        y0 = y0.min(q.y);
        x1 = x1.max(q.x);
        y1 = y1.max(q.y);
    }
    let ix0 = ((x0 - BAND_RADIUS).floor() as i64).max(0);
    let iy0 = ((y0 - BAND_RADIUS).floor() as i64).max(0);
    let ix1 = ((x1 + BAND_RADIUS).ceil() as i64).min(rt.w as i64 - 1);
    let iy1 = ((y1 + BAND_RADIUS).ceil() as i64).min(rt.h as i64 - 1);
    if ix1 < ix0 || iy1 < iy0 {
        return Vec::new();
    }
    let bw = (ix1 - ix0 + 1) as usize;
    let bh = (iy1 - iy0 + 1) as usize;

    // Cheap prefilter: stamp squares around the region points, then test
    // only stamped pixels precisely. Avoids a full bbox × polyline scan.
    let stamp_r = BAND_RADIUS.ceil() as i64 + 2;
    let mut mask = vec![false; bw * bh];
    for q in region {
        let cx = q.x.floor() as i64;
        let cy = q.y.floor() as i64;
        for gy in (cy - stamp_r).max(iy0)..=(cy + stamp_r).min(iy1) {
            for gx in (cx - stamp_r).max(ix0)..=(cx + stamp_r).min(ix1) {
                mask[(gy - iy0) as usize * bw + (gx - ix0) as usize] = true;
            }
        }
    }

    let mut band = Vec::new();
    for gy in iy0..=iy1 {
        for gx in ix0..=ix1 {
            if !mask[(gy - iy0) as usize * bw + (gx - ix0) as usize] {
                continue;
            }
            let p = Point::new(gx as f64 + 0.5, gy as f64 + 0.5);
            let sd = signed_dist(p, region);
            if sd.abs() > BAND_RADIUS {
                continue;
            }
            let mut fixed_sd = f64::INFINITY;
            for f in fixed {
                let s = signed_dist(p, f);
                if s.abs() < fixed_sd.abs() {
                    fixed_sd = s;
                }
            }
            band.push(BandPt {
                p,
                src: rt.coverage(p.x, p.y),
                fixed_sd,
            });
        }
    }
    band
}

/// Mean squared coverage error of a candidate polyline over the band,
/// with coverage predicted by the linear-ramp (prefilter) approximation.
fn band_loss(band: &[BandPt], candidate: &[Point], ink_left: bool) -> f64 {
    if band.is_empty() {
        return 0.0;
    }
    let mut s = 0.0;
    for bp in band {
        let sd_c = signed_dist(bp.p, candidate);
        let sd = if bp.fixed_sd.abs() < sd_c.abs() {
            bp.fixed_sd
        } else {
            sd_c
        };
        let toward_ink = if ink_left { sd } else { -sd };
        let pred = (0.5 + toward_ink).clamp(0.0, 1.0);
        let e = pred - bp.src;
        s += e * e;
    }
    s / band.len() as f64
}

/// Find the band-loss-minimizing handle lengths for a cubic with fixed
/// endpoints and fixed handle directions (`u0` from the start point, `u1`
/// from the end point), by golden-section coordinate descent.
///
/// `prefix`/`suffix` are fixed polylines evaluated as part of the
/// candidate (used when optimizing one half of a pair while the other
/// half stays put); pass empty slices when the cubic stands alone.
#[allow(clippy::too_many_arguments)] // geometric context, not config
fn optimize_handles(
    a: Point,
    u0: Vec2,
    u1: Vec2,
    b: Point,
    init: (f64, f64),
    band: &[BandPt],
    ink_left: bool,
    prefix: &[Point],
    suffix: &[Point],
) -> ([Point; 4], f64) {
    let chord = (b - a).hypot();
    let lo = chord * MIN_HANDLE_FRAC;
    let hi = chord * MAX_HANDLE_FRAC;
    let eval = |alpha: f64, beta: f64| -> f64 {
        let seg = [a, a + u0 * alpha, b + u1 * beta, b];
        let pts = sample_cubic(&seg);
        if prefix.is_empty() && suffix.is_empty() {
            return band_loss(band, &pts, ink_left);
        }
        // Duplicate joint points at the seams are harmless: zero-length
        // windows are skipped by signed_dist.
        let mut cand = Vec::with_capacity(prefix.len() + pts.len() + suffix.len());
        cand.extend_from_slice(prefix);
        cand.extend_from_slice(&pts);
        cand.extend_from_slice(suffix);
        band_loss(band, &cand, ink_left)
    };
    let mut alpha = init.0.clamp(lo, hi);
    let mut beta = init.1.clamp(lo, hi);
    for _ in 0..DESCENT_SWEEPS {
        // On arcs the loss forms a narrow valley along alpha + beta ≈
        // const, where axis-aligned descent stalls — so search the
        // mean/difference directions first, then the individual axes.
        let d = (alpha - beta) * 0.5;
        let m = golden_min(
            |m| eval((m + d).clamp(lo, hi), (m - d).clamp(lo, hi)),
            lo,
            hi,
        );
        alpha = (m + d).clamp(lo, hi);
        beta = (m - d).clamp(lo, hi);
        let m = (alpha + beta) * 0.5;
        let span = hi - lo;
        let d = golden_min(
            |d| eval((m + d).clamp(lo, hi), (m - d).clamp(lo, hi)),
            -span,
            span,
        );
        beta = (m - d).clamp(lo, hi);
        alpha = golden_min(|x| eval(x, beta), lo, hi);
        beta = golden_min(|x| eval(alpha, x), lo, hi);
    }
    let seg = [a, a + u0 * alpha, b + u1 * beta, b];
    (seg, eval(alpha, beta))
}

/// Golden-section search for the minimum of `f` on [lo, hi].
fn golden_min(mut f: impl FnMut(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    const INV_PHI: f64 = 0.618_033_988_749_894_8;
    let mut x1 = hi - (hi - lo) * INV_PHI;
    let mut x2 = lo + (hi - lo) * INV_PHI;
    let mut f1 = f(x1);
    let mut f2 = f(x2);
    for _ in 0..GOLDEN_ITERS {
        if f1 <= f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - (hi - lo) * INV_PHI;
            f1 = f(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + (hi - lo) * INV_PHI;
            f2 = f(x2);
        }
    }
    if f1 <= f2 { x1 } else { x2 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn disk_image(w: u32, h: u32, cx: f64, cy: f64, r: f64) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let d = ((x as f64 + 0.5 - cx).powi(2) + (y as f64 + 0.5 - cy).powi(2)).sqrt();
            let v = ((d - r + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
            Luma([v])
        })
    }

    #[test]
    fn coverage_matches_disk_interior_and_exterior() {
        let img = disk_image(64, 64, 32.0, 32.0, 20.0);
        let rt = RasterTarget::new(&img, false);
        // y-up center of the disk.
        assert!(rt.coverage(32.0, 32.0) > 0.99, "disk center should be ink");
        assert!(rt.coverage(2.0, 2.0) < 0.01, "far corner is background");
        // On the boundary the AA ramp should give ~half coverage.
        let edge = rt.coverage(32.0 + 20.0, 32.0);
        assert!(
            (0.25..=0.75).contains(&edge),
            "boundary coverage {edge} should be mid-ramp"
        );
    }

    #[test]
    fn signed_dist_sign_follows_travel_direction() {
        let poly = vec![Point::new(0.0, 0.0), Point::new(10.0, 0.0)];
        assert!(signed_dist(Point::new(5.0, 1.0), &poly) > 0.0);
        assert!(signed_dist(Point::new(5.0, -1.0), &poly) < 0.0);
        assert!((signed_dist(Point::new(5.0, 2.0), &poly) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn optimize_recovers_circle_handle_length() {
        // Quarter arc of a r=20 disk: the optimal cubic handle length is
        // ~0.5523 * r. Build the band from the true image and check the
        // optimizer lands near it from a poor initialization.
        let img = disk_image(64, 64, 32.0, 32.0, 20.0);
        let rt = RasterTarget::new(&img, false);
        // Quarter from (52, 32) to (32, 52) in y-up coords, CCW: ink on
        // the left of travel.
        let a = Point::new(52.0, 32.0);
        let b = Point::new(32.0, 52.0);
        let u0 = Vec2::new(0.0, 1.0);
        let u1 = Vec2::new(1.0, 0.0);
        let k = 0.5523 * 20.0;
        let true_seg = [a, a + u0 * k, b + u1 * k, b];
        let band = collect_band(&rt, &sample_cubic(&true_seg), &[]);
        assert!(band.len() > 50, "band should cover the arc");
        let (seg, loss) = optimize_handles(a, u0, u1, b, (3.0, 3.0), &band, true, &[], &[]);
        let alpha = (seg[1] - seg[0]).hypot();
        let beta = (seg[2] - seg[3]).hypot();
        assert!(
            (alpha - k).abs() < 1.2 && (beta - k).abs() < 1.2,
            "handles ({alpha:.2}, {beta:.2}) should approach {k:.2}, loss {loss:.5}"
        );
    }
}
