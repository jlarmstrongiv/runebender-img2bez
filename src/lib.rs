// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! img2bez: bitmap image → font-ready bezier contours.
//!
//! Traces bitmap glyphs into clean cubic bezier paths
//! suitable for font editors and compilation pipelines.
//!
//! # Example
//!
//! ```no_run
//! use img2bez::{trace, TracingConfig};
//! use std::path::Path;
//!
//! let config = TracingConfig::default();
//! let result = trace(Path::new("glyph.png"), &config)?;
//! // result.paths contains Vec<kurbo::BezPath>
//! # Ok::<(), img2bez::TraceError>(())
//! ```
//!
//! # Debug environment variables
//!
//! | Variable                      | Effect                                           |
//! |-------------------------------|--------------------------------------------------|
//! | `IMG2BEZ_DEBUG_BITMAP`        | Save thresholded bitmap as `debug_threshold.png` |
//! | `IMG2BEZ_DEBUG_PIXELS`        | Print raw pixel contour stats                   |
//! | `IMG2BEZ_DEBUG_RAW_CONTOUR`   | Skip polygon optimization, use raw pixel points |
//! | `IMG2BEZ_DEBUG_NO_ADJUST`     | Skip sub-pixel vertex refinement                |
//! | `IMG2BEZ_DEBUG_POLYGON`       | Output polygon as straight lines (no curves)    |
//! | `IMG2BEZ_DEBUG_SPLITS`        | Print split-point analysis per contour           |
//! | `IMG2BEZ_DEBUG_FIT`           | Print per-section curve fitting details          |
//! | `IMG2BEZ_DEBUG_TYPEFIT`       | Print sub-pixel pipeline splits and fit errors   |
//! | `IMG2BEZ_DEBUG_NO_CLEANUP`    | Skip all post-processing (direction/snap/chamfer)|
//! | `IMG2BEZ_DEBUG_PIXELDIFF`     | Save 1:1 pixel diff image                       |

#![forbid(unsafe_code)]
#![allow(clippy::many_single_char_names)]

mod bitmap;
mod cleanup;
mod config;
mod geom;
pub mod glif;
mod metrics;
pub mod refit;
mod vectorize;

pub mod error;

#[cfg(feature = "ufo")]
pub mod ufo;

#[cfg(feature = "ufo")]
pub mod eval;

#[cfg(feature = "render")]
pub mod render;

// Re-export kurbo so downstream users get the same version
// used by TraceResult.paths (Vec<kurbo::BezPath>).
pub use kurbo;

pub use config::{ThresholdMethod, TracingConfig};
pub use error::TraceError;

use kurbo::{BezPath, PathEl};
use std::path::Path;
use std::time::Instant;

use geom::signed_area;

/// Whether a contour is an outer boundary or a hole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourType {
    Outer,
    Counter,
}

/// The result of tracing: font-ready bezier contours.
#[derive(Debug, Clone)]
pub struct TraceResult {
    /// Traced contours as kurbo BezPaths.
    pub paths: Vec<BezPath>,
    /// Classification of each contour.
    pub contour_types: Vec<ContourType>,
    /// Computed advance width in font units.
    pub advance_width: f64,
    /// Translation (dx, dy) applied by the reposition step.
    /// Needed to map font coordinates back to source image coordinates.
    pub reposition_shift: (f64, f64),
    /// Geometry validation counters collected while fitting curves.
    pub diagnostics: TraceDiagnostics,
}

/// Geometry validation counters collected during tracing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TraceDiagnostics {
    /// Number of curve extrema promoted to on-curve points after fitting.
    pub missed_extrema_fixed: usize,
    /// Number of fitted sections split because the cubic diverged too far
    /// from the source polygon.
    pub high_deviation_splits: usize,
    /// Number of tangent snaps overridden by the broad error-improvement rule.
    pub strong_tangent_overrides: usize,
    /// Number of tangent snaps overridden by the clean longer-section rule.
    pub clean_tangent_overrides: usize,
    /// Number of tangent snaps overridden by the visible corner-join rule.
    pub visible_tangent_overrides: usize,
    /// Number of curve sections where a better diagonal tangent candidate was
    /// rejected by the current tangent policy.
    pub rejected_tangent_near_misses: usize,
    /// Number of redundant split points removed from smooth arc runs before
    /// fitting. These are usually raster stair-step artifacts that would
    /// otherwise become extra editable on-curve points.
    pub oversegmented_splits_removed: usize,
    /// Number of contours whose final bezier outline diverged too far from the
    /// traced source outline.
    pub final_outline_divergences: usize,
    /// Number of divergent final contours repaired by replacing a bad fitted
    /// outline with a conservative source-polygon outline.
    pub final_outline_repairs: usize,
}

impl TraceDiagnostics {
    pub(crate) fn merge(&mut self, other: TraceDiagnostics) {
        self.missed_extrema_fixed += other.missed_extrema_fixed;
        self.high_deviation_splits += other.high_deviation_splits;
        self.strong_tangent_overrides += other.strong_tangent_overrides;
        self.clean_tangent_overrides += other.clean_tangent_overrides;
        self.visible_tangent_overrides += other.visible_tangent_overrides;
        self.rejected_tangent_near_misses += other.rejected_tangent_near_misses;
        self.oversegmented_splits_removed += other.oversegmented_splits_removed;
        self.final_outline_divergences += other.final_outline_divergences;
        self.final_outline_repairs += other.final_outline_repairs;
    }
}

/// Full pipeline: image path → font-ready bezier contours.
///
/// Anti-aliased sources go through the sub-pixel pipeline (marching-
/// squares iso-contours + type-quality curve fitting); aliased/1-bit
/// sources and the legacy modes go through the binary pipeline. See
/// `trace_luma` for the routing rules.
pub fn trace(image_path: &Path, config: &TracingConfig) -> Result<TraceResult, TraceError> {
    let t_start = trace_timer_now();

    // ── Load ──────────────────────────────────────────────
    let raw = bitmap::load_luma(image_path)?;
    trace_luma(raw, config, t_start)
}

/// Full pipeline: image bytes → font-ready bezier contours.
///
/// This is the host-application/WASM-friendly API for callers that already
/// have image bytes in memory and should not touch the filesystem.
pub fn trace_image_bytes(
    image_bytes: &[u8],
    config: &TracingConfig,
) -> Result<TraceResult, TraceError> {
    let t_start = trace_timer_now();
    let raw = bitmap::load_luma_bytes(image_bytes)?;
    trace_luma(raw, config, t_start)
}

/// Route a raw grayscale image to the right pipeline: sub-pixel for
/// anti-aliased sources (the default), legacy binary for aliased/1-bit
/// sources and for the `legacy_fit`/`smooth_only`/`global_fit` modes.
fn trace_luma(
    raw: image::GrayImage,
    config: &TracingConfig,
    t_start: Option<Instant>,
) -> Result<TraceResult, TraceError> {
    // Nearest-neighbor upscaled sources quantize the anti-aliasing into
    // uniform blocks; recover the true resolution before tracing.
    let mut raw = raw;
    while let Some(downscaled) = downscale_if_blocked(&raw) {
        if config.verbose {
            eprintln!(
                "  Detect      uniform 2x2 blocks; downscaling to {}x{}",
                downscaled.width(),
                downscaled.height()
            );
        }
        raw = downscaled;
    }
    let threshold = bitmap::resolve_threshold(&raw, config);
    let use_legacy = config.legacy_fit
        || config.smooth_only
        || config.global_fit
        || !has_antialiased_boundary(&raw, threshold);
    if use_legacy {
        let binary = bitmap::binarize(raw, threshold, config)?;
        return trace_thresholded(binary, config, t_start);
    }
    trace_subpixel_pipeline(raw, threshold, config, t_start)
}

/// If the image is composed of uniform 2x2 pixel blocks (a nearest-
/// neighbor 2x upscale), return the half-resolution original.
fn downscale_if_blocked(img: &image::GrayImage) -> Option<image::GrayImage> {
    let (w, h) = img.dimensions();
    if w < 64 || h < 64 || w % 2 != 0 || h % 2 != 0 {
        return None;
    }
    let mut uniform = 0u64;
    let total = (w / 2) as u64 * (h / 2) as u64;
    for by in 0..h / 2 {
        for bx in 0..w / 2 {
            let p = |dx: u32, dy: u32| img.get_pixel(bx * 2 + dx, by * 2 + dy).0[0] as i32;
            let v = [p(0, 0), p(1, 0), p(0, 1), p(1, 1)];
            let min = *v.iter().min().unwrap();
            let max = *v.iter().max().unwrap();
            if max - min <= 2 {
                uniform += 1;
            }
        }
    }
    // A genuine nearest-neighbor upscale has EVERY block uniform — the
    // uniform background of a normal render also yields a high fraction,
    // so anything short of (almost) all blocks means real AA boundaries.
    if uniform < total - total / 2000 {
        return None;
    }
    Some(image::GrayImage::from_fn(w / 2, h / 2, |x, y| {
        *img.get_pixel(x * 2, y * 2)
    }))
}

/// True if the ink boundary carries anti-aliasing information (gradient
/// pixels along the edge). The sub-pixel pipeline depends on it; aliased
/// or 1-bit sources route to the legacy binary pipeline, whose staircase
/// handling was built for them.
fn has_antialiased_boundary(img: &image::GrayImage, threshold: u8) -> bool {
    let (w, h) = img.dimensions();
    if w < 3 || h < 3 {
        return false;
    }
    let ink = |x: u32, y: u32| img.get_pixel(x, y).0[0] <= threshold;
    let luma = |x: u32, y: u32| img.get_pixel(x, y).0[0];
    // Intermediate band between the ink and background levels around the
    // threshold; AA ramps put edge pixels here, aliased edges do not.
    let mut edges = 0usize;
    let mut aa_edges = 0usize;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let here = ink(x, y);
            for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                if ink(nx, ny) != here {
                    edges += 1;
                    let (a, b) = (luma(x, y) as i32, luma(nx, ny) as i32);
                    let t = threshold as i32;
                    // Either side within ±45 of the threshold counts as a
                    // gradient sample rather than a hard level.
                    if (a - t).abs() <= 45 || (b - t).abs() <= 45 {
                        aa_edges += 1;
                    }
                }
            }
        }
    }
    // Rectilinear glyphs (f, l, E, H...) legitimately have no gradient on
    // their crisp axis-aligned edges — only curves and diagonals carry AA.
    // A genuinely aliased/1-bit source has essentially none anywhere, so
    // the cutoff sits just above zero.
    edges > 0 && aa_edges as f64 / edges as f64 >= 0.05
}

/// Trace image bytes and serialize the result as UFO GLIF XML.
///
/// This API is intentionally independent of the optional UFO writer feature,
/// making it suitable for browser/WASM hosts.
pub fn trace_image_bytes_to_glif(
    image_bytes: &[u8],
    glyph_name: &str,
    config: &TracingConfig,
) -> Result<String, TraceError> {
    let result = trace_image_bytes(image_bytes, config)?;
    glif::to_glif(glyph_name, &result, config)
}

fn trace_thresholded(
    gray: image::GrayImage,
    config: &TracingConfig,
    t_start: Option<Instant>,
) -> Result<TraceResult, TraceError> {
    let dims = gray.dimensions();
    log_load(dims, "binary", config);
    let (curves, diagnostics) = vectorize::trace_with_diagnostics(&gray, config);
    finish_trace(curves, diagnostics, dims, config, t_start)
}

fn trace_subpixel_pipeline(
    raw: image::GrayImage,
    threshold: u8,
    config: &TracingConfig,
    t_start: Option<Instant>,
) -> Result<TraceResult, TraceError> {
    let dims = raw.dimensions();
    log_load(dims, "sub-pixel iso", config);
    let (curves, diagnostics) = vectorize::trace_subpixel(&raw, threshold, config);
    finish_trace(curves, diagnostics, dims, config, t_start)
}

fn log_load(dims: (u32, u32), pipeline: &str, config: &TracingConfig) {
    if config.verbose {
        let threshold_name = match config.threshold {
            ThresholdMethod::Otsu => "Otsu".to_string(),
            ThresholdMethod::Fixed(t) => format!("fixed {}", t),
        };
        eprintln!(
            "  Load        {}x{} px, {} threshold, {} pipeline",
            dims.0, dims.1, threshold_name, pipeline
        );
    }
}

fn finish_trace(
    curves: Vec<BezPath>,
    diagnostics: TraceDiagnostics,
    dims: (u32, u32),
    config: &TracingConfig,
    t_start: Option<Instant>,
) -> Result<TraceResult, TraceError> {
    let h = dims.1;
    let scale = config.target_height / h as f64;
    if curves.is_empty() {
        return Err(TraceError::NoContours);
    }
    let (raw_curves, raw_lines) = count_segments(&curves);
    if config.verbose {
        eprintln!(
            "  Trace       {} contours \u{2192} {} curves + {} lines  (scale \u{00d7}{:.2})",
            curves.len(),
            raw_curves,
            raw_lines,
            scale,
        );
    }

    // ── Post-processing ───────────────────────────────────
    let paths = if std::env::var("IMG2BEZ_DEBUG_NO_CLEANUP").is_ok() {
        if config.verbose {
            eprintln!("  Debug       skipping cleanup");
        }
        curves.clone()
    } else {
        cleanup::process(&curves, config)
    };

    let contour_types: Vec<ContourType> = paths
        .iter()
        .map(|path| {
            if signed_area(path) >= 0.0 {
                ContourType::Outer
            } else {
                ContourType::Counter
            }
        })
        .collect();
    let mut steps: Vec<&str> = Vec::new();
    if config.fix_direction {
        steps.push("direction");
    }
    if config.grid > 0 {
        steps.push("grid snap");
    }
    steps.push("H/V snap");
    if config.chamfer_size > 0.0 {
        steps.push("chamfer");
    }
    if config.verbose {
        eprintln!("  Clean       {}", steps.join(" \u{00b7} "));
    }

    // ── Metrics ───────────────────────────────────────────
    // Debug: show bounding box before reposition
    {
        use kurbo::Shape;
        if config.verbose {
            if let Some(bb) = paths
                .iter()
                .map(|p| p.bounding_box())
                .reduce(|a: kurbo::Rect, b| a.union(b))
            {
                eprintln!(
                    "  Pre-repos   bbox x=[{:.1}, {:.1}] y=[{:.1}, {:.1}]",
                    bb.x0, bb.x1, bb.y0, bb.y1
                );
            }
        }
    }
    let (paths, reposition_shift) =
        metrics::reposition(&paths, config.lsb, config.grid, config.y_offset);
    if config.verbose {
        eprintln!(
            "  Reposition  shift=({:.1}, {:.1})  lsb={:.1}",
            reposition_shift.0, reposition_shift.1, config.lsb
        );
    }
    let advance_width = config
        .advance_width
        .unwrap_or_else(|| metrics::advance_from_bounds(&paths, config.rsb));

    let n_outer = contour_types
        .iter()
        .filter(|t| **t == ContourType::Outer)
        .count();
    let n_counter = contour_types.len() - n_outer;
    let (on, off) = count_points(&paths);
    if config.verbose {
        eprintln!(
            "  Validate    extrema_fixed={} divergence_splits={} tangent_overrides={}/{}/{} tangent_rejects={} oversegment_removed={} final_divergences={} final_repairs={}",
            diagnostics.missed_extrema_fixed,
            diagnostics.high_deviation_splits,
            diagnostics.strong_tangent_overrides,
            diagnostics.clean_tangent_overrides,
            diagnostics.visible_tangent_overrides,
            diagnostics.rejected_tangent_near_misses,
            diagnostics.oversegmented_splits_removed,
            diagnostics.final_outline_divergences,
            diagnostics.final_outline_repairs,
        );
        let elapsed = t_start
            .map(|start| start.elapsed().as_millis())
            .unwrap_or(0);
        eprintln!(
            "  Result      {} contours ({} outer, {} counter)",
            contour_types.len(),
            n_outer,
            n_counter,
        );
        eprintln!(
            "              {} points ({} on-curve) \u{00b7} width {}  ({}ms)",
            on + off,
            on,
            advance_width as i64,
            elapsed,
        );
    }

    Ok(TraceResult {
        paths,
        contour_types,
        advance_width,
        reposition_shift,
        diagnostics,
    })
}

fn trace_timer_now() -> Option<Instant> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(Instant::now())
    }
}

/// Count (curves, lines) segments in a set of BezPaths.
fn count_segments(paths: &[BezPath]) -> (usize, usize) {
    let mut curves = 0;
    let mut lines = 0;
    for path in paths {
        for el in path.elements() {
            match el {
                PathEl::CurveTo(..) => curves += 1,
                PathEl::LineTo(_) => lines += 1,
                _ => {}
            }
        }
    }
    (curves, lines)
}

/// Count (on-curve, off-curve) points for UFO output.
fn count_points(paths: &[BezPath]) -> (usize, usize) {
    let mut on = 0usize;
    let mut off = 0usize;
    for path in paths {
        for el in path.elements() {
            match el {
                PathEl::CurveTo(..) => {
                    on += 1;
                    off += 2;
                }
                PathEl::LineTo(_) => {
                    on += 1;
                }
                PathEl::QuadTo(..) => {
                    on += 1;
                    off += 1;
                }
                _ => {}
            }
        }
    }
    (on, off)
}

/// Convenience: trace and write directly into a UFO.
#[cfg(feature = "ufo")]
pub fn trace_into_ufo(
    image_path: &Path,
    glyph_name: &str,
    ufo_path: &Path,
    config: &TracingConfig,
) -> Result<(), TraceError> {
    let result = trace(image_path, config)?;
    let glyph = ufo::to_glyph(glyph_name, &result, config)?;
    let mut font = norad::Font::load(ufo_path)?;
    font.default_layer_mut().insert_glyph(glyph);
    font.save(ufo_path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::GrayImage;
    use kurbo::PathEl;

    #[test]
    fn trace_rectangle_bitmap() {
        // Create a 20×20 image with a 10×10 white rectangle
        let mut img = GrayImage::new(20, 20);
        for y in 5..15 {
            for x in 5..15 {
                img.put_pixel(x, y, image::Luma([255]));
            }
        }
        let config = TracingConfig {
            target_height: 100.0,
            ..TracingConfig::default()
        };
        let paths = vectorize::trace_with_diagnostics(&img, &config).0;
        assert_eq!(paths.len(), 1, "Expected 1 contour, got {}", paths.len());
        let elements = paths[0].elements();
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
}
