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
/// Pipeline: pixel-edge contour extraction on the dual grid,
/// optimal polygon approximation via DP, and alpha-based curve generation.
pub fn trace(image_path: &Path, config: &TracingConfig) -> Result<TraceResult, TraceError> {
    let t_start = trace_timer_now();

    // ── Load & threshold ──────────────────────────────────
    let gray = bitmap::load_and_threshold(image_path, config)?;
    trace_thresholded(gray, config, t_start)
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
    let gray = bitmap::load_bytes_and_threshold(image_bytes, config)?;
    trace_thresholded(gray, config, t_start)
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
    let (w, h) = gray.dimensions();
    let scale = config.target_height / h as f64;
    let threshold_name = match config.threshold {
        ThresholdMethod::Otsu => "Otsu".to_string(),
        ThresholdMethod::Fixed(t) => format!("fixed {}", t),
    };
    if config.verbose {
        eprintln!("  Load        {}x{} px, {} threshold", w, h, threshold_name);
    }

    // ── Vectorize ─────────────────────────────────────────
    let (curves, diagnostics) = vectorize::trace_with_diagnostics(&gray, config);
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
        let paths = vectorize::trace(&img, &config);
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
