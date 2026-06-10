// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Vectorization pipelines: bitmap → bezier contours.
//!
//! Default (sub-pixel, for anti-aliased sources):
//! 1. Marching-squares iso-contour extraction at the threshold level
//!    (`subpixel`) — keeps ~0.1px boundary accuracy from the AA.
//! 2. Curvature-based segmentation, constrained cubic fitting, and
//!    G1/G2 harmonization (`typefit`).
//!
//! Legacy (binary, for aliased/1-bit sources and the `--legacy-fit`,
//! `--smooth-only`, `--global-fit` modes):
//! 1. Pixel-edge contour extraction (dual grid)
//! 2. Optimal polygon approximation (DP)
//! 3. Sub-pixel vertex refinement
//! 4. Alpha-based corner detection and Bezier curve generation

pub mod curve;
pub mod decompose;
pub mod polygon;
pub mod rasterfit;
pub mod smooth_fit;
pub mod subpixel;
pub mod typefit;

use image::GrayImage;
use kurbo::{Affine, BezPath, Vec2};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::TraceDiagnostics;
use crate::config::TracingConfig;

/// Fraction of image dimensions a contour's bounding box must span to be
/// classified as an image-frame artifact and discarded.
const FRAME_CONTOUR_THRESHOLD: f64 = 0.9;

/// Sub-pixel pipeline: grayscale iso-contours → type-quality BezPaths.
///
/// Extracts the boundary at the threshold iso-level with sub-pixel
/// precision (using anti-aliasing information the binary pipeline
/// discards), then segments and fits it with the typefit pipeline.
pub fn trace_subpixel(
    gray: &GrayImage,
    threshold: u8,
    config: &TracingConfig,
) -> (Vec<BezPath>, TraceDiagnostics) {
    let (image_width, image_height) = gray.dimensions();
    let height = image_height as f64;
    let scale = config.target_height / height;
    let min_area = (config.min_contour_area / (scale * scale)).max(2.0);

    let mut contours = subpixel::extract_iso_contours(gray, threshold, config.invert, min_area);
    let iw = image_width as f64;
    let ih = image_height as f64;
    contours.retain(|c| {
        let (x0, y0, x1, y1) = c.bbox();
        !(x1 - x0 > iw * FRAME_CONTOUR_THRESHOLD && y1 - y0 > ih * FRAME_CONTOUR_THRESHOLD)
    });

    // Fitting accuracy in pixels. Type quality favors minimal points over
    // pixel-perfect tracking: a squarish bowl quadrant should fit one
    // strong-tension cubic (as a designer would draw it) rather than
    // subdivide, so allow a couple of pixels of deviation.
    let accuracy = (config.fit_accuracy / scale).clamp(0.5, 3.0);
    let transform =
        Affine::scale(scale) * Affine::translate(Vec2::new(0.0, config.y_offset / scale));

    // Optional raster-loss refinement target (see `rasterfit`).
    let raster = config
        .refine_raster
        .then(|| rasterfit::RasterTarget::new(gray, config.invert));
    let raster = raster.as_ref();

    #[cfg(feature = "parallel")]
    let paths: Vec<BezPath> = contours
        .par_iter()
        .map(|c| {
            let mut p = typefit::trace_contour(c, accuracy, raster);
            p.apply_affine(transform);
            p
        })
        .collect();

    #[cfg(not(feature = "parallel"))]
    let paths: Vec<BezPath> = contours
        .iter()
        .map(|c| {
            let mut p = typefit::trace_contour(c, accuracy, raster);
            p.apply_affine(transform);
            p
        })
        .collect();

    (paths, TraceDiagnostics::default())
}

/// Run the full vectorization pipeline and return post-fit validation counters.
pub fn trace_with_diagnostics(
    gray: &GrayImage,
    config: &TracingConfig,
) -> (Vec<BezPath>, TraceDiagnostics) {
    let (image_width, image_height) = gray.dimensions();
    let height = image_height as f64;
    let scale = config.target_height / height;

    // Stage 1: Extract pixel-edge contours on the dual grid.
    let min_area = (config.min_contour_area / (scale * scale)).max(2.0) as usize;
    let mut pixel_paths = decompose::decompose(gray, min_area);

    // Discard contours that span nearly the full image — these are
    // image-frame artifacts, not real glyph contours.
    let iw = image_width as i32;
    let ih = image_height as i32;
    pixel_paths.retain(|p| !is_frame_contour(p, iw, ih));

    // Debug: dump raw pixel contours before polygon approximation
    if std::env::var("IMG2BEZ_DEBUG_PIXELS").is_ok() {
        eprintln!("  Debug       {} raw pixel contours", pixel_paths.len());
        for (i, pp) in pixel_paths.iter().enumerate() {
            eprintln!(
                "    contour {}: {} points, sign={}",
                i,
                pp.points.len(),
                pp.sign
            );
        }
    }

    // Stage 2-3: Optimal polygon + vertex refinement for each contour.
    let polygons: Vec<polygon::Polygon> = if std::env::var("IMG2BEZ_DEBUG_RAW_CONTOUR").is_ok() {
        // Debug: skip polygon — use raw pixel points as vertices
        pixel_paths
            .iter()
            .map(|pp| polygon::Polygon {
                vertices: pp
                    .points
                    .iter()
                    .map(|&(x, y)| (x as f64, y as f64))
                    .collect(),
                sign: pp.sign,
            })
            .collect()
    } else {
        pixel_paths.iter().map(polygon::optimal_polygon).collect()
    };

    // Stage 4: Classify corners + fit minimal cubics through smooth sections.
    // Convert fit_accuracy from font units to pixel-corner coordinates.
    // Curve fitting is the bottleneck (~95% of trace time), so we
    // parallelize across contours with rayon.
    let params = curve::CurveParams {
        alphamax: config.alphamax,
        accuracy: config.fit_accuracy / scale,
        smooth_iterations: config.smooth_iterations,
        smooth_only: config.smooth_only,
        global_fit: config.global_fit,
    };
    let transform =
        Affine::scale(scale) * Affine::translate(Vec2::new(0.0, config.y_offset / scale));

    #[cfg(feature = "parallel")]
    let traced: Vec<(BezPath, TraceDiagnostics)> = polygons
        .par_iter()
        .map(|poly| trace_polygon(poly, &params, transform))
        .collect();

    #[cfg(not(feature = "parallel"))]
    let traced: Vec<(BezPath, TraceDiagnostics)> = polygons
        .iter()
        .map(|poly| trace_polygon(poly, &params, transform))
        .collect();

    let mut diagnostics = TraceDiagnostics::default();
    let mut paths = Vec::with_capacity(traced.len());
    for (path, path_diagnostics) in traced {
        diagnostics.merge(path_diagnostics);
        paths.push(path);
    }

    (paths, diagnostics)
}

fn trace_polygon(
    poly: &polygon::Polygon,
    params: &curve::CurveParams,
    transform: Affine,
) -> (BezPath, TraceDiagnostics) {
    let (mut path, diagnostics) = if params.smooth_only {
        (
            smooth_fit::polygon_to_smooth_bezpath(poly, params.accuracy),
            TraceDiagnostics::default(),
        )
    } else {
        curve::polygon_to_bezpath_with_diagnostics(poly, params)
    };
    path.apply_affine(transform);
    (path, diagnostics)
}

/// Check if a pixel path is the image frame (bounding box covers >90% of image).
fn is_frame_contour(path: &decompose::PixelPath, img_w: i32, img_h: i32) -> bool {
    if path.points.len() < 3 {
        return false;
    }
    let (mut min_x, mut min_y) = (i32::MAX, i32::MAX);
    let (mut max_x, mut max_y) = (i32::MIN, i32::MIN);
    for &(x, y) in &path.points {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let pw = max_x - min_x;
    let ph = max_y - min_y;
    pw as f64 > img_w as f64 * FRAME_CONTOUR_THRESHOLD
        && ph as f64 > img_h as f64 * FRAME_CONTOUR_THRESHOLD
}
