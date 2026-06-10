// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

/// All tracing parameters in one struct.
///
/// Use `TracingConfig::default()` for sensible defaults,
/// then override specific fields:
///
/// ```
/// use img2bez::TracingConfig;
///
/// let config = TracingConfig {
///     grid: 2,
///     chamfer_size: 16.0,
///     ..TracingConfig::default()
/// };
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TracingConfig {
    // -- Bitmap stage --
    /// Threshold method for converting to binary.
    pub threshold: ThresholdMethod,
    /// If true, invert the image (swap foreground/background) before tracing.
    pub invert: bool,

    // -- Contour stage --
    /// Minimum contour area in pixels (filter speckles).
    pub min_contour_area: f64,

    // -- Curve fitting --
    /// Accuracy for kurbo fit_to_bezpath_opt (Frechet distance tolerance
    /// in font units). Smaller = more points, closer fit.
    /// 2.0 is good for type design (cleaner curves without excessive points).
    pub fit_accuracy: f64,
    /// Smoothing iterations applied to polyline points before curve fitting.
    /// Removes pixel staircase noise. 0 = no smoothing.
    pub smooth_iterations: usize,
    /// Maximum alpha for smooth curves (corner detection threshold).
    /// Vertices with alpha >= this become corners.
    /// Lower = more corners = shorter smooth sections = tighter fits.
    /// Range: 0.0 (everything is a corner) to 1.34 (nothing is a corner).
    /// Default: 1.0. Try 0.6–0.8 for geometric type.
    pub alphamax: f64,

    // -- Post-processing --
    /// Grid size for coordinate snapping. 0 = no snapping.
    pub grid: i32,
    /// Whether to correct contour direction (CCW outer, CW counter).
    pub fix_direction: bool,
    /// Chamfer size. 0 = no chamfers. 16 = Virtua Grotesk Regular.
    pub chamfer_size: f64,
    /// Minimum edge length to chamfer (edges shorter than this are skipped).
    pub chamfer_min_edge: f64,

    // -- Scaling / output --
    /// Advance width. If None, computed from contour bounding box + sidebearings.
    pub advance_width: Option<f64>,
    /// Left sidebearing. Used when advance_width is None.
    pub lsb: f64,
    /// Right sidebearing. Used when advance_width is None.
    pub rsb: f64,
    /// Target height in font units (ascender - descender, typically).
    /// The traced contour is scaled so the image height maps to this value.
    pub target_height: f64,
    /// Y offset after scaling (to align baseline).
    /// Typically the descender value (negative).
    pub y_offset: f64,
    /// Unicode codepoints to assign (used by output backends).
    pub codepoints: Vec<char>,

    // -- Tracing mode --
    /// If true, use experimental smooth-only curve fitting: all on-curve
    /// points are smooth, placed at extrema, with H/V handles.
    /// If false (default), use the corner-aware pipeline.
    pub smooth_only: bool,
    /// If true, fit each polygon contour with kurbo's global optimizer.
    /// This favors visual silhouette fidelity over preserving explicit
    /// straight-line sections.
    pub global_fit: bool,
    /// If true, use the legacy binary-threshold + polygon pipeline instead
    /// of the default sub-pixel iso-contour pipeline. The legacy pipeline
    /// is also used automatically when `smooth_only` or `global_fit` is
    /// set, and is a reasonable fallback for 1-bit source images.
    pub legacy_fit: bool,
    /// If true (default), refine the sub-pixel pipeline's output against
    /// the source raster: handle lengths are re-optimized on a coverage
    /// loss and fitter-created curve subdivisions are merged when one
    /// cubic reproduces the image nearly as well. Structure constraints
    /// (points at extrema, H/V handles) are preserved. No effect on the
    /// legacy pipeline.
    pub refine_raster: bool,

    // -- Diagnostics --
    /// Print progress to stderr. Libraries default to `false`;
    /// set `true` in CLI binaries to restore step-by-step output.
    pub verbose: bool,
}

/// Threshold method for converting a grayscale image to binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdMethod {
    /// Fixed brightness threshold (0-255).
    Fixed(u8),
    /// Otsu's method (automatic).
    Otsu,
}

impl Default for TracingConfig {
    fn default() -> Self {
        Self {
            threshold: ThresholdMethod::Otsu, // adaptive, works for most scans
            invert: false,
            min_contour_area: 100.0, // ~10×10 px: filters dust/noise
            fit_accuracy: 2.0,       // font units; 2 keeps complex joins closer
            smooth_iterations: 0,    // smoothing can turn curved joins into false lines
            alphamax: 0.80,          // ~45° corner threshold; 0.6 for geometric type
            grid: 2,                 // snap on-curve points to even integers (power-of-2 grid)
            fix_direction: true,     // required for correct font rendering
            chamfer_size: 0.0,       // off; 16 for Virtua Grotesk style
            chamfer_min_edge: 40.0,  // don't chamfer edges shorter than this
            advance_width: None,     // auto-compute from bbox + sidebearings
            lsb: 64.0,               // left sidebearing in font units (power-of-2 grid)
            rsb: 64.0,               // right sidebearing in font units (power-of-2 grid)
            target_height: 1088.0,   // ascender - descender: 832 - (-256) = 1088
            y_offset: -256.0,        // descender: aligns baseline at y=0
            codepoints: vec![],
            smooth_only: false,
            global_fit: false,
            legacy_fit: false,
            refine_raster: true, // raster-loss polish; --no-refine to disable
            verbose: false,
        }
    }
}
