// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Browser-safe GLIF serialization for traced glyph outlines.
//!
//! This module deliberately does not depend on `norad`, so applications can
//! compile `img2bez` into WASM with `default-features = false`.

use kurbo::{BezPath, PathEl, Point};

use crate::TraceResult;
use crate::config::TracingConfig;
use crate::error::TraceError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlifPointType {
    OffCurve,
    Line,
    Curve,
    QCurve,
}

#[derive(Debug, Clone, Copy)]
struct GlifPoint {
    x: f64,
    y: f64,
    typ: GlifPointType,
    smooth: bool,
}

/// Convert a traced result into UFO GLIF XML.
pub fn to_glif(
    name: &str,
    result: &TraceResult,
    config: &TracingConfig,
) -> Result<String, TraceError> {
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str(&format!(
        "<glyph name=\"{}\" format=\"2\">\n",
        escape_xml(name)
    ));

    for &codepoint in &config.codepoints {
        out.push_str(&format!("\t<unicode hex=\"{:04X}\"/>\n", codepoint as u32));
    }

    out.push_str(&format!(
        "\t<advance width=\"{}\"/>\n",
        format_coord(result.advance_width)
    ));

    if !result.paths.is_empty() {
        out.push_str("\t<outline>\n");
        for path in &result.paths {
            let points = contour_points(path)?;
            if points.is_empty() {
                continue;
            }
            out.push_str("\t\t<contour>\n");
            for point in points {
                out.push_str("\t\t\t<point");
                out.push_str(&format!(
                    " x=\"{}\" y=\"{}\"",
                    format_coord(point.x),
                    format_coord(point.y)
                ));
                match point.typ {
                    GlifPointType::OffCurve => {}
                    GlifPointType::Line => out.push_str(" type=\"line\""),
                    GlifPointType::Curve => out.push_str(" type=\"curve\""),
                    GlifPointType::QCurve => out.push_str(" type=\"qcurve\""),
                }
                if point.smooth {
                    out.push_str(" smooth=\"yes\"");
                }
                out.push_str("/>\n");
            }
            out.push_str("\t\t</contour>\n");
        }
        out.push_str("\t</outline>\n");
    }

    out.push_str("</glyph>\n");
    Ok(out)
}

fn contour_points(path: &BezPath) -> Result<Vec<GlifPoint>, TraceError> {
    let elements = path.elements();
    if elements.is_empty() {
        return Err(TraceError::EmptyContour);
    }

    let first = match elements.first() {
        Some(PathEl::MoveTo(p)) => *p,
        _ => {
            return Err(TraceError::InvalidPath(
                "path must start with MoveTo".into(),
            ));
        }
    };

    let mut points = Vec::new();
    for el in elements.iter().skip(1) {
        match *el {
            PathEl::LineTo(p) => points.push(glif_point(p, GlifPointType::Line)),
            PathEl::CurveTo(a, b, p) => {
                points.push(glif_point(a, GlifPointType::OffCurve));
                points.push(glif_point(b, GlifPointType::OffCurve));
                points.push(glif_point(p, GlifPointType::Curve));
            }
            PathEl::QuadTo(a, p) => {
                points.push(glif_point(a, GlifPointType::OffCurve));
                points.push(glif_point(p, GlifPointType::QCurve));
            }
            PathEl::ClosePath => {}
            PathEl::MoveTo(_) => {
                return Err(TraceError::InvalidPath("unexpected MoveTo mid-path".into()));
            }
        }
    }

    let closing_type = elements
        .iter()
        .rev()
        .find(|e| !matches!(e, PathEl::ClosePath))
        .map(|e| match e {
            PathEl::CurveTo(..) => GlifPointType::Curve,
            PathEl::QuadTo(..) => GlifPointType::QCurve,
            _ => GlifPointType::Line,
        })
        .unwrap_or(GlifPointType::Line);

    if let Some(idx) = points
        .iter()
        .rposition(|p| !matches!(p.typ, GlifPointType::OffCurve))
    {
        let last = points[idx];
        let eps = 0.5;
        if (last.x - first.x).abs() < eps && (last.y - first.y).abs() < eps {
            points.remove(idx);
        }
    }

    points.insert(0, glif_point(first, closing_type));
    compute_smooth(&mut points);
    Ok(points)
}

fn compute_smooth(points: &mut [GlifPoint]) {
    let n = points.len();
    if n < 3 {
        return;
    }

    for i in 0..n {
        if matches!(points[i].typ, GlifPointType::OffCurve) {
            continue;
        }

        let prev = if i == 0 { n - 1 } else { i - 1 };
        let in_dx = points[i].x - points[prev].x;
        let in_dy = points[i].y - points[prev].y;

        let next = (i + 1) % n;
        let out_dx = points[next].x - points[i].x;
        let out_dy = points[next].y - points[i].y;

        let in_len = (in_dx * in_dx + in_dy * in_dy).sqrt();
        let out_len = (out_dx * out_dx + out_dy * out_dy).sqrt();
        if in_len < 0.01 || out_len < 0.01 {
            continue;
        }

        let cross = (in_dx / in_len) * (out_dy / out_len) - (in_dy / in_len) * (out_dx / out_len);
        let dot = (in_dx / in_len) * (out_dx / out_len) + (in_dy / in_len) * (out_dy / out_len);

        if cross.abs() < 0.174 && dot > 0.0 {
            points[i].smooth = true;
        }
    }
}

fn glif_point(p: Point, typ: GlifPointType) -> GlifPoint {
    GlifPoint {
        x: p.x,
        y: p.y,
        typ,
        smooth: false,
    }
}

fn format_coord(value: f64) -> String {
    let rounded = value.round();
    if (value - rounded).abs() < 1e-6 {
        return format!("{}", rounded as i64);
    }
    let mut s = format!("{value:.3}");
    while s.contains('.') && s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    s
}

fn escape_xml(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::BezPath;

    #[test]
    fn serializes_minimal_glif_without_norad() {
        let mut path = BezPath::new();
        path.move_to((0.0, 0.0));
        path.line_to((100.0, 0.0));
        path.line_to((100.0, 100.0));
        path.line_to((0.0, 100.0));
        path.close_path();

        let result = TraceResult {
            paths: vec![path],
            contour_types: vec![],
            advance_width: 120.0,
            reposition_shift: (0.0, 0.0),
            diagnostics: crate::TraceDiagnostics::default(),
        };
        let config = TracingConfig {
            codepoints: vec!['A'],
            ..TracingConfig::default()
        };

        let glif = to_glif("A", &result, &config).expect("glif serializes");
        assert!(glif.contains("<glyph name=\"A\" format=\"2\">"));
        assert!(glif.contains("<unicode hex=\"0041\"/>"));
        assert!(glif.contains("<advance width=\"120\"/>"));
        assert!(glif.contains("<contour>"));
        assert!(glif.contains("type=\"line\""));
    }
}
