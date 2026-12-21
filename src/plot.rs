//! Line chart for the report: one line per backend over a shared numeric x axis.
//!
//! Same rules as the bar charts in `report.rs`: inline SVG, no scripts, backend colours fixed,
//! labels in text ink, a native hover title per point and the same numbers as a table.

use crate::report::{esc, fmt, legend, table};
use std::fmt::Write;

/// CSS colour of a backend line. Unknown backends fall back to the secondary ink.
fn stroke(name: &str) -> String {
    let key: String = name.to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    format!("var(--s-{key},var(--ink2))")
}

/// Whole numbers without decimals, anything else like the rest of the report.
fn num(v: f64) -> String {
    if v.fract() == 0.0 { format!("{v:.0}") } else { fmt(v) }
}

/// A round upper bound for the y axis: 1, 2 or 5 times a power of ten.
fn ceiling(max: f64) -> f64 {
    let power = 10f64.powf(max.log10().floor());
    [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * power).find(|v| *v >= max).unwrap_or(max)
}

fn svg(xs: &[f64], x_head: &str, x_unit: &str, unit: &str, series: &[(String, Vec<Option<f64>>)]) -> String {
    let max = series.iter().flat_map(|(_, v)| v.iter().flatten()).fold(0.0f64, |m, v| m.max(*v));
    if xs.is_empty() || max <= 0.0 || !max.is_finite() {
        return "<p class=sub>No valid measurement.</p>".into();
    }
    let top = ceiling(max);
    let (width, height, left, right, above, below) = (460.0, 190.0, 44.0, 58.0, 10.0, 26.0);
    let (x0, x1) = (xs[0], xs[xs.len() - 1]);
    let span = if x1 > x0 { x1 - x0 } else { 1.0 };
    let px = |x: f64| left + (x - x0) / span * (width - left - right);
    let py = |y: f64| above + (1.0 - y / top) * (height - above - below);
    let mut s = format!("<svg viewBox=\"0 0 {width} {height}\" role=\"img\">");
    for tick in [0.0, top / 2.0, top] {
        let y = py(tick);
        let _ = write!(s, "<line x1=\"{left}\" x2=\"{}\" y1=\"{y:.1}\" y2=\"{y:.1}\" style=\"stroke:var(--rule)\"/><text class=\"t2\" x=\"{}\" y=\"{:.1}\" text-anchor=\"end\">{}</text>", width - right, left - 6.0, y + 4.0, fmt(tick));
    }
    let mut ticks = vec![0, xs.len() / 2, xs.len() - 1];
    ticks.dedup();
    for i in ticks {
        let anchor = if i == 0 { "start" } else if i == xs.len() - 1 { "end" } else { "middle" };
        let _ = write!(s, "<text class=\"t2\" x=\"{:.1}\" y=\"{}\" text-anchor=\"{anchor}\">{}</text>", px(xs[i]), height - 8.0, esc(&format!("{}{x_unit}", num(xs[i]))));
    }
    let mut ends: Vec<f64> = Vec::new();
    for (name, values) in series {
        let colour = stroke(name);
        let points: Vec<(f64, f64, f64, f64)> = xs.iter().zip(values).filter_map(|(x, v)| v.map(|v| (px(*x), py(v), *x, v))).collect();
        // A missing value breaks the line instead of being bridged.
        let mut path = String::new();
        let mut pen_down = false;
        for (x, v) in xs.iter().zip(values) {
            match v {
                Some(v) => {
                    let _ = write!(path, "{}{:.1},{:.1} ", if pen_down { "L" } else { "M" }, px(*x), py(*v));
                    pen_down = true;
                }
                None => pen_down = false,
            }
        }
        let _ = write!(s, "<path d=\"{}\" style=\"fill:none;stroke:{colour};stroke-width:2;stroke-linejoin:round;stroke-linecap:round\"/>", path.trim_end());
        let dots = points.len() <= 16;
        for (cx, cy, x, v) in &points {
            let title = esc(&format!("{name}, {} {}{x_unit}: {} {unit}", x_head.to_lowercase(), num(*x), fmt(*v)));
            let look = if dots { format!("fill:{colour};stroke:var(--surface);stroke-width:2") } else { "fill:transparent".into() };
            let _ = write!(s, "<circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{}\" style=\"{look}\"><title>{title}</title></circle>", if dots { 4 } else { 6 });
        }
        if let Some((cx, cy, _, v)) = points.last() {
            // Keep the value labels at the line ends from sitting on top of each other.
            let mut y = cy + 4.0;
            while ends.iter().any(|e: &f64| (e - y).abs() < 13.0) {
                y += 13.0;
            }
            ends.push(y);
            let _ = write!(s, "<text x=\"{:.1}\" y=\"{y:.1}\">{}</text>", cx + 8.0, fmt(*v));
        }
    }
    s.push_str("</svg>");
    s
}

/// One chart card. `xs` is shared by every series; a `None` leaves a gap in that line.
/// `x_unit` is appended to x values as given, so pass "%" or " s".
pub fn line_chart(title: &str, note: &str, x_head: &str, x_unit: &str, unit: &str, xs: &[f64], series: &[(String, Vec<Option<f64>>)]) -> String {
    let names: Vec<String> = series.iter().map(|s| s.0.clone()).collect();
    let mut head = vec![x_head];
    head.extend(names.iter().map(|s| s.as_str()));
    let rows: Vec<Vec<String>> = xs.iter().enumerate().map(|(i, x)| std::iter::once(num(*x)).chain(series.iter().map(|s| s.1.get(i).copied().flatten().map_or("–".into(), fmt))).collect()).collect();
    format!(
        "<div class=card><h3>{}</h3><p class=sub>{}</p>{}{}<details><summary>Table</summary>{}</details></div>",
        esc(title),
        esc(note),
        if names.len() > 1 { legend(&names) } else { String::new() },
        svg(xs, x_head, x_unit, unit, series),
        table(&head, &rows, 0)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_break_at_gaps_and_escape_names() {
        let html = line_chart("T<1>", "note", "Second", " s", "requests", &[0.0, 10.0, 20.0, 30.0], &[("ROCm".into(), vec![Some(1.0), None, Some(3.0), Some(7.0)]), ("V<k>".into(), vec![Some(2.0), Some(2.0), Some(2.0), Some(2.0)])]);
        assert!(html.contains("T&lt;1&gt;") && !html.contains("V<k>"));
        assert!(html.contains("stroke:var(--s-rocm,var(--ink2))") && html.contains("stroke:var(--s-vk,var(--ink2))"));
        // One gap in the first line: the pen is lifted, so its path has two move commands.
        let first = html.split("<path d=\"").nth(1).unwrap().split('"').next().unwrap();
        assert_eq!(first.matches('M').count(), 2);
        assert!(html.contains("ROCm, second 30 s: 7.00 requests") && html.contains("<table>") && !html.contains("<script"));
        assert_eq!(ceiling(7.0), 10.0);
        assert!((ceiling(0.3) - 0.5).abs() < 1e-9);
        assert!(line_chart("t", "n", "x", " s", "u", &[], &[]).contains("No valid measurement"));
    }
}
