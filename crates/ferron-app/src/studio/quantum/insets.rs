//! Small pictures beside the big one: what an atom does, and how many photons there are.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, Vec2};

use super::MEASURED;

const FAINT: Color32 = Color32::from_rgb(92, 102, 122);
const TEXT: Color32 = Color32::from_rgb(200, 210, 226);

/// An atom as an arrow (Bloch, 1946): up when it is excited, down when it isn't, and to the side when
/// it is both at once. A short arrow says that something else knows about it.
pub fn arrow(painter: &Painter, middle: Pos2, radius: f32, arrow: [f64; 3]) {
    let on = |[x, y, z]: [f32; 3]| {
        let (sin, cos) = libm::sincosf(0.6);
        let deep = x * sin + y * cos;
        middle + radius * Vec2::new(x * cos - y * sin, -(z * 0.955 + deep * 0.296))
    };
    painter.circle(
        middle,
        radius,
        Color32::from_black_alpha(90),
        Stroke::new(1.0, FAINT),
    );
    let around = (0..=64).map(|i| {
        let (sin, cos) = libm::sincosf(i as f32 / 64.0 * std::f32::consts::TAU);
        on([cos, sin, 0.0])
    });
    painter.line(around.collect(), Stroke::new(1.0, FAINT));
    let ends = [1.0, -1.0].map(|z| on([0.0, 0.0, z]));
    painter.line_segment(ends, Stroke::new(1.0, FAINT));
    let tip = on(arrow.map(|x| x as f32));
    painter.line_segment([middle, tip], Stroke::new(2.5, MEASURED));
    painter.circle_filled(tip, 4.0, MEASURED);
    for (end, text, align) in [
        (ends[0], "excited", Align2::CENTER_BOTTOM),
        (ends[1], "ground", Align2::CENTER_TOP),
    ] {
        let away = if align == Align2::CENTER_BOTTOM {
            -5.0
        } else {
            5.0
        };
        let at = end + Vec2::new(0.0, away);
        painter.text(at, align, text, FontId::proportional(11.0), TEXT);
    }
}

/// The chance for each number of photons, from none on.
pub fn photons(painter: &Painter, area: Rect, chances: &[f64]) {
    let last = chances
        .iter()
        .rposition(|chance| *chance > 2e-3)
        .unwrap_or(0);
    // Room that doesn't change all the time.
    let count = (last + 1).next_multiple_of(8).min(chances.len());
    let top = chances.iter().copied().fold(0.2, f64::max);
    let wide = area.width() / count as f32;
    for (n, chance) in chances.iter().take(count).enumerate() {
        let left = area.left() + n as f32 * wide;
        let high = (chance / top) as f32 * area.height();
        let bar = Rect::from_min_max(
            Pos2::new(left + 0.12 * wide, area.bottom() - high),
            Pos2::new(left + 0.88 * wide, area.bottom()),
        );
        painter.rect_filled(bar, 1.0, MEASURED.gamma_multiply(0.8));
        if n.is_multiple_of(count.div_ceil(8)) {
            let at = Pos2::new(left + 0.5 * wide, area.bottom() + 3.0);
            let font = FontId::proportional(10.0);
            painter.text(at, Align2::CENTER_TOP, n.to_string(), font, TEXT);
        }
    }
    let ends = [area.left_bottom(), area.right_bottom()];
    painter.line_segment(ends, Stroke::new(1.0, FAINT));
    let below = Pos2::new(area.center().x, area.bottom() + 17.0);
    let font = FontId::proportional(11.0);
    painter.text(below, Align2::CENTER_TOP, "photons", font, TEXT);
}
