//! Curves next to the picture of a flare.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, Vec2};

use super::measure::{Curve, Moment};

/// What GRAVITY (2023) measured: the radius of the loop on the sky in millionths of a second of
/// arc, and how sure it is.
pub const LOOP: [f64; 2] = [61.0, 9.0];

const MAIN: Color32 = Color32::from_rgb(255, 178, 92);
const OTHER: Color32 = Color32::from_rgb(104, 128, 168);
const LINE: Color32 = Color32::from_rgb(38, 45, 58);
const TEXT: Color32 = Color32::from_rgb(150, 163, 184);

/// A flare to draw: its curve, the same with light that is faster or slower than it is, and which
/// part of the time has gone by.
pub struct Flare<'a> {
    pub curve: &'a Curve,
    pub other: &'a Curve,
    pub now: f64,
    /// How long all of it takes in minutes.
    pub minutes: f64,
}

fn panel(painter: &Painter, rect: Rect, title: &str) -> Rect {
    painter.rect_filled(rect, 6.0, Color32::from_rgb(9, 11, 16));
    let at = rect.min + Vec2::new(10.0, 7.0);
    let font = FontId::proportional(11.0);
    painter.text(at, Align2::LEFT_TOP, title, font, TEXT);
    rect.shrink2(Vec2::splat(12.0))
        .with_min_y(rect.min.y + 28.0)
}

fn small(painter: &Painter, at: Pos2, align: Align2, text: String) {
    painter.text(at, align, text, FontId::proportional(9.5), TEXT);
}

/// Draw all three into a square.
pub fn draw(painter: &Painter, square: Rect, flare: &Flare<'_>) {
    let gap = 6.0;
    let half = 0.5 * (square.height() - gap);
    let above = Rect::from_min_size(square.min, Vec2::new(square.width(), half));
    let below = square.with_min_y(square.max.y - half);
    let middle = square.center().x;
    light(painter, above, flare);
    swing(painter, below.with_max_x(middle - 0.5 * gap), flare);
    track(painter, below.with_min_x(middle + 0.5 * gap), flare);
}

/// The light curve.
fn light(painter: &Painter, rect: Rect, flare: &Flare<'_>) {
    let title = "Light through the orbit. Grey: if light took no time";
    let inside = panel(painter, rect, title).with_max_y(rect.max.y - 22.0);
    let all = flare.curve.moments.iter().chain(&flare.other.moments);
    let most = all
        .map(|moment| moment.light)
        .fold(f64::MIN_POSITIVE, f64::max);
    let place = |part: f64, light: f64| {
        let height = (light / most) as f32;
        Pos2::new(
            inside.min.x + part as f32 * inside.width(),
            inside.max.y - height * inside.height(),
        )
    };
    let ground = [place(0.0, 0.0), place(1.0, 0.0)];
    painter.line_segment(ground, Stroke::new(1.0, LINE));
    let ten = 10.0 / flare.minutes;
    let every = if flare.minutes > 150.0 { 3 } else { 1 };
    for tick in (0..)
        .step_by(every)
        .take_while(|tick| f64::from(*tick) * ten <= 1.0)
    {
        let at = place(f64::from(tick) * ten, 0.0);
        painter.line_segment([at, at + Vec2::new(0.0, 4.0)], Stroke::new(1.0, OTHER));
        let text = format!("{} min", 10 * tick);
        small(painter, at + Vec2::new(0.0, 6.0), Align2::CENTER_TOP, text);
    }
    for (curve, colour, wide) in [(flare.other, OTHER, 1.2), (flare.curve, MAIN, 2.0)] {
        let count = curve.moments.len();
        let points = (0..=count).filter(|_| count > 0).map(|index| {
            let part = index as f64 / count as f64;
            place(part, curve.moments[index % count].light)
        });
        painter.add(Shape::line(points.collect(), Stroke::new(wide, colour)));
    }
    let now = flare.curve.at(flare.now);
    let dot = place(flare.now, now.light);
    let line = [
        Pos2::new(dot.x, inside.min.y),
        Pos2::new(dot.x, inside.max.y),
    ];
    painter.line_segment(line, Stroke::new(1.0, LINE));
    painter.circle_filled(dot, 4.0, Color32::WHITE);
}

/// A closed way in a square, with a dot for now.
fn loops(
    painter: &Painter,
    rect: Rect,
    flare: &Flare<'_>,
    most: f64,
    of: impl Fn(&Moment) -> [f64; 2],
) -> impl Fn([f64; 2]) -> Pos2 {
    let scale = 0.5 * rect.width().min(rect.height()) / most as f32;
    let middle = rect.center();
    let place = move |[x, y]: [f64; 2]| middle + Vec2::new(x as f32, -y as f32) * scale;
    let far = 0.5 * rect.width().min(rect.height());
    for way in [Vec2::X, Vec2::Y] {
        let ends = [middle - way * far, middle + way * far];
        painter.line_segment(ends, Stroke::new(1.0, LINE));
    }
    for (curve, colour, wide) in [(flare.other, OTHER, 1.2), (flare.curve, MAIN, 2.0)] {
        let points = curve.moments.iter().map(|moment| place(of(moment)));
        let stroke = Stroke::new(wide, colour);
        painter.add(Shape::closed_line(points.collect(), stroke));
    }
    let now = flare.curve.at(flare.now);
    painter.circle_filled(place(of(&now)), 4.0, Color32::WHITE);
    place
}

/// The way of the polarisation.
fn swing(painter: &Painter, rect: Rect, flare: &Flare<'_>) {
    let inside = panel(painter, rect, "Polarisation, Q and U over I");
    let sizes = flare.curve.moments.iter().map(|moment| moment.swing);
    let most = sizes.map(|[q, u]| libm::hypot(q, u)).fold(0.1, f64::max);
    // Up to the next tenth.
    let edge = (0.1 * libm::ceil(10.5 * most)).min(1.0);
    let place = loops(painter, inside, flare, edge, |moment| moment.swing);
    let radius = (place([edge, 0.0]) - place([0.0; 2])).x;
    painter.circle_stroke(place([0.0; 2]), radius, Stroke::new(1.0, LINE));
    let text = format!("{:.0} %", 100.0 * edge);
    let at = place([edge * 0.72, edge * 0.72]);
    small(painter, at, Align2::LEFT_BOTTOM, text);
}

/// The way on the sky, around the size that was measured.
fn track(painter: &Painter, rect: Rect, flare: &Flare<'_>) {
    let inside = panel(painter, rect, "Middle of the light on the sky");
    let (middle, _) = flare.curve.track();
    let edge = 80.0;
    let from = |moment: &Moment| [moment.place[0] - middle[0], moment.place[1] - middle[1]];
    let place = loops(painter, inside, flare, edge, from);
    let [size, off] = LOOP;
    let [inner, outer] = [size - off, size + off].map(|at| (place([at, 0.0]) - place([0.0; 2])).x);
    let ring = Color32::from_rgba_unmultiplied(120, 190, 255, 28);
    let stroke = Stroke::new(outer - inner, ring);
    painter.circle_stroke(place([0.0; 2]), 0.5 * (inner + outer), stroke);
    let text = format!("measured: {size:.0} ± {off:.0} µas");
    let at = Pos2::new(inside.center().x, inside.max.y + 4.0);
    small(painter, at, Align2::CENTER_BOTTOM, text);
}
