//! Small diagrams over the picture.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, Vec2};

/// Room for a diagram on the left side of a canvas, below the bar with the tabs and `above` others.
pub fn left_side(canvas: [u32; 2], above: u32) -> Rect {
    let [width, height] = canvas.map(|v| v as f32);
    // The controls take the right side of a small canvas.
    let size = Vec2::new(
        (0.24 * width).clamp(150.0, 380.0),
        (0.22 * height).clamp(80.0, 210.0),
    );
    let down = 78.0 + above as f32 * (size.y + 52.0);
    Rect::from_min_size(Pos2::new(22.0, down), size)
}

/// The largest place with sides like `size` in the middle of another.
pub fn fitted(room: Rect, size: [f32; 2]) -> Rect {
    let [wide, high] = size;
    let scale = (room.width() / wide).min(room.height() / high);
    Rect::from_center_size(room.center(), Vec2::new(wide, high) * scale)
}

/// A name above a picture.
pub fn title(painter: &Painter, place: Rect, name: &str) {
    let at = place.left_top() - Vec2::new(0.0, 15.0);
    painter.text(at, Align2::LEFT_TOP, name, FontId::proportional(10.0), GREY);
    let edge = Stroke::new(1.0, Color32::from_rgb(52, 58, 70));
    painter.rect_stroke(place, 1.0, edge, egui::StrokeKind::Outside);
}

/// A diagram in a corner of the canvas.
#[derive(Debug, Clone, Copy)]
pub struct Plot {
    rect: Rect,
    /// The values at its left and right edge.
    across: [f64; 2],
    /// The value at its upper edge. The lower one is 0.
    top: f64,
}

const GREY: Color32 = Color32::from_rgb(140, 150, 170);

impl Plot {
    /// On the left side of a canvas, below the bar with the tabs and `above` others.
    pub fn new(canvas: [u32; 2], above: u32, across: [f64; 2], top: f64) -> Self {
        Self {
            rect: left_side(canvas, above),
            across,
            top: top.max(1e-30),
        }
    }

    fn at(&self, x: f64, y: f64) -> Pos2 {
        let [first, last] = self.across;
        let part = ((x - first) / (last - first)).clamp(0.0, 1.0) as f32;
        let up = (y / self.top).clamp(0.0, 1.05) as f32;
        Pos2::new(
            self.rect.left() + part * self.rect.width(),
            self.rect.bottom() - up * self.rect.height(),
        )
    }

    /// Its ground, name, and places along its lower edge.
    pub fn frame(&self, painter: &Painter, name: &str, places: &[(f64, String)]) {
        let ground = self.rect.expand2(Vec2::new(8.0, 0.0));
        let ground = Rect::from_min_max(
            ground.min - Vec2::new(0.0, 20.0),
            ground.max + Vec2::new(0.0, 20.0),
        );
        let dark = Color32::from_rgba_unmultiplied(8, 10, 16, 190);
        painter.rect_filled(ground, 6.0, dark);
        let font = FontId::proportional(10.0);
        let top = self.rect.left_top() - Vec2::new(0.0, 15.0);
        painter.text(top, Align2::LEFT_TOP, name, font.clone(), GREY);
        let line = Stroke::new(1.0, Color32::from_rgb(70, 78, 94));
        painter.line_segment([self.rect.left_bottom(), self.rect.right_bottom()], line);
        for (x, text) in places {
            let at = self.at(*x, 0.0);
            painter.line_segment([at, at + Vec2::new(0.0, 3.0)], line);
            let below = at + Vec2::new(0.0, 4.0);
            painter.text(below, Align2::CENTER_TOP, text, font.clone(), GREY);
        }
    }

    /// Values as columns next to each other, from the left to the right edge.
    pub fn columns(&self, painter: &Painter, values: &[f64], colour: Color32) {
        let [first, last] = self.across;
        let step = (last - first) / values.len().max(1) as f64;
        for (i, value) in values.iter().enumerate().filter(|(_, value)| **value > 0.0) {
            let [left, right] = [i, i + 1].map(|i| first + step * i as f64);
            let rect = Rect::from_two_pos(self.at(left, 0.0), self.at(right, *value));
            painter.rect_filled(rect, 0.0, colour);
        }
    }

    /// Columns with colours of their own, by the value at their middle.
    pub fn coloured(&self, painter: &Painter, values: &[f64], colour: impl Fn(f64) -> Color32) {
        let [first, last] = self.across;
        let step = (last - first) / values.len().max(1) as f64;
        for (i, value) in values.iter().enumerate().filter(|(_, value)| **value > 0.0) {
            let left = first + step * i as f64;
            let rect = Rect::from_two_pos(self.at(left, 0.0), self.at(left + step, *value));
            painter.rect_filled(rect, 0.0, colour(left + 0.5 * step));
        }
    }

    /// A curve.
    pub fn curve(
        &self,
        painter: &Painter,
        places: impl Iterator<Item = [f64; 2]>,
        colour: Color32,
    ) {
        let points: Vec<Pos2> = places.map(|[x, y]| self.at(x, y)).collect();
        painter.line(points, Stroke::new(1.5, colour));
    }

    /// A bar from the left edge to a value, with a text on it. Rows go down from the top.
    pub fn row(&self, painter: &Painter, row: usize, value: f64, text: &str, colour: Color32) {
        let top = self.rect.top() + 6.0 + 22.0 * row as f32;
        let end = self.at(value, 0.0).x;
        let bar = Rect::from_min_max(Pos2::new(self.rect.left(), top), Pos2::new(end, top + 17.0));
        painter.rect_filled(bar, 2.0, colour.gamma_multiply(0.55));
        let font = FontId::proportional(10.5);
        let at = bar.left_center() + Vec2::new(6.0, 0.0);
        let white = Color32::from_rgb(222, 229, 240);
        painter.text(at, Align2::LEFT_CENTER, text, font, white);
    }

    /// An upright line with a name at a value.
    pub fn mark(&self, painter: &Painter, x: f64, name: &str, colour: Color32) {
        let (low, high) = (self.at(x, 0.0), self.at(x, self.top));
        painter.line_segment([low, high], Stroke::new(1.0, colour.gamma_multiply(0.6)));
        let font = FontId::proportional(10.0);
        painter.text(
            high + Vec2::new(-3.0, 0.0),
            Align2::RIGHT_TOP,
            name,
            font,
            colour,
        );
    }
}
