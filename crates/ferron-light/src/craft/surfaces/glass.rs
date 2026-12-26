//! Windows of coloured glass in lead, as in the churches of the 13th century.

use glam::{IVec2, Vec2, Vec3};

use crate::Matter;
use crate::craft::noise::{hash, layers, smooth, unit};
use crate::craft::paint::{Canvas, Dot, Surface};

/// What a window of [`leaded`] glass shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// Two pointed lights under a round one, with a story in each circle. Two windows side by side.
    Stories,
    /// The same shape in pale glass with a net of coloured bands, which lets much more light in. Two
    /// windows side by side.
    Pale,
    /// One pointed light with three people above each other, each under a roof of its own. Three windows
    /// side by side.
    People,
    /// A round window with twelve petals.
    Rose,
}

/// A colour of glass: how much red, green and blue light goes through.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Glass {
    Blue,
    Sky,
    Ruby,
    Gold,
    Green,
    Murrey,
    White,
    Skin,
    Brown,
    Sea,
}

impl Glass {
    fn through(self) -> Vec3 {
        Vec3::from(match self {
            Self::Blue => [0.010, 0.072, 0.38],
            Self::Sky => [0.09, 0.29, 0.56],
            Self::Ruby => [0.46, 0.014, 0.012],
            Self::Gold => [0.82, 0.47, 0.050],
            Self::Green => [0.055, 0.30, 0.080],
            Self::Murrey => [0.29, 0.06, 0.17],
            Self::White => [0.68, 0.73, 0.62],
            Self::Skin => [0.68, 0.47, 0.32],
            Self::Brown => [0.30, 0.14, 0.05],
            Self::Sea => [0.10, 0.34, 0.33],
        })
    }
}

/// The piece of glass at a point. Shapes are asked from the front to the back, and the first one that
/// has the point in it wins. Edges of those in front are lines of lead.
struct Piece {
    /// Metres to the next line of lead.
    lead: f32,
    glass: Option<(Glass, u32)>,
    /// What the brush leaves of the light.
    paint: f32,
}

impl Piece {
    fn new() -> Self {
        Self {
            lead: 1.0,
            glass: None,
            paint: 1.0,
        }
    }

    /// A shape by the distance to its edge in metres, which is less than zero inside. Says whether the
    /// point is in this one.
    fn shape(&mut self, far: f32, glass: Glass, id: u32) -> bool {
        if self.glass.is_some() {
            return false;
        }
        self.lead = self.lead.min(far.abs());
        if far < 0.0 {
            self.glass = Some((glass, id));
        }
        far < 0.0
    }

    /// One more line of lead in the piece that was found last.
    fn cut(&mut self, far: f32) {
        self.lead = self.lead.min(far.abs());
    }

    /// A line of the brush, `wide` metres wide.
    fn brush(&mut self, far: f32, wide: f32, dark: f32) {
        self.paint *= 1.0 - dark * (1.0 - smooth(0.35 * wide, 0.65 * wide, far.abs()));
    }
}

fn number(a: i32, b: i32) -> u32 {
    hash(0x51ed, a, b)
}

fn floor(v: f32) -> i32 {
    libm::floorf(v) as i32
}

/// The distance to the middle of the nearest of many lines at whole numbers, times `step`.
fn lines(v: f32, step: f32) -> f32 {
    let v = v / step;
    (v - libm::roundf(v)).abs() * step
}

/// A light with a pointed top: `wide`, with its bows beginning at `spring`. The origin is in the
/// middle of its lower edge.
fn pointed(p: Vec2, wide: f32, spring: f32) -> f32 {
    let x = p.x.abs();
    let side = if p.y < spring {
        x - wide / 2.0
    } else {
        Vec2::new(x + wide / 2.0, p.y - spring).length() - wide
    };
    side.max(-p.y)
}

fn oval(p: Vec2, middle: Vec2, half: Vec2) -> f32 {
    let q = (p - middle) / half;
    let far = q.length();
    // Good near the edge, where it counts.
    (far - 1.0) * far / (q / half).length().max(1e-3)
}

fn stick(p: Vec2, a: Vec2, b: Vec2, thick: f32) -> f32 {
    crate::craft::letters::to_line(p, a, b) - thick
}

/// A shape that gets wider from its top to its foot.
fn skirt(p: Vec2, top: Vec2, foot: Vec2) -> f32 {
    let t = ((top.y - p.y) / (top.y - foot.y)).clamp(0.0, 1.0);
    let wide = top.x + (foot.x - top.x) * t;
    (p.x.abs() - wide).max(p.y - top.y).max(foot.y - p.y)
}

/// Someone in a robe and a cloak.
struct Person {
    robe: Glass,
    cloak: Glass,
    halo: Option<Glass>,
    hair: Glass,
    beard: bool,
    wings: bool,
    /// What they hold: 0 for nothing, 1 for a book, 2 for a staff, 3 for a palm.
    holds: u32,
    id: u32,
}

impl Person {
    fn any(id: u32) -> Self {
        let pick = |n: i32, from: &[Glass]| from[(hash(id, n, 3) % from.len() as u32) as usize];
        use Glass::*;
        let robe = pick(1, &[Ruby, Green, Murrey, White, Gold, Sea]);
        let mut cloak = pick(2, &[Gold, Ruby, Green, Murrey, Sky, White]);
        if cloak == robe {
            cloak = if robe == Gold { Murrey } else { Gold };
        }
        Self {
            robe,
            cloak,
            halo: Some(pick(3, &[Gold, Ruby, White, Gold])),
            hair: pick(4, &[Brown, Gold, White, Brown]),
            beard: unit(hash(id, 5, 3)) < 0.5,
            wings: false,
            holds: hash(id, 6, 3) % 4,
            id,
        }
    }

    /// `q` goes from the feet at 0 to the top of the head at 1. `size` is the height in metres.
    fn draw(&self, piece: &mut Piece, q: Vec2, size: f32) {
        if q.x.abs() > 0.5 || !(-0.05..1.12).contains(&q.y) || piece.glass.is_some() {
            return;
        }
        let q = if self.id & 1 == 0 {
            q
        } else {
            Vec2::new(-q.x, q.y)
        };
        let v = Vec2::new;
        let id = |n: i32| hash(self.id, n, 11);
        // The head looks a little to one side.
        let head = v(0.008, 0.905);
        let face = oval(q, head, v(0.047, 0.066));
        let large = size > 0.9;
        if self.beard
            && piece.shape(
                oval(q, head + v(0.004, -0.050), v(0.043, 0.050))
                    .max(q.y - head.y + 0.018 + 1.6 * (q.x - 0.01).abs() * 0.3)
                    * size,
                self.hair,
                id(1),
            )
        {
            piece.brush(
                lines(q.x + 0.01 * libm::sinf(q.y * 90.0), 0.011) * size,
                0.004 * size,
                0.6,
            );
        }
        if piece.shape(face * size, Glass::Skin, id(2)) {
            let f = q - head;
            let line = 0.0045 * size;
            for x in [-0.018, 0.022] {
                piece.brush(
                    (oval(f, v(x, 0.006), v(0.0095, 0.0045))) * size,
                    line * 0.7,
                    0.85,
                );
                piece.brush((f - v(x, 0.006)).length() * size, line * 1.6, 0.9);
                piece.brush(
                    stick(f, v(x - 0.012, 0.018), v(x + 0.011, 0.020), 0.0) * size,
                    line,
                    0.8,
                );
            }
            piece.brush(
                stick(f, v(0.006, 0.014), v(0.010, -0.018), 0.0) * size,
                line * 0.8,
                0.7,
            );
            piece.brush(
                stick(f, v(-0.004, -0.021), v(0.010, -0.019), 0.0) * size,
                line * 0.8,
                0.7,
            );
            piece.brush(
                stick(f, v(-0.010, -0.034), v(0.014, -0.034), 0.0) * size,
                line,
                0.8,
            );
        }
        if piece.shape(
            oval(q, head + v(-0.004, 0.012), v(0.062, 0.076)) * size,
            self.hair,
            id(3),
        ) {
            piece.brush(
                lines((q - head).length() + 0.004 * libm::sinf(q.x * 160.0), 0.012) * size,
                0.004 * size,
                0.55,
            );
        }
        if let Some(halo) = self.halo {
            let far = (q - head - v(0.0, 0.008)).length();
            if piece.shape((far - 0.112) * size, halo, id(4)) {
                piece.brush((far - 0.098) * size, 0.005 * size, 0.7);
                let turn = libm::atan2f(q.x - head.x, q.y - head.y - 0.008);
                let pearl = v(
                    (turn / 0.26 - libm::roundf(turn / 0.26)) * 0.26 * 0.105,
                    far - 0.105,
                );
                piece.brush(pearl.length() * size - 0.002 * size, 0.004 * size, 0.6);
            }
        }
        // Hands, and what is in them.
        let (left, right) = (v(-0.085, 0.60), v(0.095, 0.635));
        match self.holds {
            1 => {
                let on = q - v(0.120, 0.685);
                let book = (on.x.abs() - 0.052).max(on.y.abs() - 0.066);
                piece.shape((oval(q, right, v(0.030, 0.022))) * size, Glass::Skin, id(5));
                if piece.shape(book * size, Glass::Gold, id(6)) {
                    piece.brush((book + 0.012) * size, 0.005 * size, 0.7);
                    piece.brush((on.length() - 0.018) * size, 0.005 * size, 0.7);
                }
            }
            2 => {
                piece.shape(
                    (oval(q, right + v(0.05, 0.0), v(0.026, 0.026))) * size,
                    Glass::Skin,
                    id(5),
                );
                piece.shape(
                    stick(q, v(0.146, 0.0), v(0.146, 1.02), 0.011) * size,
                    Glass::Gold,
                    id(6),
                );
                piece.shape(
                    ((q - v(0.146, 1.05)).length() - 0.034) * size,
                    Glass::Ruby,
                    id(7),
                );
            }
            3 => {
                piece.shape((oval(q, right, v(0.028, 0.024))) * size, Glass::Skin, id(5));
                let stem = q - v(0.13, 0.80);
                let leaf = oval(stem, v(0.02, 0.0), v(0.036, 0.17));
                if piece.shape(leaf * size, Glass::Green, id(6)) {
                    piece.brush(
                        lines(stem.y - 1.1 * stem.x.abs(), 0.03) * size,
                        0.005 * size,
                        0.6,
                    );
                }
            }
            _ => {
                piece.shape(
                    (oval(q, right + v(0.0, 0.02), v(0.022, 0.034))) * size,
                    Glass::Skin,
                    id(5),
                );
            }
        }
        piece.shape((oval(q, left, v(0.026, 0.024))) * size, Glass::Skin, id(8));
        // Sleeves.
        for (hand, side, n) in [(left, -1.0_f32, 9), (right, 1.0, 10)] {
            let (shoulder, elbow) = (v(side * 0.105, 0.745), v(side * 0.165, 0.585));
            let arm = stick(q, shoulder, elbow, 0.036).min(stick(q, elbow, hand, 0.034));
            if piece.shape(arm * size, self.robe, id(n)) {
                piece.brush(
                    lines(
                        q.y + 0.6 * q.x * side + 0.01 * libm::sinf(40.0 * q.x),
                        0.042,
                    ) * size,
                    0.006 * size,
                    0.5,
                );
            }
        }
        // The cloak is open in front, and hangs in folds.
        let shoulder = (q.y - 0.812 + 0.42 * (q.x.abs() - 0.035).max(0.0)) * 0.92;
        let whole = skirt(q, v(0.128, 0.812), v(0.215, 0.085)).max(shoulder);
        let open = 0.060 + 0.035 * libm::sinf(q.y * 7.0 + 0.6) - (q.x - 0.028).abs();
        let clasp = (q - v(0.02, 0.755)).length() - 0.020;
        piece.shape(clasp * size, Glass::Gold, id(12));
        let fold = |q: Vec2, k: f32| {
            let bend = q.x * (1.0 + 0.55 * q.y) + 0.018 * libm::sinf(q.y * 11.0 + k);
            lines(bend, 0.036)
        };
        if piece.shape(
            whole.max(open) * size,
            self.cloak,
            id(if q.x > 0.03 { 13 } else { 14 }),
        ) {
            piece.brush(fold(q, 0.0) * size, 0.007 * size, 0.55);
            piece.brush((whole + 0.017) * size, 0.004 * size, 0.6);
            if large {
                piece.cut((q.y - 0.44 - 0.28 * q.x) * size);
                piece.cut((q.y - 0.24 + 0.22 * q.x) * size);
            }
        }
        let neck = stick(q, v(0.006, 0.86), v(0.004, 0.80), 0.024);
        piece.shape(neck * size, Glass::Skin, id(18));
        let robe = skirt(q, v(0.10, 0.79), v(0.165, 0.030)).max(shoulder);
        if piece.shape(robe * size, self.robe, id(15)) {
            piece.brush(fold(q, 2.0) * size, 0.007 * size, 0.5);
            // A belt and a hem.
            piece.brush((q.y - 0.565) * size, 0.012 * size, 0.5);
            piece.brush((q.y - 0.055) * size, 0.006 * size, 0.7);
            piece.brush((q.y - 0.080) * size, 0.006 * size, 0.7);
            if large {
                piece.cut((q.y - 0.40 + 0.05 * libm::sinf(12.0 * q.x)) * size);
            }
        }
        for x in [-0.055, 0.070] {
            piece.shape(
                oval(q, v(x, 0.022), v(0.036, 0.022)) * size,
                Glass::Brown,
                id(16),
            );
        }
        if self.wings {
            for side in [-1.0_f32, 1.0] {
                let w = v(q.x * side - 0.13, q.y - 0.72);
                let turned = v(w.x * 0.92 + w.y * 0.38, w.y * 0.92 - w.x * 0.38);
                let far = oval(turned, v(0.09, -0.06), v(0.075, 0.24));
                if piece.shape(
                    far * size,
                    if side > 0.0 { Glass::Ruby } else { Glass::Sky },
                    id(17),
                ) {
                    piece.brush(
                        lines(turned.x + 0.25 * turned.y, 0.026) * size,
                        0.005 * size,
                        0.6,
                    );
                    piece.cut((turned.y - 0.02) * size);
                }
            }
        }
    }
}

/// A ground of small panes between leaning lines, with a dot where they cross.
fn net(piece: &mut Piece, p: Vec2, step: f32, [pane, dot]: [Glass; 2], seed: u32) {
    if piece.glass.is_some() {
        return;
    }
    let q = Vec2::new(p.x * 1.25 + p.y, p.x * 1.25 - p.y) / step;
    let near = Vec2::new(libm::roundf(q.x), libm::roundf(q.y));
    let to = (q - near) * step;
    let across = Vec2::new((to.x + to.y) / 2.5, (to.x - to.y) / 2.0);
    let id = hash(seed, floor(q.x), floor(q.y));
    piece.shape(across.length() - 0.17 * step, dot, id ^ 1);
    if piece.shape(-1.0, pane, id) {
        piece.cut(to.x.abs().min(to.y.abs()) * 0.7);
        // A flower of the brush in each.
        let c = (q - Vec2::new(libm::floorf(q.x), libm::floorf(q.y)) - 0.5) * step;
        let far = c.length();
        let turn = libm::atan2f(c.y, c.x);
        piece.brush(
            far - step * (0.15 + 0.07 * libm::cosf(4.0 * turn)),
            0.05 * step,
            0.45,
        );
    }
}

/// A band along the edge of a light, `far` metres inside it. `along` is where on it.
fn border(piece: &mut Piece, far: f32, along: f32, colours: [Glass; 3], seed: u32) {
    let i = floor(along / 0.045);
    if piece.shape(far - 0.018, Glass::White, number(i, 7)) {
        piece.cut(lines(along, 0.045));
        piece.brush(
            Vec2::new(lines(along + 0.0225, 0.045), far - 0.009).length() - 0.005,
            0.004,
            0.7,
        );
    }
    let step = 0.17;
    let i = floor(along / step);
    let which = colours[i.rem_euclid(3) as usize];
    let c = Vec2::new((along / step - i as f32 - 0.5) * step, far - 0.054);
    let leaf = oval(c, Vec2::ZERO, Vec2::new(0.052, 0.024));
    let light = if which == Glass::Ruby {
        Glass::Gold
    } else {
        Glass::White
    };
    if far < 0.09 && piece.shape(leaf, light, number(i, 9) ^ seed) {
        piece.brush(c.y, 0.004, 0.6);
        piece.brush(lines(c.x - 0.8 * c.y.abs(), 0.018), 0.003, 0.5);
    }
    if piece.shape(far - 0.09, which, number(i, 8) ^ seed) {
        piece.cut(lines(along, step));
    }
}

/// Where a point is on the edge of a pointed light that is `far` metres away.
fn along(p: Vec2, far: f32, spring: f32) -> f32 {
    if p.y <= far + 1e-4 {
        return p.x + 0.06;
    }
    p.y + 0.15 * (p.y - spring).max(0.0) + if p.x > 0.0 { 0.3 } else { 0.0 }
}

/// A circle with a story: people in front of a blue ground. `q` is seen from its middle.
fn story(piece: &mut Piece, q: Vec2, radius: f32, seed: u32) {
    let far = q.length();
    if far > radius {
        piece.shape(far - radius, Glass::White, seed);
        return;
    }
    let turn = libm::atan2f(q.y, q.x);
    let inner = radius - 0.062;
    if far > inner {
        // Pearls outside, and a red band.
        let step = 0.035 / radius;
        if piece.shape(
            radius - 0.022 - far,
            Glass::White,
            number(floor(turn / step), 1),
        ) {
            piece.cut(lines(turn, step) * radius);
        }
        if piece.shape(
            inner - far,
            Glass::Ruby,
            number(floor(turn / 0.35), 2) ^ seed,
        ) {
            piece.cut(lines(turn, 0.35) * radius);
        }
        return;
    }
    piece.lead = inner - far;
    let size = radius * 1.36;
    let ground = -0.62 * radius;
    let kind = seed % 5;
    let at = |x: f32, y: f32, high: f32| {
        (q - Vec2::new(x * radius, ground + y * radius)) / (size * high)
    };
    let who = |n: u32| Person::any(hash(seed, n as i32, 21));
    match kind {
        0 => {
            // Someone sits on a throne, and two bow.
            Person { holds: 1, ..who(0) }.draw(piece, at(0.0, 0.08, 1.0), size);
            Person {
                halo: None,
                holds: 0,
                ..who(1)
            }
            .draw(piece, at(-0.52, 0.0, 0.74), size * 0.74);
            Person {
                halo: None,
                holds: 3,
                ..who(2)
            }
            .draw(piece, at(0.52, 0.0, 0.76), size * 0.76);
            let seat = ((q.x.abs() - 0.30 * radius).max(q.y - 0.18 * radius)).max(ground - q.y);
            if piece.shape(seat, Glass::Gold, seed ^ 31) {
                piece.brush(lines(q.x, 0.05), 0.006, 0.6);
                piece.cut(q.y + 0.2 * radius);
            }
        }
        1 => {
            Person {
                wings: true,
                holds: 3,
                ..who(3)
            }
            .draw(piece, at(-0.33, 0.02, 0.96), size * 0.96);
            who(4).draw(piece, at(0.36, 0.0, 0.92), size * 0.92);
        }
        2 => {
            for (n, x) in [(5, -0.48), (6, 0.0), (7, 0.47)] {
                who(n).draw(piece, at(x, 0.0, 0.93), size * 0.93);
            }
        }
        3 => {
            // Under a tree.
            who(8).draw(piece, at(-0.42, 0.0, 0.95), size * 0.95);
            let crown =
                |x: f32, y: f32, r: f32| (q - Vec2::new(x, y) * radius).length() - r * radius;
            for (n, (x, y, r)) in [
                (0.30, 0.42, 0.20),
                (0.56, 0.22, 0.17),
                (0.14, 0.16, 0.16),
                (0.40, 0.10, 0.17),
            ]
            .into_iter()
            .enumerate()
            {
                let far = crown(x, y, r);
                if piece.shape(
                    far,
                    if n % 2 == 0 { Glass::Green } else { Glass::Sea },
                    seed ^ n as u32,
                ) {
                    piece.brush(far + 0.03, 0.006, 0.6);
                    piece.brush(far + 0.055, 0.006, 0.6);
                }
            }
            let trunk = stick(
                q,
                Vec2::new(0.36, 0.2) * radius,
                Vec2::new(0.42, -0.7) * radius,
                0.045 * radius,
            );
            piece.shape(trunk, Glass::Brown, seed ^ 41);
        }
        _ => {
            // A gate with towers, and someone who leaves through it.
            who(9).draw(piece, at(-0.36, 0.0, 0.90), size * 0.90);
            who(10).draw(piece, at(0.02, 0.0, 0.86), size * 0.86);
            let t = q - Vec2::new(0.56, 0.0) * radius;
            let tower = (t.x.abs() - 0.17 * radius).max(t.y - 0.42 * radius);
            let door = pointed(t - Vec2::new(0.0, ground), 0.18 * radius, 0.4 * radius);
            piece.shape(door, Glass::Murrey, seed ^ 51);
            if piece.shape(tower, Glass::White, seed ^ 52) {
                piece.brush(lines(t.y, 0.05), 0.004, 0.6);
                piece.cut(t.y + 0.02);
            }
            let roof = (t.x.abs() * 1.6 + t.y - 0.74 * radius).max(0.42 * radius - t.y) * 0.6;
            piece.shape(roof, Glass::Ruby, seed ^ 53);
        }
    }
    // The ground they stand on, and the sky.
    let hill = q.y - ground - 0.03 * radius * libm::sinf(q.x * 14.0 / radius * 0.4);
    if piece.shape(hill, Glass::Green, number(floor(q.x / 0.16), 61) ^ seed) {
        piece.brush(
            lines(q.y + 0.01 * libm::sinf(60.0 * q.x), 0.035),
            0.005,
            0.5,
        );
        piece.cut(lines(q.x, 0.16));
    }
    let id = floor((q.x + 0.35 * q.y) / (0.42 * radius));
    if piece.shape(
        -1.0,
        Glass::Blue,
        number(id, floor(q.y / (0.55 * radius))) ^ seed,
    ) {
        piece.cut(lines(q.x + 0.35 * q.y, 0.42 * radius) * 0.94);
        piece.cut(lines(q.y, 0.55 * radius));
    }
}

/// One pointed light with stories above each other.
fn stories(piece: &mut Piece, p: Vec2, wide: f32, spring: f32, seed: u32) {
    let far = -pointed(p, wide, spring);
    border(
        piece,
        far,
        along(p, far, spring),
        [Glass::Ruby, Glass::Blue, Glass::Green],
        seed,
    );
    if piece.glass.is_some() {
        return;
    }
    let step = wide * 1.03;
    let i = floor((p.y - 0.10) / step);
    let middle = Vec2::new(0.0, 0.10 + (i as f32 + 0.5) * step);
    let radius = wide * 0.372;
    // The last one has to fit under the bow.
    if -pointed(middle, wide, spring) > radius * 0.96 + 0.09 {
        story(piece, p - middle, radius, hash(seed, i, 71));
    }
    // Four leaves at each side between the circles.
    let j = libm::roundf((p.y - 0.10) / step);
    let c = Vec2::new(p.x.abs() - wide * 0.335, p.y - 0.10 - j * step);
    let leaves = (c.x.abs().max(c.y.abs()) - 0.5 * (c.x.abs() - c.y.abs()).abs()).abs();
    let four = (Vec2::new(c.x.abs() - 0.038, c.y).length() - 0.040)
        .min(Vec2::new(c.x, c.y.abs() - 0.038).length() - 0.040);
    piece.shape(c.length() - 0.020, Glass::Ruby, number(j as i32, 81));
    if piece.shape(four, Glass::Gold, number(j as i32, 82)) {
        piece.cut(leaves.clamp(0.004, 1.0) + 0.02);
        piece.brush(four + 0.010, 0.004, 0.6);
    }
    net(piece, p, 0.135, [Glass::Blue, Glass::Ruby], seed);
}

/// A pointed light in pale glass with bands of colour.
fn pale(piece: &mut Piece, p: Vec2, wide: f32, spring: f32, seed: u32) {
    let far = -pointed(p, wide, spring);
    border(
        piece,
        far,
        along(p, far, spring),
        [Glass::Blue, Glass::Ruby, Glass::Blue],
        seed,
    );
    if piece.glass.is_some() {
        return;
    }
    let step = wide * 0.98;
    let i = libm::roundf((p.y - 0.55) / step);
    let q = Vec2::new(p.x, p.y - 0.55 - i * step);
    let round = q.length();
    // A flower in the middle of each circle.
    let turn = libm::atan2f(q.y, q.x);
    piece.shape(round - 0.045, Glass::Gold, number(i as i32, 91));
    let petal = round - 0.105 - 0.035 * libm::cosf(6.0 * turn);
    if piece.shape(
        petal * 0.8,
        if seed & 1 == 0 {
            Glass::Ruby
        } else {
            Glass::Sky
        },
        number(i as i32, floor(turn / std::f32::consts::FRAC_PI_3 + 0.5)),
    ) {
        piece.cut(
            lines(
                turn + std::f32::consts::FRAC_PI_6,
                std::f32::consts::FRAC_PI_3,
            ) * round,
        );
        piece.brush(petal + 0.02, 0.005, 0.5);
    }
    let ring = (round - wide * 0.37).abs() - 0.017;
    let slant = ((p.x * 1.0).abs() - (q.y.abs() - step * 0.5).abs() * 0.9).abs() * 0.74 - 0.014;
    if piece.shape(ring, Glass::Ruby, number(i as i32, floor(turn / 0.5))) {
        piece.cut(lines(turn, 0.5) * round);
    }
    if piece.shape(slant, Glass::Blue, number(i as i32, floor(p.y / 0.2))) {
        piece.cut(lines(p.y, 0.2));
    }
    if piece.glass.is_some() {
        return;
    }
    // Panes with leaves of the brush.
    let step = 0.15;
    let q = Vec2::new(p.x + 0.72 * p.y, p.x - 0.72 * p.y) / step;
    let cell = Vec2::new(libm::floorf(q.x), libm::floorf(q.y));
    let id = hash(seed, cell.x as i32, cell.y as i32);
    let glass = if id.is_multiple_of(23) {
        Glass::Gold
    } else {
        Glass::White
    };
    if piece.shape(-1.0, glass, id) {
        let c = (q - cell - 0.5) * step;
        piece.cut(
            (c.x.abs() - step / 2.0)
                .abs()
                .min((c.y.abs() - step / 2.0).abs())
                * 0.8,
        );
        let far = c.length();
        let turn = libm::atan2f(c.y, c.x) + unit(id) * 6.0;
        piece.brush(
            far - step * (0.20 + 0.10 * libm::cosf(3.0 * turn)),
            0.007,
            0.65,
        );
        piece.brush(
            stick(c, Vec2::ZERO, Vec2::new(0.0, step * 0.45), 0.0),
            0.005,
            0.6,
        );
        if far > step * 0.32 {
            piece.brush(lines(c.x, 0.010).min(lines(c.y, 0.010)), 0.003, 0.35);
        }
    }
}

/// A round light with leaves around a flower, `far` from its middle.
fn round_light(piece: &mut Piece, q: Vec2, radius: f32, light: bool, seed: u32) {
    let far = q.length();
    let turn = libm::atan2f(q.y, q.x);
    border(
        piece,
        radius - far,
        turn * radius,
        [Glass::Ruby, Glass::Blue, Glass::Ruby],
        seed,
    );
    let six = std::f32::consts::FRAC_PI_3;
    let n = libm::roundf(turn / six);
    let (sin, cos) = libm::sincosf(n * six);
    let at = Vec2::new(q.x * cos + q.y * sin, q.y * cos - q.x * sin);
    piece.shape(far - radius * 0.16, Glass::Gold, seed);
    let petal = oval(
        at,
        Vec2::new(radius * 0.48, 0.0),
        Vec2::new(radius * 0.30, radius * 0.19),
    );
    let glass = match (n as i32).rem_euclid(3) {
        0 => Glass::Ruby,
        1 => Glass::Gold,
        _ => Glass::Green,
    };
    if piece.shape(
        petal,
        if light { Glass::White } else { glass },
        number(n as i32, 95) ^ seed,
    ) {
        piece.brush(petal + radius * 0.05, 0.006, 0.6);
        piece.brush(at.y, 0.006, 0.5);
    }
    net(piece, q, 0.12, [Glass::Blue, Glass::Ruby], seed);
}

/// The whole of a window with two lights and a round one above. The origin is in the middle of its
/// lower edge.
fn pair(piece: &mut Piece, p: Vec2, wide: f32, high: f32, light: bool, seed: u32) {
    let spring = high - wide * 0.866_025_4;
    let half = wide / 2.0;
    let q = Vec2::new(p.x - half / 2.0 * p.x.signum(), p.y);
    let own = hash(seed, i32::from(p.x > 0.0), 97);
    if pointed(q, half, spring) < 0.0 {
        // The stone covers the outer five centimetres.
        let inner = q - Vec2::new(0.0, 0.02);
        if light {
            pale(piece, inner, half - 0.11, spring, own);
        } else {
            stories(piece, inner, half - 0.11, spring, own);
        }
    } else {
        let round = p - Vec2::new(0.0, spring + wide * 0.559_017);
        if round.length() < wide / 4.0 {
            round_light(piece, round, wide / 4.0 - 0.05, light, seed ^ 5);
        } else {
            net(
                piece,
                p,
                0.12,
                if light {
                    [Glass::White, Glass::Ruby]
                } else {
                    [Glass::Ruby, Glass::Sky]
                },
                seed,
            );
        }
    }
    if piece.glass.is_none() {
        piece.shape(-1.0, Glass::Blue, seed);
    }
}

/// Three people under roofs of their own, above each other.
fn people(piece: &mut Piece, p: Vec2, wide: f32, high: f32, seed: u32) {
    let spring = high - wide * 0.866_025_4;
    let far = -pointed(p, wide, spring);
    border(
        piece,
        far - 0.03,
        along(p, far, spring),
        [Glass::Ruby, Glass::Blue, Glass::Gold],
        seed,
    );
    if piece.glass.is_some() {
        return;
    }
    let step = (spring + 0.10 * wide) / 3.0;
    let i = floor(p.y / step).min(3);
    let q = Vec2::new(p.x, p.y - i as f32 * step);
    let own = hash(seed, i, 101);
    if i == 3 {
        story(piece, q - Vec2::new(0.0, wide * 0.36), wide * 0.27, own);
        net(piece, p, 0.15, [Glass::Blue, Glass::Ruby], own);
        return;
    }
    let half = wide / 2.0 - 0.135;
    // A foot with writing.
    let foot = 0.34;
    if q.y < foot {
        let panel = (q.x.abs() - half + 0.02).max((q.y - 0.17).abs() - 0.085);
        if piece.shape(panel, Glass::White, own ^ 1) {
            let letter = floor(q.x / 0.075);
            let c = Vec2::new((q.x / 0.075 - letter as f32 - 0.5) * 0.075, q.y - 0.17);
            let sign = hash(own, letter, 103);
            let inside = c.y.abs() < 0.045;
            if inside && !sign.is_multiple_of(6) {
                if sign & 1 == 0 {
                    piece.brush(c.x + 0.016, 0.010, 0.85);
                }
                if sign & 2 == 0 {
                    piece.brush(c.x - 0.016, 0.010, 0.85);
                }
                if sign & 12 != 0 {
                    piece.brush(c.y - 0.036, 0.009, 0.85);
                }
                if sign & 48 != 0 {
                    piece.brush(c.y + if sign & 64 == 0 { 0.036 } else { 0.0 }, 0.009, 0.85);
                }
                if sign & 1 == 1 && sign & 2 == 2 {
                    piece.brush(c.x + 0.45 * c.y, 0.010, 0.85);
                }
            }
            piece.cut(lines(q.x + 0.1, 0.34));
        }
        let id = floor(q.x / 0.2);
        if piece.shape(
            -1.0,
            if id & 1 == 0 {
                Glass::Gold
            } else {
                Glass::Ruby
            },
            number(id, i) ^ own,
        ) {
            piece.cut(lines(q.x, 0.2));
            piece.cut(q.y - foot);
        }
        return;
    }
    let size = step - foot - 0.78;
    Person {
        beard: i != 1,
        holds: 1 + (own >> 4) % 3,
        ..Person::any(own)
    }
    .draw(piece, (q - Vec2::new(0.0, foot + 0.05)) / size, size);
    // Columns with a pointed roof on them, and small towers.
    let top = step - 0.62;
    let column = (q.x.abs() - half + 0.055).abs() - 0.045;
    if q.y < top && piece.shape(column, Glass::White, number(floor(q.y / 0.31), 5) ^ own) {
        piece.cut(lines(q.y, 0.31));
        piece.brush(q.x.abs() - half + 0.055, 0.006, 0.5);
        piece.brush(q.x.abs() - half + 0.078, 0.005, 0.5);
    }
    let bow = pointed(
        q - Vec2::new(0.0, foot),
        (half - 0.10) * 2.0,
        top - foot - 0.42,
    );
    let gable = (q.y - (step - 0.12) + q.x.abs() * 1.05).max(top - 0.30 - q.y) * 0.69;
    if bow > 0.0 {
        if piece.shape((bow - 0.05).max(top - 0.34 - q.y), Glass::Gold, own ^ 11) {
            piece.brush(bow - 0.025, 0.007, 0.6);
        }
        let eye = Vec2::new(q.x, q.y - step + 0.40).length() - 0.065;
        piece.shape(eye, Glass::Ruby, own ^ 12);
        if piece.shape(gable, Glass::White, own ^ if q.x > 0.0 { 13 } else { 14 }) {
            piece.brush(gable + 0.022, 0.008, 0.6);
            piece.cut(q.x);
        }
        let tower = ((q.x.abs() - half + 0.09).abs() - 0.055).max(top - 0.05 - q.y);
        if piece.shape(tower.max(q.y - step + 0.17), Glass::Gold, own ^ 15) {
            piece.brush(lines(q.y, 0.07), 0.006, 0.6);
        }
        let tip = ((q.x.abs() - half + 0.09).abs() * 2.2 + q.y - step + 0.04)
            .max(step - 0.17 - q.y)
            * 0.45;
        piece.shape(tip, Glass::Green, own ^ 16);
        net(piece, p, 0.15, [Glass::Blue, Glass::Sky], own);
    } else {
        net(
            piece,
            p,
            0.17,
            if i & 1 == 0 {
                [Glass::Blue, Glass::Ruby]
            } else {
                [Glass::Ruby, Glass::Gold]
            },
            own,
        );
    }
    piece.cut(q.y - step);
}

/// The round window over the door. `p` is seen from its middle, and `radius` is that of the opening.
/// The bars of stone lie where [`crate::craft::places`] puts them.
fn rose(piece: &mut Piece, p: Vec2, radius: f32, seed: u32) {
    use std::f32::consts::FRAC_PI_6;
    let far = p.length() / radius;
    let turn = libm::atan2f(p.x, p.y);
    let sector = |shift: f32| {
        let n = libm::roundf(turn / FRAC_PI_6 + shift);
        let to = (n - shift) * FRAC_PI_6;
        let (sin, cos) = libm::sincosf(to);
        // `y` goes outwards.
        (
            (n as i32).rem_euclid(12),
            Vec2::new(p.x * cos - p.y * sin, p.x * sin + p.y * cos),
        )
    };
    let (n, own) = sector(0.0);
    let (m, between) = sector(0.5);
    if far < ROSE[0] {
        story(
            piece,
            p,
            radius * ROSE[0] - 0.05,
            seed.wrapping_mul(5).wrapping_add(1),
        );
    } else if far < ROSE[1] {
        // Twelve petals, each with an angel.
        let c = own - Vec2::new(0.0, radius * (ROSE[0] + 0.02));
        let long = radius * (ROSE[1] - ROSE[0]);
        let id = hash(seed, n, 111);
        let size = long * 0.84;
        Person {
            wings: true,
            halo: Some(Glass::Gold),
            ..Person::any(id)
        }
        .draw(piece, (c - Vec2::new(0.0, 0.05)) / size, size);
        let glass = if n & 1 == 0 { Glass::Blue } else { Glass::Ruby };
        net(
            piece,
            c,
            0.13,
            [glass, if n & 1 == 0 { Glass::Ruby } else { Glass::Gold }],
            id,
        );
    } else {
        let c = between - Vec2::new(0.0, radius * ROSE[2]);
        let round = radius * ROSE[3] - 0.045;
        if c.length() < radius * ROSE[3] {
            story(piece, c, round, hash(seed, m, 113));
        }
        let glass = if n & 1 == 0 { Glass::Ruby } else { Glass::Blue };
        net(piece, own, 0.12, [glass, Glass::Gold], seed ^ 9);
    }
}

/// Where the parts of a [`Window::Rose`] are, as parts of its radius: the edge of its middle, the edge
/// of its petals, and the middles and the radius of the twelve circles outside.
pub const ROSE: [f32; 4] = [0.24, 0.70, 0.843, 0.150];

/// How deep below the edge of the stone this place of a window is, in metres: less than nothing where
/// there is glass to see. The bars are those of [`crate::craft::tracery`] and
/// [`crate::craft::rose_tracery`], 13 cm wide.
fn covered(kind: Window, p: Vec2, metres: Vec2) -> f32 {
    const HALF: f32 = 0.065;
    // As far as the rounds of the wall reach into the opening.
    const EDGE: f32 = 0.05;
    let along = |count: f32| {
        let wide = metres.x / count;
        let i = libm::floorf(p.x / wide).clamp(0.0, count - 1.0);
        (wide, Vec2::new(p.x - (i + 0.5) * wide, p.y))
    };
    match kind {
        Window::Stories | Window::Pale => {
            let (wide, p) = along(2.0);
            let spring = metres.y - wide * 0.866_025_4;
            let light = p - Vec2::new(wide / 4.0 * p.x.signum(), 0.0);
            let round = p - Vec2::new(0.0, spring + wide * 0.559_017);
            [
                pointed(p, wide, spring) + EDGE,
                HALF - pointed(light, wide / 2.0, spring).abs(),
                0.9 * HALF - (round.length() - wide / 4.0).abs(),
            ]
            .into_iter()
            .fold(f32::MIN, f32::max)
        }
        Window::People => {
            let (wide, p) = along(3.0);
            pointed(p, wide, metres.y - wide * 0.866_025_4)
        }
        Window::Rose => {
            use std::f32::consts::FRAC_PI_6;
            let p = p - metres / 2.0;
            let radius = metres.x / 2.0;
            let far = p.length();
            let turn = libm::atan2f(p.x, p.y) / FRAC_PI_6;
            let sector = |shift: f32| {
                let (sin, cos) = libm::sincosf((libm::roundf(turn + shift) - shift) * FRAC_PI_6);
                Vec2::new(p.x * cos - p.y * sin, p.x * sin + p.y * cos)
            };
            let (petal, between) = (sector(0.0), sector(0.5));
            let circle = between - Vec2::new(0.0, radius * ROSE[2]);
            let (sin, cos) = libm::sincosf(FRAC_PI_6 / 2.0);
            let low = 0.545 * radius * cos;
            let bow = Vec2::new(0.545 * radius * sin, radius * ROSE[1] - low);
            let post = far > radius * ROSE[0] && far < radius * 0.545;
            [
                far - radius + 1.7 * HALF,
                1.3 * HALF - (far - radius * ROSE[0]).abs(),
                0.96 * HALF - (circle.length() - radius * ROSE[3]).abs(),
                if post {
                    0.056 - between.x.abs()
                } else {
                    f32::MIN
                },
                if petal.y > low {
                    0.93 * HALF - oval(petal, Vec2::new(0.0, low), bow).abs()
                } else {
                    f32::MIN
                },
            ]
            .into_iter()
            .fold(f32::MIN, f32::max)
        }
    }
}

/// Windows of coloured glass in lead. The picture shows `metres`, and says how much light goes through:
/// about 5% through blue and red, and 70% through what they called white. These two are our guess for
/// glass of 3 mm, as we found no table of measured ones. Rays that are wider than a window see it all at
/// once, so what the wall and the bars of stone cover has a colour that gives the whole picture the
/// average of what one sees.
pub fn leaded(seed: u32, kind: Window, metres: Vec2, side: u32) -> Surface {
    let step = metres / side as f32;
    // As wide as a pixel, so that the lines have no stairs.
    let soft = step.max_element() * 0.7;
    let mut surface = Canvas::new(side, metres, |place| {
        let p = Vec2::new(place.x, 1.0 - place.y) * metres;
        let mut piece = Piece::new();
        let split = |count: f32| {
            let wide = metres.x / count;
            let i = libm::floorf(p.x / wide).clamp(0.0, count - 1.0);
            (
                wide,
                Vec2::new(p.x - (i + 0.5) * wide, p.y),
                hash(seed, i as i32, 1),
            )
        };
        match kind {
            Window::Stories | Window::Pale => {
                let (wide, p, seed) = split(2.0);
                pair(&mut piece, p, wide, metres.y, kind == Window::Pale, seed);
            }
            Window::People => {
                let (wide, p, seed) = split(3.0);
                people(&mut piece, p, wide, metres.y, seed);
            }
            Window::Rose => rose(&mut piece, p - metres / 2.0, metres.x / 2.0, seed),
        }
        let (glass, id) = piece.glass.unwrap_or((Glass::Blue, 0));
        let cloud = layers(place * 40.0, IVec2::splat(40), 3, seed ^ 2);
        let streak = layers(
            place * Vec2::new(90.0, 24.0),
            IVec2::new(90, 24),
            3,
            seed ^ 3,
        );
        // No two sheets came out of the oven alike, and thicker glass has a purer colour (Beer and
        // Lambert).
        let deep = 0.92 + 0.62 * unit(hash(id, 1, 5)) + 0.16 * cloud + 0.14 * streak;
        let through = Vec3::from(glass.through().to_array().map(|c| libm::powf(c, deep)));
        // Dirt of centuries sits along the lead.
        let dirt = 0.80 - 0.34 * libm::expf(-piece.lead / 0.008) - 0.14 * (cloud * 0.5 + 0.5);
        let lead = 1.0 - smooth(0.0035 - soft, 0.0035 + soft, piece.lead);
        Dot::new(
            through * (piece.paint * dirt * (1.0 - lead)).max(0.0) + 0.002,
            0.0,
            0.0,
        )
    })
    .hiding(0.03, |place| {
        covered(kind, Vec2::new(place.x, 1.0 - place.y) * metres, metres)
    })
    .finish(Matter {
        thin: true,
        clear: 1.0,
        bend: 1.52,
        ..Matter::default()
    });
    surface.matter.rough = 0.0;
    surface
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mesh;
    use crate::craft::paint::bright;
    use crate::craft::{rose_tracery, tracery};

    #[test]
    fn coloured_windows_let_through_some_of_the_light() {
        for (kind, metres, low, high) in [
            (Window::Stories, Vec2::new(4.8, 6.0), 0.05, 0.16),
            (Window::Pale, Vec2::new(4.8, 4.7), 0.20, 0.50),
            (Window::People, Vec2::new(4.5, 12.0), 0.05, 0.22),
            (Window::Rose, Vec2::splat(6.1), 0.05, 0.16),
        ] {
            let through = leaded(3, kind, metres, 512).reflects();
            assert!((low..high).contains(&through), "{kind:?}: {through}");
        }
        assert!(bright(Glass::White.through()) > 0.65);
    }

    /// A ray that is wider than a window gets the average of the whole picture. It has to be that of the
    /// glass one sees between the bars.
    #[test]
    fn covered_glass_is_as_bright_as_the_rest() {
        const SIDE: usize = 512;
        for (kind, metres, windows) in [
            (Window::Stories, Vec2::new(4.8, 6.0), 2),
            (Window::Pale, Vec2::new(4.8, 4.7), 2),
            (Window::People, Vec2::new(4.5, 12.0), 3),
            (Window::Rose, Vec2::splat(6.1), 1),
        ] {
            let size = Vec2::new(metres.x / windows as f32, metres.y);
            let radius = metres.x / 2.0;
            let bars = match kind {
                Window::Stories | Window::Pale => tracery(size, 0.13, 0.26),
                Window::People => Mesh::default(),
                Window::Rose => rose_tracery(radius, 0.13, 0.30),
            };
            let spring = size.y - size.x * 0.866_025_4;
            // The wall around the opening, and then the bars.
            let mut open: Vec<bool> = (0..SIDE * SIDE)
                .map(|i| {
                    let p = place(i % SIDE, i / SIDE, metres);
                    if kind == Window::Rose {
                        return (p - metres / 2.0).length() < radius;
                    }
                    let x = p.x.rem_euclid(size.x) - size.x / 2.0;
                    let edge = if kind == Window::People { 0.0 } else { 0.05 };
                    pointed(Vec2::new(x, p.y), size.x, spring) < -edge
                })
                .collect();
            for n in 0..windows {
                let middle = if kind == Window::Rose {
                    metres / 2.0
                } else {
                    Vec2::new((n as f32 + 0.5) * size.x, 0.0)
                };
                for face in &bars.faces {
                    let corners = face.map(|i| bars.points[i as usize].truncate() + middle);
                    shade(&mut open, corners, metres);
                }
            }
            let picture = leaded(3, kind, metres, SIDE as u32).colour.pixels;
            let light = |of: &dyn Fn(usize) -> bool| {
                let some: Vec<f32> = (0..picture.len())
                    .filter(|&i| of(i))
                    .map(|i| {
                        let [r, g, b, _] = picture[i];
                        bright(crate::craft::paint::srgb(r, g, b))
                    })
                    .collect();
                some.iter().sum::<f32>() / some.len() as f32
            };
            let (seen, all) = (light(&|i| open[i]), light(&|_| true));
            let part = open.iter().filter(|o| **o).count() as f32 / open.len() as f32;
            println!("{kind:?}: {seen:.4} seen in {part:.2}, {all:.4} in all");
            assert!((all / seen - 1.0).abs() < 0.03, "{kind:?}: {all} {seen}");
            // Nothing that one sees is blank.
            let blank = (0..open.len())
                .filter(|&i| {
                    open[i] && covered(kind, place(i % SIDE, i / SIDE, metres), metres) > 0.03
                })
                .count();
            println!("{blank} blank");
            assert!(blank < open.len() / 1000, "{kind:?}: {blank}");
        }

        /// Where a dot of the picture is, from the lower left corner.
        fn place(x: usize, y: usize, metres: Vec2) -> Vec2 {
            let p = (Vec2::new(x as f32, y as f32) + 0.5) / SIDE as f32;
            Vec2::new(p.x, 1.0 - p.y) * metres
        }

        /// Mark what a triangle covers.
        fn shade(open: &mut [bool], corners: [Vec2; 3], metres: Vec2) {
            let [a, b, c] = corners
                .map(|p| Vec2::new(p.x / metres.x, 1.0 - p.y / metres.y) * SIDE as f32 - 0.5);
            let (low, high) = (a.min(b).min(c).ceil(), a.max(b).max(c).floor());
            let last = SIDE as f32 - 1.0;
            for y in low.y.max(0.0) as usize..=high.y.clamp(-1.0, last) as usize {
                for x in low.x.max(0.0) as usize..=high.x.clamp(-1.0, last) as usize {
                    let p = Vec2::new(x as f32, y as f32);
                    let sides = [(a, b), (b, c), (c, a)].map(|(a, b)| (b - a).perp_dot(p - a));
                    if sides.iter().all(|s| *s >= 0.0) || sides.iter().all(|s| *s <= 0.0) {
                        open[y * SIDE + x] = false;
                    }
                }
            }
        }
    }
}
