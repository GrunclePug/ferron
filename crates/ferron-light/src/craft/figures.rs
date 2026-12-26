//! Carved people and an eagle, as they stand in old churches: made of distances, like clay.

use glam::{Vec2, Vec3};

use super::noise::{hash, smooth, unit};
use super::sculpt::{block, both, egg, melt, sculpt, stick, without};
use crate::Mesh;

/// What a [`figure`] does with its hands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hands {
    /// Laid together before the chest.
    Praying,
    /// Both hold a closed book.
    Book,
    /// One is raised, and the other holds the coat.
    Blessing,
    /// One holds something long at the right side of the figure, which stands 27 cm beside it.
    Staff,
}

/// Who a [`figure`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Figure {
    /// What the hands do.
    pub hands: Hands,
    /// A beard and long hair, or else a veil.
    pub beard: bool,
    /// Another number has other folds.
    pub seed: u32,
}

/// The robe: its height, and how far it goes to the sides and to the front.
const ROBE: [[f32; 3]; 10] = [
    [0.00, 0.235, 0.185],
    [0.10, 0.222, 0.172],
    [0.45, 0.200, 0.155],
    [0.80, 0.190, 0.148],
    [1.02, 0.168, 0.125],
    [1.20, 0.188, 0.130],
    [1.32, 0.196, 0.112],
    [1.385, 0.165, 0.092],
    [1.43, 0.095, 0.070],
    [1.48, 0.058, 0.056],
];

fn along(rows: &[[f32; 3]], y: f32) -> Vec2 {
    let i = rows
        .iter()
        .rposition(|row| row[0] <= y)
        .unwrap_or(0)
        .min(rows.len() - 2);
    let t = smooth(rows[i][0], rows[i + 1][0], y);
    let at = |i: usize| Vec2::new(rows[i][1], rows[i][2]);
    at(i).lerp(at(i + 1), t)
}

/// Cloth in folds: round backs with narrow valleys between them, from 0 to 1.
fn fold(turn: f32) -> f32 {
    let deep = libm::sinf(turn).abs();
    libm::sqrtf(deep * deep + 0.02) - 0.14
}

/// The distance to an ellipse.
fn oval(p: Vec2, half: Vec2) -> f32 {
    let (a, b) = ((p / half).length(), (p / (half * half)).length());
    if b < 1e-9 {
        -half.min_element()
    } else {
        a * (a - 1.0) / b
    }
}

/// A person in a robe and a coat, 1.72 m high, who stands at the origin and looks towards `z`: first
/// the body, with triangles of `cell` metres, and then the head, which has finer ones.
pub fn figure(who: Figure, cell: f32) -> [Mesh; 2] {
    let r = |i: u32| unit(hash(who.seed, i as i32, 41));
    let phases: [f32; 6] = std::array::from_fn(|i| r(i as u32) * std::f32::consts::TAU);
    // The weight is on one leg, as with all figures of that time.
    let lean = if r(8) < 0.5 { 1.0 } else { -1.0 };
    let sway = move |y: f32| lean * 0.022 * libm::sinf((y - 0.1) * 2.6);
    let shoulder = |side: f32| Vec3::new(side * 0.165 + sway(1.33), 1.33, -0.005);
    // Shoulder, elbow and hand of both arms.
    let arm = |side: f32| -> [Vec3; 3] {
        let s = shoulder(side);
        let elbow = Vec3::new(side * 0.232, 1.055, 0.035);
        let hand = match (who.hands, side > 0.0) {
            (Hands::Praying, _) => Vec3::new(side * 0.018, 1.215, 0.205),
            (Hands::Book, true) => Vec3::new(0.055, 1.08, 0.205),
            (Hands::Book, false) => Vec3::new(-0.075, 1.17, 0.195),
            (Hands::Blessing, true) => Vec3::new(0.150, 1.00, 0.185),
            (Hands::Blessing, false) => Vec3::new(-0.205, 1.315, 0.190),
            (Hands::Staff, true) => Vec3::new(0.065, 1.02, 0.185),
            (Hands::Staff, false) => Vec3::new(-0.27, 1.14, 0.135),
        };
        let elbow = match (who.hands, side > 0.0) {
            (Hands::Blessing | Hands::Staff, false) => Vec3::new(-0.245, 1.075, 0.02),
            _ => elbow,
        };
        [s, elbow, hand]
    };
    let arms = [arm(-1.0), arm(1.0)];
    let body = move |p: Vec3| {
        let q = Vec2::new(p.x - sway(p.y), p.z);
        let half = along(&ROBE, p.y);
        let turn = libm::atan2f(q.x / half.x, q.y / half.y);
        let front = 0.5 + 0.5 * libm::cosf(turn);
        // Folds of the robe hang down, and get deeper on the way.
        let low = smooth(1.20, 0.15, p.y);
        let drift = 0.35 * libm::sinf(p.y * 2.1 + phases[0]);
        // The foot of the leg that carries nothing pushes the robe forward.
        let knee = 0.026
            * smooth(
                0.12,
                0.0,
                (Vec2::new(q.x + lean * 0.085, p.y - 0.47) * Vec2::new(1.0, 0.33)).length(),
            )
            * front;
        // The coat lies over the shoulders and is open before the chest. Its lower edge runs around
        // the figure, higher on one side.
        let hem =
            0.40 + 0.20 * libm::sinf(turn * lean * 0.5 + 0.5) + 0.012 * libm::cosf(turn * 10.0);
        let open = if front > 0.5 {
            (0.040 + 0.05 * smooth(1.38, 1.05, p.y)) * smooth(0.98, 1.05, p.y) - q.x.abs()
        } else {
            -0.05
        };
        let covered = smooth(hem - 0.015, hem + 0.015, p.y) * smooth(0.012, -0.012, open);
        let folds = low
            * (1.0 - covered)
            * (0.030 * fold(5.0 * turn + phases[1] + drift)
                + 0.010 * fold(8.0 * turn + phases[2] - drift));
        let robe = oval(q, half + folds + knee);
        let robe = both(robe, (-p.y).max(p.y - 1.49), 0.006);
        // Before the legs its folds hang from one side to the other like chains, and at the back and at
        // the sides they fall down.
        let hang = p.y - 0.50 * q.x * lean - 2.4 * q.x * q.x;
        let middle = smooth(0.55, 0.85, front);
        let chains = middle * smooth(1.10, 0.90, p.y) * 0.024 * fold(hang * 21.0 + phases[3]);
        let falls =
            (1.0 - middle) * (0.25 + 0.75 * low) * 0.026 * fold(4.5 * turn + phases[4] + drift);
        let coat = oval(q, half + 0.024 + chains + falls + knee);
        let coat = both(coat, (hem - p.y).max(p.y - 1.415), 0.010);
        let coat = both(coat, open, 0.008);
        let mut all = melt(robe, coat, 0.008);
        // Sleeves that are wide at the hands.
        for [s, e, h] in arms {
            // Cloth in creases around the arm, askew.
            let askew = (h - e).normalize() + Vec3::new(0.0, 0.35, 0.25);
            let creases = 0.0065 * fold(p.dot(askew) * 40.0 + phases[5]);
            let upper = stick(p, s, e, 0.056, 0.050) - creases * 0.7;
            let end = e.lerp(h, 0.80);
            let lower = stick(p, e, end, 0.048, 0.045) - creases;
            // Cloth that hangs from the lower arm.
            let falls = {
                let t = ((p - e).dot(end - e) / (end - e).length_squared()).clamp(0.0, 1.0);
                let on = e.lerp(end, t);
                let d = p - on;
                let deep = 0.06 + 0.13 * t;
                oval(
                    Vec2::new(Vec2::new(d.x, d.z).length(), (d.y + deep * 0.5) * 0.6),
                    Vec2::new(0.034 + 0.004 * libm::sinf(p.y * 70.0), deep * 0.42),
                )
            };
            let sleeve = melt(melt(upper, lower, 0.03), falls, 0.03);
            all = melt(all, sleeve, 0.022);
            // The hand: a palm and fingers.
            let way = (h - e).normalize();
            let up = match who.hands {
                Hands::Praying => Vec3::new(0.0, 0.92, 0.38).normalize(),
                Hands::Blessing if h.y > 1.2 => Vec3::new(0.05, 1.0, 0.05).normalize(),
                _ => way,
            };
            let palm = stick(p, end, h, 0.026, 0.027);
            let mut hand = palm;
            let side = up.cross(way).normalize_or(Vec3::X);
            let side = if side.length() < 0.5 { Vec3::X } else { side };
            for k in 0..4 {
                let off = side * (k as f32 - 1.5) * 0.0145;
                let bent = matches!(who.hands, Hands::Blessing) && h.y > 1.2 && k > 1;
                let long = if bent { 0.03 } else { 0.078 };
                hand = melt(
                    hand,
                    stick(p, h + off, h + off + up * long, 0.0095, 0.0075),
                    0.008,
                );
            }
            all = melt(all, hand, 0.006);
        }
        if who.hands == Hands::Book {
            let q = p - Vec3::new(-0.01, 1.135, 0.215);
            let q = Vec3::new(q.x * 0.985 + q.y * 0.17, q.y * 0.985 - q.x * 0.17, q.z);
            all = melt(all, block(q, Vec3::new(0.078, 0.108, 0.022), 0.004), 0.004);
        }
        // Tips of the shoes.
        for side in [-1.0_f32, 1.0] {
            let toe = egg(
                p - Vec3::new(side * 0.075, 0.022, 0.185),
                Vec3::new(0.042, 0.030, 0.085),
            );
            all = melt(all, both(toe, -p.y, 0.004), 0.008);
        }
        all
    };
    let body = sculpt(
        Vec3::new(-0.37, -0.02, -0.27) - 1.2 * cell,
        Vec3::new(0.37, 1.50, 0.34) + 1.2 * cell,
        cell,
        body,
    );
    // The head looks down a little, to the people.
    let (sin, cos) = libm::sincosf(0.16);
    let (s2, c2) = libm::sincosf(lean * 0.16);
    let middle = Vec3::new(sway(1.6) * 1.4, 1.575, 0.012);
    let head = move |p: Vec3| {
        let neck = stick(
            p,
            Vec3::new(sway(1.4), 1.42, -0.005),
            middle - Vec3::Y * 0.02,
            0.052,
            0.046,
        );
        let d = p - middle;
        let d = Vec3::new(d.x * c2 - d.z * s2, d.y, d.x * s2 + d.z * c2);
        let q = Vec3::new(d.x, d.y * cos + d.z * sin, d.z * cos - d.y * sin);
        let a = Vec3::new(q.x.abs(), q.y, q.z);
        let mut face = melt(
            egg(
                q - Vec3::new(0.0, 0.028, -0.004),
                Vec3::new(0.071, 0.088, 0.086),
            ),
            egg(
                q - Vec3::new(0.0, -0.040, 0.022),
                Vec3::new(0.050, 0.060, 0.060),
            ),
            0.035,
        );
        // Brows, nose, eyes under their lids, cheeks, lips and chin.
        face = melt(
            face,
            stick(
                a,
                Vec3::new(0.008, 0.026, 0.080),
                Vec3::new(0.044, 0.024, 0.066),
                0.007,
                0.006,
            ),
            0.014,
        );
        face = without(
            face,
            egg(
                a - Vec3::new(0.027, 0.004, 0.088),
                Vec3::new(0.018, 0.013, 0.014),
            ),
            0.010,
        );
        face = melt(
            face,
            egg(
                a - Vec3::new(0.027, 0.003, 0.068),
                Vec3::new(0.0135, 0.0105, 0.0135),
            ),
            0.003,
        );
        face = melt(
            face,
            stick(
                q,
                Vec3::new(0.0, 0.022, 0.082),
                Vec3::new(0.0, -0.018, 0.101),
                0.0065,
                0.0095,
            ),
            0.010,
        );
        face = melt(
            face,
            egg(
                a - Vec3::new(0.009, -0.021, 0.090),
                Vec3::new(0.0075, 0.006, 0.009),
            ),
            0.005,
        );
        face = melt(
            face,
            egg(
                a - Vec3::new(0.036, -0.020, 0.058),
                Vec3::new(0.020, 0.022, 0.018),
            ),
            0.022,
        );
        face = melt(
            face,
            egg(
                q - Vec3::new(0.0, -0.043, 0.079),
                Vec3::new(0.021, 0.0055, 0.010),
            ),
            0.004,
        );
        face = melt(
            face,
            egg(
                q - Vec3::new(0.0, -0.054, 0.077),
                Vec3::new(0.017, 0.0060, 0.010),
            ),
            0.004,
        );
        face = melt(
            face,
            egg(
                q - Vec3::new(0.0, -0.080, 0.068),
                Vec3::new(0.018, 0.014, 0.014),
            ),
            0.014,
        );
        let mut all = melt(face, neck, 0.020);
        let strand = |x: f32| 0.0034 * libm::sinf(x);
        if who.beard {
            let wave =
                strand(q.x * 330.0 + 5.0 * libm::sinf(q.y * 42.0)) + strand(q.y * 130.0) * 0.4;
            let beard = melt(
                egg(
                    q - Vec3::new(0.0, -0.105, 0.058),
                    Vec3::new(0.040, 0.066, 0.034),
                ),
                stick(
                    a,
                    Vec3::new(0.056, -0.018, 0.022),
                    Vec3::new(0.022, -0.080, 0.062),
                    0.016,
                    0.022,
                ),
                0.02,
            );
            let lip = stick(
                a,
                Vec3::new(0.003, -0.034, 0.090),
                Vec3::new(0.030, -0.056, 0.074),
                0.0065,
                0.0060,
            );
            all = melt(all, melt(beard, lip, 0.006) - wave, 0.005);
            // Hair, with a parting, down to the shoulders.
            let wave = strand(libm::atan2f(q.x, -q.z) * 30.0 + 4.0 * libm::sinf(q.y * 38.0));
            let hood = without(
                egg(
                    q - Vec3::new(0.0, 0.034, -0.016),
                    Vec3::new(0.083, 0.096, 0.097),
                ),
                egg(
                    q - Vec3::new(0.0, -0.030, 0.085),
                    Vec3::new(0.064, 0.088, 0.070),
                ),
                0.012,
            );
            let falls = stick(
                a,
                Vec3::new(0.068, 0.015, -0.018),
                Vec3::new(0.086, -0.165, -0.020),
                0.028,
                0.030,
            );
            let back = stick(
                q,
                Vec3::new(0.0, 0.0, -0.062),
                Vec3::new(0.0, -0.17, -0.060),
                0.055,
                0.060,
            );
            all = melt(all, melt(melt(hood, falls, 0.02), back, 0.03) - wave, 0.004);
        } else {
            // A veil that falls on the shoulders.
            let wave = 0.0045
                * libm::cosf(libm::atan2f(q.x, -q.z) * 11.0 + 1.0)
                * smooth(0.02, -0.12, q.y);
            let cap = egg(
                q - Vec3::new(0.0, 0.032, -0.012),
                Vec3::new(0.086, 0.099, 0.100),
            );
            let falls = {
                let t = smooth(0.02, -0.16, q.y);
                oval(
                    Vec2::new(q.x, q.z + 0.018 + 0.012 * t),
                    Vec2::new(0.084 + 0.052 * t, 0.090 + 0.006 * t),
                )
            };
            let falls = both(falls, (q.y - 0.02).max(-0.170 - q.y), 0.006);
            let veil = melt(cap, falls, 0.02) - wave;
            let veil = without(
                veil,
                egg(
                    q - Vec3::new(0.0, -0.034, 0.095),
                    Vec3::new(0.060, 0.105, 0.088),
                ),
                0.008,
            );
            // Hair with a parting below it.
            let hair = egg(
                q - Vec3::new(0.0, 0.032, -0.004),
                Vec3::new(0.0765, 0.091, 0.092),
            ) - strand(q.x.abs() * 190.0 + q.y * 80.0) * 0.6;
            let hair = without(
                hair,
                egg(
                    q - Vec3::new(0.0, -0.026, 0.085),
                    Vec3::new(0.056, 0.086, 0.060),
                ),
                0.010,
            );
            all = melt(melt(all, hair, 0.003), veil, 0.004);
        }
        both(all, 1.375 - p.y, 0.004)
    };
    let head = sculpt(
        middle + Vec3::new(-0.175, -0.215, -0.165) - 0.6 * cell,
        middle + Vec3::new(0.175, 0.175, 0.165) + 0.6 * cell,
        cell * 0.47,
        head,
    );
    [body, head]
}

/// An eagle with open wings that carries a book on its back, 62 cm high, on a ball around the origin.
/// It looks towards `-z`, and the book lies on the side of `z`.
pub fn eagle(cell: f32) -> Mesh {
    let feathers = |a: f32, b: f32| {
        // Rows like tiles on a roof.
        let row = libm::floorf(a);
        let x = b + 0.5 * (row.rem_euclid(2.0));
        let tip = (x - libm::floorf(x) - 0.5).abs() * 2.0;
        let t = a - row;
        0.0060 * (1.0 - t) * smooth(1.0, 0.55, tip * 0.8 + 0.4 * (1.0 - t) * tip)
    };
    let shape = move |p: Vec3| {
        let a = Vec3::new(p.x.abs(), p.y, p.z);
        let ball = p.length() - 0.105;
        // Legs with claws around the ball.
        let mut all = ball;
        all = melt(
            all,
            stick(
                a,
                Vec3::new(0.055, 0.085, -0.02),
                Vec3::new(0.060, 0.215, 0.0),
                0.020,
                0.044,
            ),
            0.012,
        );
        for k in 0..3 {
            let x = 0.030 + 0.028 * k as f32;
            let toe = stick(
                a,
                Vec3::new(0.055, 0.100, -0.030),
                Vec3::new(x, 0.060, -0.092),
                0.013,
                0.008,
            );
            all = melt(all, toe, 0.008);
        }
        // The body leans forward.
        let axis = Vec3::new(0.0, 0.85, -0.42).normalize();
        let d = p - Vec3::new(0.0, 0.315, -0.015);
        let h = d.dot(axis);
        let out = d - axis * h;
        let turn = libm::atan2f(out.x, -out.z);
        let body = egg(
            Vec3::new(out.x, h, out.length() * out.z.signum()),
            Vec3::new(0.108, 0.175, 0.108),
        );
        let body = both(body, out.length() - 0.115, 0.03);
        all = melt(all, body - feathers(h * 26.0, turn * 3.2), 0.02);
        // Neck, head and beak.
        let neck = stick(
            p,
            Vec3::new(0.0, 0.42, -0.075),
            Vec3::new(0.0, 0.545, -0.110),
            0.072,
            0.046,
        );
        all = melt(all, neck - 0.5 * feathers(p.y * 40.0, turn * 3.2), 0.03);
        all = melt(
            all,
            egg(
                p - Vec3::new(0.0, 0.562, -0.128),
                Vec3::new(0.043, 0.041, 0.060),
            ),
            0.015,
        );
        all = melt(
            all,
            stick(
                p,
                Vec3::new(0.0, 0.558, -0.165),
                Vec3::new(0.0, 0.548, -0.208),
                0.021,
                0.012,
            ),
            0.008,
        );
        all = melt(
            all,
            stick(
                p,
                Vec3::new(0.0, 0.548, -0.206),
                Vec3::new(0.0, 0.522, -0.214),
                0.011,
                0.004,
            ),
            0.006,
        );
        all = melt(
            all,
            stick(
                a,
                Vec3::new(0.022, 0.582, -0.150),
                Vec3::new(0.037, 0.578, -0.115),
                0.007,
                0.007,
            ),
            0.005,
        );
        // Wings go up and out, and are flat behind, where the book lies.
        let b = a - Vec3::new(0.075, 0.36, -0.01);
        let (sin, cos) = libm::sincosf(0.62);
        let w = Vec2::new(b.x * cos + b.y * sin * 0.55, b.y * cos - b.x * sin * 0.35);
        let far = 0.29;
        let edge = {
            let t = (w.x / far).clamp(0.0, 1.0);
            let high = 0.13 + 0.10 * libm::sinf(t * 2.2);
            let low = -0.12 - 0.16 * t * (1.0 - 0.35 * t) - 0.022 * fold(w.x / 1.25 * 78.0);
            (w.y - high).max(low - w.y).max(w.x - far).max(-w.x - 0.05)
        };
        let thick = 0.016 - 0.010 * smooth(0.0, far, w.x);
        // Small feathers above, and long ones below that open like a fan.
        let fan = w.x / (1.0 + 0.9 * (0.05 - w.y).max(0.0));
        let long = 0.0085 * fold(fan * 78.0)
            + 0.0015
                * libm::cosf(w.y * 240.0 + 60.0 * (fan * 24.8 - libm::roundf(fan * 24.8)).abs());
        let small = feathers(-w.y * 34.0 + 0.4, w.x * 30.0) + 0.004;
        let more = small + (long - small) * smooth(0.005, -0.02, w.y);
        let face = (b.z - 0.10 * w.x + 0.05 * w.y).abs() - thick - more;
        all = melt(all, both(edge, face, 0.010), 0.018);
        // The tail.
        let t = p - Vec3::new(0.0, 0.145, 0.105);
        let tail = both(
            (t.z - 0.16 * t.y - 0.02).abs() - 0.011 - 0.003 * libm::cosf(t.x * 170.0),
            (t.x.abs() - 0.050 + 0.22 * t.y).max(t.y.abs() - 0.115),
            0.008,
        );
        melt(all, tail, 0.025)
    };
    sculpt(
        Vec3::new(-0.52, -0.14, -0.26),
        Vec3::new(0.52, 0.80, 0.24),
        cell,
        shape,
    )
}
