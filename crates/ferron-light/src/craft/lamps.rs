//! Lamps, and the shapes in them that shine. What shines is a mesh of its own with few triangles:
//! [`crate::craft::Kit::lamp`] makes a material for it with real lumens.
//!
//! | Lamp | Lumens | Kelvins |
//! |---|---|---|
//! | [`flame`] of a candle | 12 | 1,850 |
//! | [`filament`] of 40 W in clear glass | 250 | 2,200 |
//! | [`globe`] as a warm lamp for a room | 800 | 2,700 |
//! | [`globe`] over a kitchen | 1,100 | 3,000 |
//! | [`neon`], a metre of it | 100 to 800 | one colour |

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::Mesh;
use crate::craft::Skin;
use crate::craft::kit::{Assembly, at};
use crate::craft::letters::words;
use crate::craft::noise::Dice;
use crate::craft::shapes::{bow, curve, lathe, rounded, shell, sweep, tube};

/// A lamp without its light, and where that belongs.
#[derive(Clone, Debug)]
pub struct Lamp {
    /// Everything that doesn't shine.
    pub body: Assembly,
    /// Where the shape goes that shines: a [`globe`], a [`filament`] or a [`flame`] for each.
    pub lights: Vec<Affine3A>,
}

/// The wire of an old light bulb: it goes up and down eight times around a glass rod. It hangs from the
/// origin, and is 7 cm long. The wire is three times as thick as a real one, so that a picture can show
/// it.
pub fn filament() -> Mesh {
    let mut path = vec![];
    for i in 0..=8 {
        let (sin, cos) = libm::sincosf(i as f32 / 8.0 * std::f32::consts::TAU * 0.94);
        let (r, y) = if i % 2 == 0 {
            (0.009, -0.004)
        } else {
            (0.013, -0.070)
        };
        path.push(Vec3::new(r * cos, y, r * sin));
    }
    let wire = [
        Vec2::new(0.0004, 0.0),
        Vec2::new(-0.0002, 0.00035),
        Vec2::new(-0.0002, -0.00035),
    ];
    Mesh::joined(path.windows(2).map(|w| sweep(w, &wire, Vec3::X, 0.1)))
}

/// The rest of a light bulb around a [`filament`], hanging from the origin: a holder of brass, a clear
/// bulb 6.4 cm wide, whose glass is a thin sheet, and the rod inside.
pub fn bulb(glass: Skin, brass: Skin) -> Assembly {
    let mut all = Assembly::new();
    let outside = curve(
        &[
            Vec2::new(0.0, -0.142),
            Vec2::new(0.012, -0.139),
            Vec2::new(0.026, -0.126),
            Vec2::new(0.032, -0.102),
            Vec2::new(0.028, -0.074),
            Vec2::new(0.019, -0.046),
            Vec2::new(0.0145, -0.022),
            Vec2::new(0.0135, -0.004),
        ],
        4,
    );
    all.add(glass, lathe(&outside, 28, 1.0));
    all.add(brass, lathe(&holder(), 24, 0.5));
    let rod = [
        Vec2::new(0.0, -0.062),
        Vec2::new(0.0016, -0.060),
        Vec2::new(0.0016, -0.002),
    ];
    all.add(glass, lathe(&rod, 10, 0.8));
    all
}

/// The outline of a holder for a bulb, from `y = -0.006` up to 0.05.
fn holder() -> Vec<Vec2> {
    [
        [0.0, -0.002],
        [0.014, -0.002],
        [0.015, -0.008],
        [0.0195, -0.008],
        [0.0205, -0.006],
        [0.0205, 0.004],
        [0.0190, 0.006],
        [0.0190, 0.010],
        [0.0205, 0.012],
        [0.0205, 0.034],
        [0.0170, 0.042],
        [0.0070, 0.046],
        [0.0060, 0.054],
        [0.0, 0.054],
    ]
    .map(Vec2::from)
    .to_vec()
}

/// A ball that shines, such as a frosted bulb, around the origin.
pub fn globe(radius: f32) -> Mesh {
    let mut line = bow(radius, -90.0, 90.0, 6);
    line[0].x = 0.0;
    line[6].x = 0.0;
    lathe(&line, 10, 1.0)
}

/// The flame of a candle, 3 cm high, from the origin up.
pub fn flame() -> Mesh {
    let line = [
        [0.0, 0.0],
        [0.0032, 0.003],
        [0.0046, 0.008],
        [0.0040, 0.014],
        [0.0022, 0.022],
        [0.0, 0.031],
    ]
    .map(Vec2::from);
    lathe(&line, 7, 1.2)
}

/// A candle that stands at the origin and burned for a while: its flame belongs at the returned place.
pub fn candle(high: f32, radius: f32, wax: Skin, wick: Skin, seed: u32) -> Lamp {
    let mut body = Assembly::new();
    let mut dice = Dice::new(seed);
    let line = [
        Vec2::new(0.0, 0.0),
        Vec2::new(radius, 0.0),
        Vec2::new(radius, high * 0.6),
        Vec2::new(radius * 0.99, high - 0.004),
        Vec2::new(radius * 0.93, high),
        Vec2::new(radius * 0.84, high - 0.001),
        Vec2::new(radius * 0.60, high - radius * 0.22),
        Vec2::new(radius * 0.25, high - radius * 0.28),
        Vec2::new(0.0, high - radius * 0.28),
    ];
    body.add(wax, lathe(&line, 20, 0.7));
    // Wax that ran down.
    for _ in 0..2 + dice.below(3) {
        let (sin, cos) = libm::sincosf(dice.unit() * std::f32::consts::TAU);
        let out = Vec3::new(sin, 0.0, cos) * radius;
        let long = high * dice.within(0.12, 0.5);
        let path = [
            out * 0.92 + Vec3::Y * (high - 0.001),
            out * 1.0 + Vec3::Y * (high - 0.004),
            out * 1.01 + Vec3::Y * (high - long * 0.6),
            out * 1.01 + Vec3::Y * (high - long),
        ];
        body.add(wax, tube(&path, |t| 0.0014 + 0.0012 * t * t, 8));
    }
    let top = high - radius * 0.28;
    let bend = [
        Vec3::new(0.0, top - 0.002, 0.0),
        Vec3::new(0.0002, top + 0.005, 0.0),
        Vec3::new(0.0014, top + 0.009, 0.0004),
    ];
    body.add(wick, tube(&bend, |_| 0.0007, 6));
    Lamp {
        body,
        lights: vec![at(0.0008, top + 0.0075, 0.0) * Affine3A::from_rotation_y(dice.unit() * 6.0)],
    }
}

/// A stick for a candle, `high` metres high, turned on a lathe.
pub fn candlestick(high: f32, metal: Skin) -> Assembly {
    let mut all = Assembly::new();
    let h = high;
    let mut line = vec![Vec2::ZERO];
    line.extend(curve(
        &[
            Vec2::new(0.052, 0.0),
            Vec2::new(0.054, 0.006),
            Vec2::new(0.044, 0.014),
            Vec2::new(0.018, 0.024),
            Vec2::new(0.010, 0.036),
            Vec2::new(0.017, h * 0.30),
            Vec2::new(0.009, h * 0.38),
            Vec2::new(0.008, h * 0.62),
            Vec2::new(0.015, h * 0.70),
            Vec2::new(0.009, h * 0.78),
            Vec2::new(0.014, h * 0.88),
            Vec2::new(0.028, h - 0.006),
            Vec2::new(0.029, h),
        ],
        4,
    ));
    line.push(Vec2::new(0.024, h - 0.001));
    line.push(Vec2::new(0.012, h - 0.005));
    line.push(Vec2::new(0.0, h - 0.005));
    all.add(metal, lathe(&line, 28, 0.7));
    all
}

/// A ball of paper around the origin, with ribs of wire, as they come from Japan. The paper is a sheet
/// that lets light through.
pub fn lantern(radius: f32, paper: Skin, wire: Skin) -> Lamp {
    let mut body = Assembly::new();
    let ribs = 26;
    let steps = 3;
    let mut line = vec![];
    for i in 0..=ribs * steps {
        let t = i as f32 / (ribs * steps) as f32;
        let turn = (-76.0 + 152.0 * t).to_radians();
        let (sin, cos) = libm::sincosf(turn);
        // The paper hangs in a little between two ribs.
        let phase = (i % steps) as f32 / steps as f32;
        let r = radius * (1.0 - 0.016 * libm::sinf(phase * std::f32::consts::PI));
        line.push(Vec2::new(r * cos, r * sin));
    }
    body.add(paper, lathe(&line, 48, 0.25));
    for side in [-1.0, 1.0] {
        let (sin, cos) = libm::sincosf(76.0_f32.to_radians());
        body.add(
            wire,
            ring(radius * cos, 0.0022, 32, 6).at(0.0, side * radius * sin, 0.0),
        );
    }
    let bow = [
        Vec3::new(-radius * 0.24, radius * 0.97, 0.0),
        Vec3::new(0.0, radius * 1.02, 0.0),
        Vec3::new(radius * 0.24, radius * 0.97, 0.0),
    ];
    body.add(wire, tube(&bow, |_| 0.0016, 6));
    Lamp {
        body,
        lights: vec![at(0.0, radius * 0.1, 0.0)],
    }
}

/// A ring of round wire, lying flat around the origin.
pub fn ring(radius: f32, thick: f32, around: u32, sides: u32) -> Mesh {
    let mut line = bow(thick, 0.0, 360.0, sides);
    line[sides as usize] = line[0];
    let line: Vec<Vec2> = line.iter().map(|p| *p + Vec2::X * radius).collect();
    lathe(&line, around, 1.2)
}

/// A lamp for a desk: a heavy foot, two arms with springs, and a shade of metal that is white inside. Its
/// foot is at the origin, and it leans over towards `x`.
pub fn desk_lamp(paint: Skin, inside: Skin, steel: Skin) -> Lamp {
    let mut body = Assembly::new();
    let foot = [
        [0.0, 0.0],
        [0.088, 0.0],
        [0.090, 0.004],
        [0.088, 0.014],
        [0.078, 0.022],
        [0.024, 0.028],
        [0.016, 0.034],
        [0.014, 0.052],
        [0.0, 0.054],
    ]
    .map(Vec2::from);
    body.add(paint, lathe(&foot, 40, 0.5));
    let low = Vec3::new(0.0, 0.06, 0.0);
    let elbow = Vec3::new(-0.13, 0.36, 0.0);
    let top = Vec3::new(0.19, 0.53, 0.0);
    for (from, to) in [(low, elbow), (elbow, top)] {
        for z in [-0.011, 0.011] {
            let side = Vec3::Z * z;
            body.add(paint, tube(&[from + side, to + side], |_| 0.0042, 10));
        }
        // A spring next to the arm.
        let along = (to - from).normalize();
        let across = along.cross(Vec3::Z);
        let start = from + along * 0.03;
        let coil: Vec<Vec3> = (0..=130)
            .map(|i| {
                let (sin, cos) = libm::sincosf(i as f32 * std::f32::consts::FRAC_PI_4);
                start
                    + along * (i as f32 * 0.00075)
                    + across * (0.0042 * cos)
                    + Vec3::Z * (0.0042 * sin)
            })
            .collect();
        body.add(steel, tube(&coil, |_| 0.0006, 4));
        body.add(steel, tube(&[start, start + along * 0.2], |_| 0.0008, 6));
    }
    let across = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let knob = [
        [0.0, -0.019],
        [0.012, -0.019],
        [0.013, -0.017],
        [0.013, 0.017],
        [0.012, 0.019],
        [0.0, 0.019],
    ]
    .map(Vec2::from);
    for joint in [low, elbow, top] {
        body.add(
            steel,
            lathe(&knob, 20, 0.5).placed(Affine3A::from_translation(joint) * across),
        );
    }
    let head = Affine3A::from_rotation_translation(
        Quat::from_rotation_z(0.42),
        top + Vec3::new(0.026, -0.006, 0.0),
    );
    let outside = curve(
        &[
            Vec2::new(0.076, -0.125),
            Vec2::new(0.070, -0.090),
            Vec2::new(0.052, -0.050),
            Vec2::new(0.030, -0.024),
            Vec2::new(0.026, -0.004),
            Vec2::new(0.026, 0.036),
        ],
        4,
    );
    let mut cap = shell(&outside, 0.0012, 40, 0.8);
    cap = Mesh::joined([
        cap,
        lathe(
            &[
                [0.0, 0.030],
                [0.0255, 0.030],
                [0.0255, 0.040],
                [0.022, 0.046],
                [0.0, 0.047],
            ]
            .map(Vec2::from),
            32,
            0.6,
        ),
    ]);
    body.add(paint, cap.placed(head));
    let liner: Vec<Vec2> = outside
        .iter()
        .map(|p| *p - Vec2::new(0.0016, 0.0) + Vec2::Y * 0.0008)
        .collect();
    body.add(inside, shell(&liner, 0.0008, 40, 0.8).placed(head));
    body.add(
        steel,
        lathe(&holder(), 20, 0.5).placed(head * at(0.0, -0.030, 0.0)),
    );
    Lamp {
        body,
        lights: vec![head * at(0.0, -0.066, 0.0)],
    }
}

/// A shade of cloth or paper, open above and below: a sheet around the origin, from its lower edge
/// with radius `low` to its upper one.
pub fn shade(low: f32, high: f32, tall: f32) -> Mesh {
    lathe(
        &[Vec2::new(low, -tall / 2.0), Vec2::new(high, tall / 2.0)],
        56,
        0.3,
    )
}

/// A lamp with a shade of cloth on a turned foot, for a table: 55 cm high, or on a pole when `high` is
/// more.
pub fn shaded_lamp(high: f32, foot: Skin, cloth: Skin, metal: Skin) -> Lamp {
    let mut body = Assembly::new();
    let tall = high > 1.0;
    let (low, up, size) = if tall {
        (0.23, 0.15, 0.28)
    } else {
        (0.17, 0.10, 0.22)
    };
    let middle = high - size / 2.0;
    let line: Vec<Vec2> = if tall {
        curve(
            &[
                Vec2::new(0.145, 0.0),
                Vec2::new(0.148, 0.008),
                Vec2::new(0.140, 0.020),
                Vec2::new(0.050, 0.032),
                Vec2::new(0.018, 0.048),
                Vec2::new(0.013, 0.09),
                Vec2::new(0.013, high * 0.45),
                Vec2::new(0.020, high * 0.47),
                Vec2::new(0.013, high * 0.49),
                Vec2::new(0.011, middle - 0.10),
            ],
            4,
        )
    } else {
        curve(
            &[
                Vec2::new(0.062, 0.0),
                Vec2::new(0.066, 0.008),
                Vec2::new(0.056, 0.022),
                Vec2::new(0.066, 0.055),
                Vec2::new(0.086, 0.115),
                Vec2::new(0.078, 0.175),
                Vec2::new(0.040, 0.225),
                Vec2::new(0.021, 0.250),
                Vec2::new(0.024, 0.266),
                Vec2::new(0.012, 0.274),
                Vec2::new(0.011, middle - 0.10),
            ],
            5,
        )
    };
    let mut whole = vec![Vec2::ZERO];
    whole.extend(line);
    whole.push(Vec2::new(0.0, middle - 0.10));
    body.add(foot, lathe(&whole, 40, 0.8));
    let upright = Affine3A::from_translation(Vec3::Y * (middle - 0.062))
        * Affine3A::from_rotation_x(std::f32::consts::PI);
    body.add(metal, lathe(&holder(), 20, 0.5).placed(upright));
    body.add(cloth, shade(low, up, size).at(0.0, middle, 0.0));
    for (r, y) in [(low, -size / 2.0), (up, size / 2.0)] {
        body.add(
            metal,
            ring(r - 0.0012, 0.0016, 56, 6).at(0.0, middle + y, 0.0),
        );
    }
    // Three wires hold the shade.
    for i in 0..3 {
        let (sin, cos) = libm::sincosf(i as f32 / 3.0 * std::f32::consts::TAU);
        let path = [
            Vec3::new(sin * (up - 0.002), middle + size / 2.0, cos * (up - 0.002)),
            Vec3::new(sin * 0.035, middle + size / 2.0 - 0.02, cos * 0.035),
            Vec3::new(sin * 0.018, middle - 0.052, cos * 0.018),
        ];
        body.add(metal, tube(&path, |_| 0.0012, 6));
    }
    Lamp {
        body,
        lights: vec![at(0.0, middle - 0.012, 0.0)],
    }
}

/// A lamp of metal that hangs on a cord of `cord` metres from the origin, white inside: 34 cm wide.
pub fn pendant(cord: f32, paint: Skin, inside: Skin, metal: Skin) -> Lamp {
    let mut body = Assembly::new();
    body.add(
        metal,
        tube(&[Vec3::Y * -0.01, Vec3::Y * -cord], |_| 0.0028, 8),
    );
    body.add(paint, lathe(&rose(), 32, 0.6));
    let outside = curve(
        &[
            Vec2::new(0.170, -0.205),
            Vec2::new(0.168, -0.196),
            Vec2::new(0.156, -0.150),
            Vec2::new(0.120, -0.095),
            Vec2::new(0.066, -0.060),
            Vec2::new(0.036, -0.044),
            Vec2::new(0.030, -0.020),
        ],
        5,
    );
    body.add(paint, shell(&outside, 0.0016, 56, 0.9).at(0.0, -cord, 0.0));
    let liner: Vec<Vec2> = outside
        .iter()
        .map(|p| *p - Vec2::new(0.0022, 0.0) - Vec2::Y * 0.0004)
        .collect();
    body.add(inside, shell(&liner, 0.0008, 56, 0.9).at(0.0, -cord, 0.0));
    let cap = [
        [0.0, -0.034],
        [0.0312, -0.034],
        [0.0312, -0.016],
        [0.026, -0.004],
        [0.012, 0.004],
        [0.008, 0.022],
        [0.0, 0.022],
    ]
    .map(Vec2::from);
    body.add(metal, lathe(&cap, 32, 0.6).at(0.0, -cord, 0.0));
    body.add(metal, lathe(&holder(), 20, 0.5).at(0.0, -cord - 0.075, 0.0));
    Lamp {
        body,
        lights: vec![at(0.0, -cord - 0.128, 0.0)],
    }
}

/// The cap at the ceiling where a cord comes out, below the origin.
fn rose() -> Vec<Vec2> {
    [
        [0.0, -0.030],
        [0.008, -0.030],
        [0.014, -0.026],
        [0.040, -0.018],
        [0.048, -0.008],
        [0.048, 0.0],
        [0.0, 0.0],
    ]
    .map(Vec2::from)
    .to_vec()
}

/// A bulb with its wire on a cord, without any shade.
pub fn bare_bulb(cord: f32, glass: Skin, metal: Skin) -> Lamp {
    let mut body = bulb(glass, metal).moved_by(at(0.0, -cord, 0.0));
    body.add(
        metal,
        tube(&[Vec3::Y * -0.01, Vec3::Y * (0.05 - cord)], |_| 0.0028, 8),
    );
    body.add(metal, lathe(&rose(), 32, 0.6));
    Lamp {
        body,
        lights: vec![at(0.0, -cord - 0.012, 0.0)],
    }
}

/// A lamp on a wall, which is at `z = 0`: an arm of metal with a cup of frosted glass, open above. The
/// glass is a sheet that lets light through.
pub fn sconce(metal: Skin, frosted: Skin) -> Lamp {
    let mut body = Assembly::new();
    let out = Affine3A::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let plate = [
        [0.0, 0.0],
        [0.048, 0.0],
        [0.050, 0.004],
        [0.044, 0.012],
        [0.018, 0.018],
        [0.0, 0.022],
    ]
    .map(Vec2::from);
    body.add(metal, lathe(&plate, 32, 0.6).placed(out));
    let arm = curve(
        &[
            Vec3::new(0.0, 0.0, 0.012),
            Vec3::new(0.0, -0.022, 0.050),
            Vec3::new(0.0, -0.030, 0.090),
            Vec3::new(0.0, -0.004, 0.118),
            Vec3::new(0.0, 0.030, 0.120),
        ],
        6,
    );
    body.add(metal, tube(&arm, |_| 0.0058, 12));
    let upright = at(0.0, 0.060, 0.120) * Affine3A::from_rotation_x(std::f32::consts::PI);
    body.add(metal, lathe(&holder(), 24, 0.5).placed(upright));
    let cup = curve(
        &[
            Vec2::new(0.021, 0.044),
            Vec2::new(0.044, 0.060),
            Vec2::new(0.058, 0.100),
            Vec2::new(0.056, 0.150),
            Vec2::new(0.066, 0.186),
            Vec2::new(0.074, 0.196),
        ],
        5,
    );
    body.add(frosted, lathe(&cup, 40, 1.0).at(0.0, 0.0, 0.120));
    Lamp {
        body,
        lights: vec![at(0.0, 0.114, 0.120)],
    }
}

/// A chandelier with `arms` candles around an axis below the origin, `radius` metres wide, on a rod of
/// `rod` metres.
pub fn chandelier(arms: u32, radius: f32, rod: f32, metal: Skin, wax: Skin, wick: Skin) -> Lamp {
    let mut body = Assembly::new();
    let mut lights = vec![];
    let low = -rod - radius * 0.9;
    let s = radius / 0.5;
    let line: Vec<Vec2> = curve(
        &[
            Vec2::new(0.0, -0.16),
            Vec2::new(0.022, -0.145),
            Vec2::new(0.012, -0.12),
            Vec2::new(0.055, -0.08),
            Vec2::new(0.085, -0.02),
            Vec2::new(0.060, 0.04),
            Vec2::new(0.022, 0.08),
            Vec2::new(0.030, 0.12),
            Vec2::new(0.044, 0.20),
            Vec2::new(0.020, 0.28),
            Vec2::new(0.014, 0.36),
            Vec2::new(0.030, 0.42),
            Vec2::new(0.012, 0.46),
            Vec2::new(0.0, 0.47),
        ],
        5,
    )
    .into_iter()
    .map(|p| Vec2::new(p.x.max(0.0), p.y) * s)
    .collect();
    body.add(metal, lathe(&line, 32, 0.9).at(0.0, low, 0.0));
    body.add(
        metal,
        tube(
            &[Vec3::Y * (low + 0.44 * s), Vec3::Y * -0.01],
            |_| 0.006 * s,
            10,
        ),
    );
    let arm: Vec<Vec3> = curve(
        &[
            Vec3::new(0.05, -0.02, 0.0),
            Vec3::new(0.16, -0.10, 0.0),
            Vec3::new(0.31, -0.11, 0.0),
            Vec3::new(0.45, -0.04, 0.0),
            Vec3::new(0.50, 0.06, 0.0),
        ],
        7,
    )
    .into_iter()
    .map(|p| p * s)
    .collect();
    let scroll: Vec<Vec3> = (0..=30)
        .map(|i| {
            let t = i as f32 / 30.0;
            let (sin, cos) = libm::sincosf(2.0 + 8.5 * t);
            Vec3::new(
                0.20 + 0.055 * (1.0 - 0.75 * t) * cos,
                0.0 + 0.055 * (1.0 - 0.75 * t) * sin,
                0.0,
            ) * s
        })
        .collect();
    let pan = [
        [0.0, 0.055],
        [0.012, 0.055],
        [0.020, 0.062],
        [0.050, 0.070],
        [0.058, 0.080],
        [0.056, 0.081],
        [0.046, 0.074],
        [0.016, 0.072],
        [0.016, 0.100],
        [0.0135, 0.100],
        [0.0, 0.098],
    ]
    .map(Vec2::from);
    let arm = Mesh::joined([
        tube(&arm, |t| 0.0085 * s * (1.0 - 0.35 * t), 10),
        tube(&scroll, |t| 0.006 * s * (1.0 - 0.6 * t), 8),
        lathe(&pan, 24, 0.7).at(0.5 * s, 0.06 * s - 0.06, 0.0),
    ]);
    let mut places = vec![];
    let mut dice = Dice::new(arms);
    for i in 0..arms {
        let turn = at(0.0, low, 0.0)
            * Affine3A::from_rotation_y(i as f32 / arms as f32 * std::f32::consts::TAU);
        places.push(turn);
        let one = candle(dice.within(0.07, 0.10), 0.0105, wax, wick, i);
        let foot = turn * at(0.5 * s, 0.06 * s + 0.038, 0.0);
        lights.extend(one.lights.iter().map(|place| foot * *place));
        body.include(one.body, foot);
    }
    body.copies(metal, arm, places);
    Lamp { body, lights }
}

/// A round spotlight on a bracket at the ceiling, which is at the origin, turned down by `down` degrees
/// towards `z`. Its light is a [`disc`] with a radius of 3.4 cm and a beam.
pub fn spot(down: f32, paint: Skin) -> Lamp {
    let mut body = Assembly::new();
    body.add(paint, tube(&[Vec3::ZERO, Vec3::Y * -0.09], |_| 0.005, 10));
    body.add(
        paint,
        lathe(
            &[[0.0, -0.012], [0.03, -0.012], [0.032, 0.0], [0.0, 0.0]].map(Vec2::from),
            24,
            0.4,
        ),
    );
    let turn = Quat::from_rotation_x((90.0 - down).to_radians() - std::f32::consts::FRAC_PI_2)
        * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let head = Affine3A::from_rotation_translation(turn, Vec3::new(0.0, -0.11, 0.0));
    let can = [
        [0.0, -0.075],
        [0.026, -0.075],
        [0.034, -0.066],
        [0.040, -0.040],
        [0.040, 0.070],
        [0.0375, 0.070],
        [0.0365, 0.030],
        [0.0, 0.028],
    ]
    .map(Vec2::from);
    body.add(paint, lathe(&can, 32, 0.5).placed(head));
    Lamp {
        body,
        lights: vec![head * at(0.0, 0.032, 0.0)],
    }
}

/// A flat round thing that faces up, for the light of a [`spot`] or a street lamp. It shines only up: light from a
/// back that is close to a wall would get into the cells of the wall around it.
pub fn disc(radius: f32, around: u32) -> Mesh {
    let line = [[radius, 0.0], [0.0, 0.0]];
    lathe(&line.map(Vec2::from), around, 0.1)
}

/// A tube of glass that shines, bent into words: `high` metres high and 1.2 cm thick. The words begin
/// at the origin and go to the right in the plane `z = 0`. Also returns how wide they are.
pub fn neon(text: &str, high: f32) -> (f32, Mesh) {
    let (wide, lines) = words(text, 0.22);
    let lines: Vec<Vec<Vec2>> = lines
        .into_iter()
        .map(|line| line.into_iter().map(|p| p * high).collect())
        .collect();
    (wide * high, neon_lines(&lines, 0.006))
}

/// The same for lines of any form, with tubes of this radius.
pub fn neon_lines(lines: &[Vec<Vec2>], radius: f32) -> Mesh {
    // At a sharp corner, one tube ends and the next one begins.
    let mut parts: Vec<Vec<Vec2>> = vec![];
    for line in lines.iter().filter(|line| line.len() > 1) {
        let mut part = vec![line[0]];
        for (i, p) in line.iter().enumerate().skip(1) {
            part.push(*p);
            if let Some(next) = line.get(i + 1)
                && (*p - line[i - 1]).normalize().dot((*next - *p).normalize()) < -0.2
            {
                parts.push(std::mem::replace(&mut part, vec![*p]));
            }
        }
        parts.push(part);
    }
    Mesh::joined(parts.iter().map(|line| {
        // Bent glass has round corners.
        let mut path = vec![line[0]];
        for w in line.windows(3) {
            let (a, b, c) = (w[0], w[1], w[2]);
            let near = (4.0 * radius)
                .min(0.45 * a.distance(b))
                .min(0.45 * b.distance(c));
            let (from, to) = (
                b + (a - b).normalize() * near,
                b + (c - b).normalize() * near,
            );
            if (b - a).normalize().dot((c - b).normalize()) > 0.9 {
                path.push(b);
            } else {
                path.extend((0..=4).map(|i| {
                    let t = i as f32 / 4.0;
                    from.lerp(b, t).lerp(b.lerp(to, t), t)
                }));
            }
        }
        path.push(line[line.len() - 1]);
        let path: Vec<Vec3> = path.iter().map(|p| p.extend(0.0)).collect();
        tube(&path, |_| radius, 6)
    }))
}

/// How long all lines of these are together, for the lumens of a tube.
pub fn length(lines: &[Vec<Vec2>]) -> f32 {
    lines
        .iter()
        .flat_map(|line| line.windows(2).map(|w| w[0].distance(w[1])))
        .sum()
}

/// A street lamp of cast iron with a lantern of glass, 4.2 m high. Its panes are thin sheets.
pub fn lantern_post(iron: Skin, glass: Skin) -> Lamp {
    let mut body = Assembly::new();
    let line = curve(
        &[
            Vec2::new(0.17, 0.0),
            Vec2::new(0.17, 0.10),
            Vec2::new(0.13, 0.14),
            Vec2::new(0.12, 0.55),
            Vec2::new(0.145, 0.60),
            Vec2::new(0.10, 0.68),
            Vec2::new(0.07, 0.86),
            Vec2::new(0.055, 1.10),
            Vec2::new(0.070, 1.14),
            Vec2::new(0.050, 1.18),
            Vec2::new(0.038, 2.90),
            Vec2::new(0.060, 2.95),
            Vec2::new(0.036, 3.00),
            Vec2::new(0.030, 3.30),
            Vec2::new(0.062, 3.36),
            Vec2::new(0.085, 3.40),
        ],
        4,
    );
    let mut whole = vec![Vec2::ZERO];
    whole.extend(line);
    whole.push(Vec2::new(0.0, 3.40));
    body.add(iron, lathe(&whole, 28, 0.6));
    // Bars for the ladder.
    body.add(
        iron,
        tube(
            &[Vec3::new(-0.28, 3.12, 0.0), Vec3::new(0.28, 3.12, 0.0)],
            |_| 0.012,
            10,
        ),
    );
    for side in [-1.0, 1.0] {
        body.add(iron, globe(0.022).at(side * 0.28, 3.12, 0.0));
    }
    // The lantern: four sides that lean outwards.
    let (low, up) = (0.12, 0.19);
    let (y0, y1) = (3.42, 3.86);
    body.add(
        iron,
        rounded(Vec3::new(0.27, 0.03, 0.27), 0.006).at(0.0, y0 - 0.008, 0.0),
    );
    body.add(
        iron,
        rounded(Vec3::new(0.43, 0.03, 0.43), 0.006).at(0.0, y1 + 0.012, 0.0),
    );
    let mut panes = vec![];
    for i in 0..4 {
        let turn = Affine3A::from_rotation_y(i as f32 * std::f32::consts::FRAC_PI_2);
        let bar = tube(
            &[Vec3::new(low, y0, low), Vec3::new(up, y1, up)],
            |_| 0.009,
            8,
        );
        body.add(iron, bar.placed(turn));
        panes.push(
            crate::craft::shapes::sheet([1, 1], Vec2::new(0.3, 0.44), |p| {
                let r = low + (up - low) * p.y;
                Vec3::new((p.x * 2.0 - 1.0) * r, y0 + (y1 - y0) * p.y, r)
            })
            .placed(turn),
        );
    }
    body.add(glass, Mesh::joined(panes));
    let top = curve(
        &[
            Vec2::new(0.235, 3.885),
            Vec2::new(0.22, 3.91),
            Vec2::new(0.15, 3.99),
            Vec2::new(0.07, 4.05),
            Vec2::new(0.06, 4.10),
            Vec2::new(0.085, 4.11),
            Vec2::new(0.04, 4.15),
            Vec2::new(0.018, 4.17),
            Vec2::new(0.026, 4.20),
            Vec2::new(0.0, 4.23),
        ],
        4,
    );
    let mut whole = vec![Vec2::new(0.0, 3.885)];
    whole.extend(top.iter().map(|p| Vec2::new(p.x.max(0.0), p.y)));
    body.add(iron, lathe(&whole, 28, 0.6));
    body.add(
        iron,
        lathe(
            &[
                [0.0, 3.40],
                [0.03, 3.40],
                [0.03, 3.50],
                [0.018, 3.52],
                [0.0, 3.52],
            ]
            .map(Vec2::from),
            16,
            0.5,
        ),
    );
    Lamp {
        body,
        lights: vec![at(0.0, 3.60, 0.0)],
    }
}
