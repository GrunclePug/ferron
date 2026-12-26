//! Things to look through, made of balls, blocks and tubes. Where they overlap, the later one counts.

use anyhow::Result;
use ferron_radiation::{Body, Matter, RadiationError, Shape, Space};

type Place = [f64; 3];

/// What there is to look through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Thing {
    Hand,
    Nautilus,
}

impl Thing {
    pub const ALL: [(Self, &'static str); 2] =
        [(Self::Hand, "Hand"), (Self::Nautilus, "Nautilus Shell")];

    /// The thing around the origin, with y up, in air. A ring of gold is on the hand if wanted.
    pub fn space(self, ring: bool) -> Result<Space> {
        let matters = vec![
            Matter::air(0.001_205),
            Matter::soft_tissue(),
            Matter::bone(),
            Matter::spongy_bone(),
            Matter::fat(),
            Matter::gold(),
            aragonite()?,
        ];
        let mut bodies = vec![Body::ball(AIR, 3.0)];
        match self {
            Self::Hand => hand(&mut bodies, ring),
            Self::Nautilus => nautilus(&mut bodies),
        }
        Ok(Space::new(matters, bodies)?)
    }

    /// Its size from side to side, from top to bottom and from front to back \[m\].
    pub fn size(self) -> Place {
        match self {
            Self::Hand => [0.205, 0.27, 0.09],
            Self::Nautilus => [0.172, 0.172, 0.068],
        }
    }

    /// Its size from top to bottom \[m\], with some room around it.
    pub fn height(self) -> f64 {
        match self {
            Self::Hand => 0.27,
            Self::Nautilus => 0.195,
        }
    }
}

/// The same bodies with z up instead of y.
pub fn upright(space: &Space) -> Result<Space> {
    let turned = |[x, y, z]: Place| [x, -z, y];
    let bodies = space.bodies.iter().map(|body| {
        let [x, y, _] = body.axes();
        body.facing(turned(x), turned(y)).at(turned(body.center()))
    });
    Ok(Space::new(space.matters.clone(), bodies.collect())?)
}

/// Places in the list of matters.
const AIR: usize = 0;
const SOFT: usize = 1;
const BONE: usize = 2;
const SPONGY: usize = 3;
const MARROW: usize = 4;
const GOLD: usize = 5;
const ARAGONITE: usize = 6;

/// What shells are made of, calcium carbonate at its density.
fn aragonite() -> Result<Matter, RadiationError> {
    Matter::molecule("aragonite", 2.93, &[(20, 1.0), (6, 1.0), (8, 3.0)], 0.0)
}

fn mix(a: Place, b: Place, part: f64) -> Place {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * part)
}

fn between(a: Place, b: Place) -> Place {
    std::array::from_fn(|i| b[i] - a[i])
}

fn length(v: Place) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// A tube from one place to another.
fn rod(matter: usize, a: Place, b: Place, radius: f64) -> Body {
    let along = between(a, b);
    Body::tube(matter, radius, 0.5 * length(along))
        .pointed(along)
        .at(mix(a, b, 0.5))
}

/// A ball that is longer along one way.
fn egg(matter: usize, at: Place, along: Place, [wide, long]: [f64; 2]) -> Body {
    Body::new(Shape::Ball, matter, [wide, wide, long])
        .pointed(along)
        .at(at)
}

/// A long bone: a shell of hard bone that gets wider towards its ends, spongy there and full of marrow
/// between.
fn bone(shells: &mut Vec<Body>, insides: &mut Vec<Body>, a: Place, b: Place, radius: f64) {
    let along = between(a, b);
    let long = length(along);
    shells.push(rod(BONE, mix(a, b, 0.2), mix(a, b, 0.8), 0.72 * radius));
    for (end, wide) in [(0.0, 1.32 * radius), (1.0, 1.16 * radius)] {
        // From the end of the bone, in parts of its length.
        let from_end = |part: f64| mix(a, b, if end == 0.0 { part } else { 1.0 - part });
        let head = (0.10 * long).max(0.72 * wide);
        // The head and two parts between it and the shaft, each with its hard shell.
        for (middle, size, thin) in [
            (head / long, [wide, head], 0.6e-3),
            (0.17, [0.98 * radius, 0.16 * long], 0.9e-3),
            (0.27, [0.80 * radius, 0.22 * long], 1.3e-3),
        ] {
            let thin = f64::min(thin, 0.4 * size[0]);
            shells.push(egg(BONE, from_end(middle), along, size));
            let inner = size.map(|v| v - thin);
            insides.push(egg(SPONGY, from_end(middle), along, inner));
        }
    }
    let middle = mix(a, b, 0.5);
    insides.push(egg(MARROW, middle, along, [0.42 * radius, 0.34 * long]));
}

/// One finger, or the thumb \[mm\].
struct Finger {
    /// Where the bone in the palm begins.
    from: Place,
    /// Its way across, and towards the palm, at first and more with each joint \[degrees\].
    across: [f64; 2],
    towards: [f64; 2],
    /// Of the bones, from the wrist.
    long: &'static [f64],
    /// Of the bones, and of the finger around them.
    thick: [f64; 2],
}

/// About as large as the hand of an adult. The numbers are rounded, and no real hand was measured.
const FINGERS: [Finger; 5] = [
    Finger {
        from: [24.0, -33.0, 5.0],
        across: [44.0, -9.0],
        towards: [16.0, -2.0],
        long: &[45.0, 32.0, 23.0],
        thick: [5.4, 10.6],
    },
    Finger {
        from: [15.0, -28.0, 0.0],
        across: [9.0, 1.0],
        towards: [0.0, 4.0],
        long: &[67.0, 40.0, 24.0, 17.0],
        thick: [4.6, 9.4],
    },
    Finger {
        from: [3.0, -26.0, -1.0],
        across: [1.5, 0.0],
        towards: [0.0, 5.0],
        long: &[64.0, 44.0, 28.0, 18.0],
        thick: [4.7, 9.6],
    },
    Finger {
        from: [-9.0, -28.0, 0.0],
        across: [-5.5, -1.0],
        towards: [0.0, 5.0],
        long: &[58.0, 41.0, 26.0, 18.0],
        thick: [4.3, 9.0],
    },
    Finger {
        from: [-19.0, -32.0, 2.0],
        across: [-13.0, -3.0],
        towards: [0.0, 5.0],
        long: &[53.0, 33.0, 19.0, 16.0],
        thick: [3.8, 8.0],
    },
];

/// The small bones of the wrist: where, which way they are long, and half their sizes \[mm\].
const WRIST: [(Place, Place, [f64; 2]); 8] = [
    ([21.0, -39.5, 4.0], [0.6, 1.0, 0.0], [6.4, 7.6]),
    ([12.5, -36.5, 0.0], [0.0, 1.0, 0.0], [5.0, 6.8]),
    ([2.0, -39.0, 0.0], [0.1, 1.0, 0.0], [6.0, 11.0]),
    ([-9.5, -39.0, 1.0], [0.4, 1.0, 0.0], [6.8, 8.4]),
    ([13.5, -51.0, 2.0], [0.7, 1.0, 0.1], [5.6, 11.5]),
    ([1.0, -56.0, 0.0], [1.0, 0.1, 0.0], [6.4, 7.6]),
    ([-11.0, -52.0, 0.0], [0.7, 1.0, 0.0], [5.2, 8.0]),
    ([-14.0, -49.0, 8.0], [0.0, 1.0, 0.0], [3.8, 4.8]),
];

fn hand(bodies: &mut Vec<Body>, ring: bool) {
    // The middle of the hand with some of its arm is higher than the wrist.
    let mm = |v: Place| [v[0] * 1e-3, (v[1] - 32.0) * 1e-3, v[2] * 1e-3];
    let half = |x: f64, y: f64, z: f64| [x * 1e-3, y * 1e-3, z * 1e-3];
    let (mut shells, mut insides) = (vec![], vec![]);
    // The palm, the ball of the thumb and the other side, the wrist and the arm.
    for (at, size) in [
        ([1.0, 2.0, 1.0], half(43.0, 53.0, 15.0)),
        ([21.0, -14.0, 6.0], half(24.0, 33.0, 15.0)),
        ([-18.0, -10.0, 4.0], half(20.0, 40.0, 14.0)),
        ([2.0, -48.0, 0.0], half(31.0, 34.0, 19.0)),
    ] {
        bodies.push(Body::new(Shape::Ball, SOFT, size).at(mm(at)));
    }
    let [x, y, z] = half(28.0, 20.0, 60.0);
    let arm = Body::new(Shape::Tube, SOFT, [x, y, z]);
    bodies.push(
        arm.facing([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
            .at(mm([1.0, -112.0, 0.0])),
    );
    let mut on_finger = None;
    for (which, finger) in FINGERS.iter().enumerate() {
        let mut from = finger.from;
        for (i, long) in finger.long.iter().enumerate() {
            let [across, towards] = [finger.across, finger.towards]
                .map(|[first, more]| (first + more * i as f64).to_radians());
            let along = [
                libm::sin(across) * libm::cos(towards),
                libm::cos(across) * libm::cos(towards),
                libm::sin(towards),
            ];
            let to: Place = std::array::from_fn(|axis| from[axis] + long * along[axis]);
            let last = i + 1 == finger.long.len();
            let thin = [1.0, 0.95, 0.78, 0.66][i];
            // A little room between bones.
            let gap = 0.9 / long;
            let [a, b] = [gap, 1.0 - gap].map(|part| mm(mix(from, to, part)));
            bone(
                &mut shells,
                &mut insides,
                a,
                b,
                finger.thick[0] * thin * 1e-3,
            );
            // Flesh around those that aren't in the palm.
            let thick = finger.thick[1] * [1.0, 1.0, 0.92, 0.84][i] * 1e-3;
            if i > 0 || which == 0 {
                bodies.push(rod(SOFT, mm(from), mm(to), 0.97 * thick));
                bodies.push(Body::ball(SOFT, 1.02 * thick).at(mm(from)));
            }
            if last {
                bodies.push(egg(SOFT, mm(to), along, [0.97 * thick, 1.1 * thick]));
            }
            if which == 3 && i == 1 {
                on_finger = Some((mm(mix(from, to, 0.36)), along, thick));
            }
            from = to;
        }
    }
    for (at, along, [wide, long]) in WRIST {
        shells.push(egg(BONE, mm(at), along, [wide * 1e-3, long * 1e-3]));
        let thin = 0.8;
        insides.push(egg(
            SPONGY,
            mm(at),
            along,
            [(wide - thin) * 1e-3, (long - thin) * 1e-3],
        ));
    }
    // The two bones of the arm.
    for (from, to, radius, end) in [
        ([8.0, -175.0, 0.0], [11.0, -66.0, 0.0], 6.2, [11.5, 15.0]),
        ([-13.0, -175.0, 0.0], [-13.5, -68.0, -2.0], 5.2, [7.0, 11.0]),
    ] {
        shells.push(rod(BONE, mm(from), mm(to), radius * 1e-3));
        insides.push(rod(MARROW, mm(from), mm(to), 0.55 * radius * 1e-3));
        let along = between(from, to);
        let at = mm(mix(from, to, 0.95));
        shells.push(egg(BONE, at, along, end.map(|v| v * 1e-3)));
        insides.push(egg(SPONGY, at, along, end.map(|v| (v - 1.0) * 1e-3)));
    }
    if let (true, Some((at, along, thick))) = (ring, on_finger) {
        let half: Place = along.map(|v| v * 2.4e-3);
        let ends = |part: f64| -> Place { std::array::from_fn(|i| at[i] + part * half[i]) };
        bodies.push(rod(GOLD, ends(-1.0), ends(1.0), thick + 1.3e-3));
        bodies.push(rod(SOFT, ends(-1.01), ends(1.01), thick));
    }
    bodies.extend(shells);
    bodies.extend(insides);
}

/// A nautilus shell: hollow balls on a logarithmic spiral.
///
/// Each chamber is 6.5% wider than the one before, as Bartlett (2018) found in 30 shells that others
/// had scanned. That a turn has 18 of them, and how thick the walls are, was chosen for this shell.
fn nautilus(bodies: &mut Vec<Body>) {
    const GROWTH: f64 = 1.065;
    const TURN: f64 = 18.0;
    /// The last chamber, and how far the part goes on that the animal lived in, without walls across.
    const CHAMBERS: u32 = 50;
    const HOME: u32 = 6;
    const END: f64 = (CHAMBERS + HOME) as f64;
    // The middle of the last ball is that far from the axis.
    const FAR: f64 = 0.066;
    let on = |i: f64| {
        let far = FAR * libm::pow(GROWTH, i - END);
        let (sin, cos) = libm::sincos((i - END) * std::f64::consts::TAU / TURN);
        // Moved, because the axis isn't in the middle, and turned.
        let [x, y] = [far * cos - 0.326 * FAR, far * sin + 0.245 * FAR];
        ([0.92 * x - 0.39 * y, 0.39 * x + 0.92 * y, 0.0], 0.505 * far)
    };
    let ball = |matter, i: f64, thin: f64| {
        let (at, radius) = on(i);
        let radius = radius * (1.0 - thin);
        Body::new(Shape::Ball, matter, [radius, radius, 0.92 * radius]).at(at)
    };
    const WALL: f64 = 0.04;
    // The back of the first ball of a chamber is the wall to the one before. More balls make the
    // outside smooth.
    let mut part = |from: u32, to: u32, balls: u32| {
        for (matter, thin) in [(ARAGONITE, 0.0), (AIR, WALL)] {
            for k in balls * from + 1..=balls * to {
                bodies.push(ball(matter, f64::from(k) / f64::from(balls), thin));
            }
        }
    };
    for i in 3..CHAMBERS {
        part(i, i + 1, if i < 26 { 1 } else { 2 });
    }
    part(CHAMBERS, CHAMBERS + HOME, 2);
    // Its mouth is open.
    bodies.push(ball(AIR, END + 2.0, 0.0));
    // The thin tube through all walls.
    for i in 12..CHAMBERS {
        let ([(a, wide), (b, _)], thin) = ([i, i + 1].map(|i| on(f64::from(i))), 0.035);
        bodies.push(rod(ARAGONITE, a, b, thin * wide));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn things_are_whole() {
        for (thing, name) in Thing::ALL {
            let space = thing.space(true).unwrap();
            println!("{name}: {} bodies", space.bodies.len());
            // Lines through places in it, to all sides. A picture can count 64 on each.
            let half = 0.5 * thing.height();
            let most = (0..40_000)
                .map(|i| {
                    let part = |by: f64| (f64::from(i) * by).fract() * 2.0 - 1.0;
                    let at = [
                        part(0.7549) * half,
                        part(0.5698) * half,
                        part(0.3247) * 0.02,
                    ];
                    let up = part(0.6180);
                    let flat = (1.0 - up * up).sqrt();
                    let (sin, cos) = libm::sincos(3.2 * part(0.2207));
                    let along = [flat * cos, flat * sin, up];
                    let crossed = |body: &&Body| body.crossed(at, along).is_some();
                    space.bodies.iter().filter(crossed).count()
                })
                .max()
                .unwrap();
            println!("up to {most} on a line");
            assert!(most <= 64);
        }
    }

    #[test]
    fn a_finger_has_bone_in_it() {
        let space = Thing::Hand.space(true).unwrap();
        // Across the bone of the middle finger that is in the palm.
        let sums = space.thickness([0.004, -0.032, 0.2], [0.0, 0.0, -1.0], [0.0, 0.4]);
        println!("{sums:?}");
        assert!((0.002..0.007).contains(&sums[BONE]) && sums[SOFT] > 0.015);
        assert!(sums[MARROW] > 0.001);
        let gold: f64 = (0..200)
            .map(|i| {
                let from = [-0.1 + 1e-3 * f64::from(i), 0.013, 0.2];
                space.thickness(from, [0.0, 0.0, -1.0], [0.0, 0.4])[GOLD]
            })
            .sum();
        assert!(gold > 0.0);
    }
}
