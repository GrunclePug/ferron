//! Things with a tracer in them, made of balls and tubes. Where they overlap, the later one counts.

use std::f64::consts::PI;

use anyhow::Result;
use ferron_radiation::{Body, Matter, Shape, Space, Vec3};

/// What is in the scanner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phantom {
    /// A head whose brain has taken up sugar with a tracer.
    Head,
    /// Rods of six sizes in a bottle, each as far from the next as it is thick.
    Rods,
}

/// A phantom, ready to scan.
pub struct Made {
    pub space: Space,
    /// For each body: what it is, as a place in `kinds`.
    pub own: Vec<usize>,
    /// Names, and how much of the tracer they have, as a share of the most.
    pub kinds: Vec<(&'static str, f64)>,
    /// The first bodies after the air: they make the outside.
    pub outside: usize,
    /// As far around a place everything has to be of its kind to say how much of the tracer is there \[m\].
    pub deep: f64,
}

impl Phantom {
    pub const ALL: [(Self, &'static str); 2] = [(Self::Head, "Head"), (Self::Rods, "Rods")];

    /// Its size \[m\]: across, from front to back, and from top to bottom.
    pub fn size(self) -> Vec3 {
        match self {
            Self::Head => [0.176, 0.216, 0.24],
            Self::Rods => [0.212, 0.212, 0.132],
        }
    }

    pub fn make(self, flat: bool) -> Result<Made> {
        let mut parts = Parts::default();
        let (outside, deep) = match self {
            Self::Head => (head(&mut parts), 3e-3),
            Self::Rods => (rods(&mut parts), 0.4e-3),
        };
        if flat && self == Self::Head {
            // The slice at z = 0 goes through the middle of the brain.
            for body in &mut parts.bodies {
                let [x, y, z] = body.center();
                *body = body.at([x, y, z - 33e-3]);
            }
        }
        let mut space = Space::new(matters(), parts.bodies)?;
        space.flat = flat;
        Ok(Made {
            space,
            own: parts.own,
            kinds: parts.kinds,
            outside,
            deep,
        })
    }
}

impl Made {
    /// How far a place is within the outside, up to a factor, and negative beyond it \[m\].
    pub fn within(&self, place: Vec3) -> f64 {
        let far = |body: &Body| {
            let rows = body.to_shape();
            let [x, y, z] = rows.map(|[a, b, c, d]| dot([a, b, c], place) + d);
            let far = match body.shape {
                Shape::Ball => length([x, y, z]),
                Shape::Block => x.abs().max(y.abs()).max(z.abs()),
                Shape::Tube => libm::hypot(x, y).max(z.abs()),
            };
            let [x, y, z] = body.size();
            (1.0 - far) * x.min(y).min(z)
        };
        let bodies = &self.space.bodies[1..=self.outside];
        bodies.iter().map(far).fold(f64::NEG_INFINITY, f64::max)
    }

    /// The kind of a place, if everything around it is of that kind.
    pub fn kind(&self, place: Vec3) -> Option<usize> {
        let at = |place| self.space.body_at(place).map(|body| self.own[body]);
        let own = at(place)?;
        let ways = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let sides = if self.space.flat { 4 } else { 6 };
        ways[..sides]
            .iter()
            .all(|way| at(along(place, *way, self.deep)) == Some(own))
            .then_some(own)
    }
}

const AIR: usize = 0;
const SOFT: usize = 1;
const BONE: usize = 2;
const SPONGY: usize = 3;
const WATER: usize = 4;
const PLASTIC: usize = 5;

fn matters() -> Vec<Matter> {
    vec![
        Matter::air(0.001_205),
        Matter::soft_tissue(),
        Matter::bone(),
        Matter::spongy_bone(),
        Matter::water(),
        Matter::plastic(),
    ]
}

/// Collects bodies. All sizes are in millimetres here.
#[derive(Default)]
struct Parts {
    bodies: Vec<Body>,
    own: Vec<usize>,
    kinds: Vec<(&'static str, f64)>,
}

impl Parts {
    fn kind(&mut self, name: &'static str, share: f64) -> usize {
        self.kinds.push((name, share));
        self.kinds.len() - 1
    }

    fn add(&mut self, kind: usize, body: Body) {
        self.bodies.push(body);
        self.own.push(kind);
    }

    fn egg(&mut self, kind: usize, matter: usize, at: Vec3, size: Vec3) {
        let body = Body::new(Shape::Ball, matter, mm(size)).at(mm(at));
        self.add(kind, body);
    }

    /// The same on both sides.
    fn eggs(&mut self, kind: usize, matter: usize, [x, y, z]: Vec3, size: Vec3) {
        for x in [-x, x] {
            self.egg(kind, matter, [x, y, z], size);
        }
    }

    fn tube(&mut self, kind: usize, matter: usize, at: Vec3, [radius, half]: [f64; 2]) {
        let body = Body::tube(matter, radius * 1e-3, half * 1e-3).at(mm(at));
        self.add(kind, body);
    }
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

fn length(v: Vec3) -> f64 {
    dot(v, v).sqrt()
}

fn unit(v: Vec3) -> Vec3 {
    v.map(|part| part / length(v))
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| {
        let [j, k] = [(i + 1) % 3, (i + 2) % 3];
        a[j] * b[k] - a[k] * b[j]
    })
}

/// `a + s b`
fn along(a: Vec3, b: Vec3, s: f64) -> Vec3 {
    std::array::from_fn(|i| a[i] + s * b[i])
}

fn mm(v: Vec3) -> Vec3 {
    v.map(|v| v * 1e-3)
}

/// About as large as the head of an adult, with x to its left, y to the front and z up. The numbers are
/// rounded, and no real head was measured. Grey matter takes up four times as much sugar as white matter.
fn head(parts: &mut Parts) -> usize {
    let nothing = parts.kind("Air", 0.0);
    let skin = parts.kind("Skin and Muscle", 0.10);
    let skull = parts.kind("Skull", 0.05);
    let water = parts.kind("Water in the Brain", 0.0);
    let white = parts.kind("White Matter", 0.20);
    let grey = parts.kind("Grey Matter", 0.80);
    let deep = parts.kind("Deep Grey Matter", 1.0);

    parts.tube(nothing, AIR, [0.0; 3], [112.0, 122.0]);
    parts.egg(skin, SOFT, [0.0, -6.0, 28.0], [76.0, 97.0, 88.0]);
    parts.egg(skin, SOFT, [0.0, 20.0, -30.0], [57.0, 68.0, 80.0]);
    parts.egg(skin, SOFT, [0.0, 34.0, -78.0], [30.0, 40.0, 26.0]);
    parts.tube(skin, SOFT, [0.0, -14.0, -83.0], [54.0, 35.0]);
    parts.egg(skin, SOFT, [0.0, 89.0, -14.0], [11.0, 15.0, 22.0]);
    parts.eggs(skin, SOFT, [76.0, -8.0, -4.0], [6.0, 17.0, 29.0]);
    let outside = parts.bodies.len() - 1;

    // Bones of the face and the neck, and the ways of air.
    parts.egg(skull, SPONGY, [0.0, 34.0, -34.0], [44.0, 44.0, 42.0]);
    parts.egg(nothing, AIR, [0.0, 58.0, -20.0], [13.0, 20.0, 16.0]);
    parts.egg(skin, SOFT, [0.0, 38.0, -58.0], [24.0, 34.0, 14.0]);
    parts.tube(nothing, AIR, [0.0, 6.0, -79.0], [8.0, 39.0]);
    parts.tube(skull, SPONGY, [0.0, -34.0, -85.0], [16.0, 33.0]);

    parts.egg(skull, BONE, [0.0, -6.0, 30.0], [71.0, 92.0, 82.0]);
    parts.egg(water, WATER, [0.0, -6.0, 30.0], [65.0, 86.0, 76.0]);
    let (center, size) = ([0.0, -5.0, 38.0], [62.0, 82.0, 62.0]);
    parts.egg(grey, SOFT, center, size);
    parts.eggs(grey, SOFT, [42.0, 14.0, -5.0], [20.0, 42.0, 20.0]);
    parts.eggs(white, SOFT, [27.0, -5.0, 37.0], [22.0, 65.0, 44.0]);
    parts.eggs(white, SOFT, [43.0, 14.0, -5.0], [11.0, 32.0, 10.0]);
    folds(parts, water, center, size);
    // Between the halves, and above the temples.
    parts.egg(water, WATER, [0.0, -5.0, 48.0], [2.0, 86.0, 58.0]);
    parts.eggs(water, WATER, [58.0, 16.0, 13.0], [17.0, 34.0, 2.0]);

    parts.egg(white, SOFT, [0.0, -2.0, 38.0], [16.0, 38.0, 9.0]);
    parts.egg(white, SOFT, [0.0, -18.0, -14.0], [12.0, 12.0, 34.0]);
    parts.eggs(water, WATER, [9.0, 0.0, 40.0], [5.0, 30.0, 8.0]);
    parts.eggs(deep, SOFT, [11.0, -16.0, 30.0], [8.0, 14.0, 10.0]);
    parts.eggs(deep, SOFT, [15.0, 22.0, 35.0], [6.0, 11.0, 11.0]);
    parts.eggs(deep, SOFT, [27.0, 5.0, 31.0], [6.5, 19.0, 12.0]);

    parts.eggs(grey, SOFT, [22.0, -53.0, -14.0], [27.0, 26.0, 21.0]);
    parts.eggs(white, SOFT, [19.0, -48.0, -14.0], [16.0, 14.0, 8.0]);
    outside
}

/// Narrow gaps that make folds of a surface, about the same on both sides.
fn folds(parts: &mut Parts, kind: usize, center: Vec3, size: Vec3) {
    const MANY: u32 = 78;
    for i in 0..MANY {
        // Evenly over the half with x above 0.
        let (sin, cos) = libm::sincos(PI * libm::fmod(f64::from(i) * 0.618_034, 1.0));
        let up = 1.0 - 1.45 * (f64::from(i) + 0.5) / f64::from(MANY);
        let around = (1.0 - up * up).sqrt();
        for side in [-1.0, 1.0] {
            let out = [side * around * sin, around * cos, up];
            let at: Vec3 = std::array::from_fn(|k| center[k] + size[k] * out[k]);
            if at[0].abs() < 7.0 {
                continue;
            }
            let normal = unit(std::array::from_fn(|k| out[k] / size[k]));
            // They wind over the surface.
            let wind = 2.4 * libm::sin(3.4 * out[1] + 0.35 * side)
                + 1.9 * libm::sin(4.1 * out[2] + 2.0)
                + 0.8 * libm::sin(9.0 * around * sin);
            let first = unit(cross([0.0, 0.0, 1.0], normal));
            let second = cross(normal, first);
            let (sin, cos) = libm::sincos(wind);
            let across = along(first.map(|v| v * cos), second, sin);
            let deep = 11.0 + 3.0 * libm::sin(7.0 * wind);
            let body = Body::new(Shape::Ball, WATER, mm([1.7, 14.0, deep]))
                .facing(across, cross(normal, across))
                .at(mm(at));
            parts.add(kind, body);
        }
    }
}

/// Like the phantoms that show how fine a scanner sees (Derenzo et al.): in each sixth of a bottle are
/// rods of one size.
fn rods(parts: &mut Parts) -> usize {
    const RODS: [(f64, i32, &str); 6] = [
        (10.0, 4, "Rods of 10 mm"),
        (8.0, 5, "Rods of 8 mm"),
        (6.0, 7, "Rods of 6 mm"),
        (5.0, 8, "Rods of 5 mm"),
        (4.0, 9, "Rods of 4 mm"),
        (3.0, 9, "Rods of 3 mm"),
    ];
    let nothing = parts.kind("Air", 0.0);
    let plastic = parts.kind("Between Them", 0.0);
    parts.tube(nothing, AIR, [0.0; 3], [108.0, 68.0]);
    parts.tube(plastic, PLASTIC, [0.0; 3], [100.0, 60.0]);
    for (i, (wide, rows, name)) in RODS.into_iter().enumerate() {
        let kind = parts.kind(name, 1.0);
        let (sin, cos) = libm::sincos(PI / 3.0 * (i as f64 + 0.5));
        // The rows of the thin ones are in the middle between the axis and the edge.
        let long = 3.0_f64.sqrt() * wide * f64::from(rows - 1);
        let first = (0.5 * (98.0 - long)).max(12.0 + wide);
        for row in 0..rows {
            let out = first + 3.0_f64.sqrt() * wide * f64::from(row);
            for rod in 0..=row {
                let across = 2.0 * wide * (f64::from(rod) - 0.5 * f64::from(row));
                let at = [out * cos - across * sin, out * sin + across * cos, 0.0];
                parts.tube(kind, WATER, at, [0.5 * wide, 45.0]);
            }
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferron_radiation::{Ring, Tracer, Uptake};

    #[test]
    fn phantoms_have_what_they_say() {
        for (phantom, activity) in [
            (Phantom::Head, [0.6e6, 1.2e6]),
            (Phantom::Rods, [0.1e6, 0.6e6]),
        ] {
            let made = phantom.make(false).unwrap();
            let size = phantom.size();
            assert!(
                made.space.bodies.len() <= 256,
                "{}",
                made.space.bodies.len()
            );
            // The outside is within the picture.
            for (axis, half) in size.map(|v| 0.5 * v).into_iter().enumerate() {
                for side in [-half, half] {
                    let mut place = [0.0; 3];
                    place[axis] = side;
                    assert!(made.within(place) < 0.0, "{phantom:?} {place:?}");
                }
            }
            let amounts = made.own.iter().map(|kind| 1000.0 * made.kinds[*kind].1);
            let uptake = Uptake {
                tracer: Tracer::FLUORINE,
                amounts: amounts.collect(),
            };
            // It fits, and 1 kBq/ml adds up to this.
            let own = uptake.activity(&made.space, 1.0);
            println!(
                "{phantom:?}: {own:.0} Bq, {} bodies",
                made.space.bodies.len()
            );
            assert!((activity[0]..activity[1]).contains(&own), "{own}");
            assert!(Ring::for_people().around(&made.space).is_ok());
            assert!(
                Ring::for_people()
                    .flat()
                    .around(&phantom.make(true).unwrap().space)
                    .is_ok()
            );
        }
    }
}
