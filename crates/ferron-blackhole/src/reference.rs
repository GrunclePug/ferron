//! The slow way to see gas around a black hole, in `f64` on the processor. The fast one on the
//! graphics card is checked against it.

use glam::{DVec3, DVec4};

use crate::rays::{Kerr, Place, Ray, compass, product};
use crate::stokes::Medium;

/// How far above the horizon light is followed back, as a part of its radius.
pub const CLOSEST: f64 = 1e-5;

/// What gas does at a place: how it moves, and which way its magnetic field points. Both are
/// vectors with their index up: time, radius, south and east.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flow {
    pub velocity: DVec4,
    /// At right angles to the velocity, of any length. Zero for light without polarisation.
    pub field: DVec4,
}

/// Gas around a black hole that shines.
pub trait Gas: Sync {
    /// How the gas moves at a place, or `None` where there isn't any.
    fn flow(&self, kerr: Kerr, place: &Place) -> Option<Flow>;

    /// What the gas does to light, for each unit of length, seen by somebody who moves with it.
    /// `frequency` is against the one that arrives at the eye, and `cos` that of the angle between
    /// the light and the field. The axis of polarisation is at right angles to the field.
    fn medium(&self, kerr: Kerr, place: &Place, frequency: f64, cos: f64) -> Medium;

    /// There is no gas further out than this.
    fn reach(&self) -> f64;

    /// A disk without any thickness in the plane of the equator that light can't pass, if there is
    /// one here: how it moves, and the way straight up from it.
    fn sheet(&self, _kerr: Kerr, _place: &Place) -> Option<Flow> {
        None
    }

    /// The light that the disk sends out, like [`Gas::medium`]. `cos` is that of the angle between
    /// the light and the way up.
    fn sheet_light(&self, _kerr: Kerr, _place: &Place, _frequency: f64, _cos: f64) -> [f64; 4] {
        [0.0; 4]
    }

    /// The longest step through the gas here, as a part of the radius.
    fn stride(&self, _place: &Place) -> f64 {
        0.1
    }
}

/// Light along one ray, from its far end to the eye: `I`, `Q`, `U` and `V`.
///
/// `north` is the constant of Walker and Penrose for the way up on the picture
/// ([`Ray::carried`], [`Ray::carried_from_afar`]). `fineness` divides all steps.
pub fn gather(mut ray: Ray, north: [f64; 2], gas: &impl Gas, fineness: f64) -> [f64; 4] {
    let mut steps = Vec::new();
    let mut light = [0.0; 4];
    let edge = 1.0 / gas.reach();
    loop {
        let mut step = ray.stride(0.2 / fineness);
        let place = (ray.v > 0.0).then(|| ray.place());
        if ray.v < edge {
            // Not into the gas in one go: only up to its edge.
            if ray.v_rate > 0.0 {
                step = step.min(((edge - ray.v) / ray.v_rate).max(1e-3 * edge));
            } else if ray.v <= 0.0 || place.is_some_and(|place| place.radius > gas.reach()) {
                break;
            }
        } else if let Some(place) = place {
            let turn = ray.n_rate.length();
            let part = gas.stride(&place) / fineness;
            step = step.min(part / (ray.v_rate.abs() / ray.v + turn));
            // Clocks run ever slower towards the horizon, so the last bit counts.
            let left = 1.0 / ray.kerr.horizon() - ray.v;
            if ray.outwards && ray.v_rate > 0.0 {
                step = step.min(0.3 / fineness * left / ray.v_rate);
            }
        }
        let before = ray;
        ray.step(step);
        let crossed = before.n.z * ray.n.z < 0.0 && ray.v > 0.0;
        if crossed && let Some((from_sheet, part)) = land(&before, step, north, gas) {
            light = from_sheet;
            step = part;
            ray = before;
            ray.step(step);
        }
        let mut middle = before;
        middle.step(0.5 * step);
        if ray.is_dark() || ray.v * ray.kerr.horizon() > 1.0 - CLOSEST && ray.outwards {
            break;
        }
        if middle.v < edge {
            continue;
        }
        if let Some(medium) = seen(&middle, north, gas) {
            let sigma = ray.kerr.sigma(middle.radius(), middle.n.z);
            steps.push((medium, sigma * step));
        }
        if light != [0.0; 4] {
            break;
        }
    }
    let back = steps.iter().rev();
    back.fold(light, |light, (medium, length)| medium.pass(light, *length))
}

/// The light of the thin disk where a step crosses the plane of the equator, and how long the step
/// is until there.
fn land(before: &Ray, step: f64, north: [f64; 2], gas: &impl Gas) -> Option<([f64; 4], f64)> {
    let mut part = step * before.n.z
        / (before.n.z - {
            let mut end = *before;
            end.step(step);
            end.n.z
        });
    let mut there = *before;
    for _ in 0..4 {
        there = *before;
        there.step(part);
        part -= there.n.z / there.n_rate.z;
    }
    let (kerr, place) = (there.kerr, there.place());
    let flow = gas.sheet(kerr, &place)?;
    let look = Look::new(&there, &place, &flow);
    let light = gas.sheet_light(kerr, &place, look.frequency, look.cos);
    let light = Medium {
        emission: light,
        ..Medium::default()
    };
    let cube = look.frequency * look.frequency * look.frequency;
    let light = light.turned(look.twice(&there, north));
    Some((light.emission.map(|part| part / cube), part))
}

/// How something that moves sees a ray.
struct Look {
    /// Against the one that arrives at the eye.
    frequency: f64,
    /// Of the angle between the light and the field.
    cos: f64,
    /// The field without its part along the light.
    across: DVec4,
}

impl Look {
    fn new(ray: &Ray, place: &Place, flow: &Flow) -> Self {
        let momentum = ray.momentum();
        let frequency = -momentum.dot(flow.velocity);
        let along = momentum.dot(flow.field) / frequency;
        let length = libm::sqrt(ray.kerr.dot(place, flow.field, flow.field).max(0.0));
        Self {
            frequency,
            cos: if length > 0.0 {
                (along / length).clamp(-1.0, 1.0)
            } else {
                0.0
            },
            across: flow.field + flow.velocity * along,
        }
    }

    /// Cosine and sine of twice the angle on the picture, from north to the left, of the way that
    /// is at right angles to both the light and the field.
    fn twice(&self, ray: &Ray, north: [f64; 2]) -> [f64; 2] {
        // The constant turns with the angle on the picture.
        let [cos, minus_sin] = product(ray.carried(self.across), [north[0], -north[1]]);
        let square = cos * cos + minus_sin * minus_sin;
        if square > 0.0 {
            // With half a turn more, for "at right angles".
            [
                (minus_sin * minus_sin - cos * cos) / square,
                2.0 * cos * minus_sin / square,
            ]
        } else {
            [1.0, 0.0]
        }
    }
}

/// What the gas at one point does to a ray, with the axes of the picture, for each unit of the
/// parameter of the path. Light is counted as `I / ν³`, which doesn't change on the way.
fn seen(ray: &Ray, north: [f64; 2], gas: &impl Gas) -> Option<Medium> {
    let kerr = ray.kerr;
    let place = ray.place();
    let flow = gas.flow(kerr, &place)?;
    let look = Look::new(ray, &place, &flow);
    let frequency = look.frequency;
    let medium = gas.medium(kerr, &place, frequency, look.cos);
    let medium = medium.turned(look.twice(ray, north));
    let square = frequency * frequency;
    Some(Medium {
        emission: medium.emission.map(|part| part / square),
        absorption: medium.absorption.map(|part| part * frequency),
        rotation: medium.rotation.map(|part| part * frequency),
    })
}

/// A picture for a telescope that is very far away.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Afar {
    /// Angle between the axis of the hole and the way to the telescope.
    pub theta: f64,
    /// The angle around the axis.
    pub phi: f64,
    /// Width of the picture, in units of the mass of the hole at its distance.
    pub width: f64,
    /// When the light arrives, as `t - r*`.
    pub time: f64,
    /// Pixels to each side.
    pub pixels: usize,
}

impl Afar {
    /// The ray through the middle of a pixel, counted from the left and from the top, with the
    /// constant for the way up on the picture.
    pub fn ray(&self, kerr: Kerr, column: usize, row: usize) -> (Ray, [f64; 2]) {
        let size = self.width / self.pixels as f64;
        let at = |index: usize| (index as f64 + 0.5) * size - 0.5 * self.width;
        self.ray_at(kerr, at(column), -at(row))
    }

    /// The same for a point to the right of the middle and up, in units of the mass.
    pub fn ray_at(&self, kerr: Kerr, right: f64, up: f64) -> (Ray, [f64; 2]) {
        let eye = Place::new(0.0, 1.0, self.theta, self.phi).direction;
        let (south, east) = compass(eye);
        let ray = Ray::from_afar(kerr, eye, east * right - south * up, self.time);
        let north = ray.carried_from_afar(DVec3::ZERO - south);
        (ray, north)
    }

    /// The whole picture, row by row from the top, on all processors.
    pub fn picture(&self, kerr: Kerr, gas: &impl Gas, fineness: f64) -> Vec<[f64; 4]> {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let row_of = &|row: usize| -> Vec<[f64; 4]> {
            let look = |column| self.ray(kerr, column, row);
            (0..self.pixels)
                .map(|column| {
                    let (ray, north) = look(column);
                    gather(ray, north, gas, fineness)
                })
                .collect()
        };
        let mut picture = vec![[0.0; 4]; self.pixels * self.pixels];
        std::thread::scope(|scope| {
            // Every thread takes rows from all over the picture.
            let threads: Vec<_> = (0..threads)
                .map(|first| {
                    let rows = (first..self.pixels).step_by(threads);
                    scope.spawn(move || rows.map(|row| (row, row_of(row))).collect::<Vec<_>>())
                })
                .collect();
            for thread in threads {
                for (row, pixels) in thread.join().expect("the threads don't panic") {
                    picture[row * self.pixels..][..self.pixels].copy_from_slice(&pixels);
                }
            }
        });
        picture
    }
}
