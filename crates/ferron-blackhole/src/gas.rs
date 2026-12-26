//! Gas around a black hole by formula: a hot thick flow, a thin disk with an atmosphere, a jet, and
//! blobs that circle in them.
//!
//! These are shapes that are chosen to look like what simulations and telescopes find, not
//! solutions of the equations of a gas. How the gas moves is right for matter around the hole, as
//! it follows free falls and orbits. `shaders/gas_*.wgsl` do the same on the graphics card, and
//! tests compare them.

use std::f64::consts::PI;

use glam::{DVec3, DVec4};

use crate::disk::page_thorne_flux;
use crate::kerr::r_isco;
use crate::rays::{Kerr, Place};
use crate::reference::{Flow, Gas};
use crate::stokes::Medium;
use crate::synchrotron::{Electrons, LIGHT, PROTON, SUN_SECONDS};

/// Gas at a place, as it is for something that moves with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matter {
    /// Electrons in a cm³.
    pub density: f64,
    /// Temperature of the electrons, as `k T / (m c²)`.
    pub heat: f64,
    /// Four-velocity, with its index up: time, radius, south, east.
    pub velocity: DVec4,
    /// Magnetic field in gauss, at right angles to the velocity.
    pub field: DVec4,
}

/// Which way a magnetic field points, as shares that are added up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldLines {
    /// Away from the hole in the north and towards it in the south.
    pub radial: f64,
    /// Along the axis of the hole.
    pub vertical: f64,
    /// Around the axis, with the spin.
    pub around: f64,
}

/// A hot thick flow that hardly shines, as around M87* and Sgr A* (Broderick et al. 2011, Pu and
/// Broderick 2018 [205]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotFlow {
    /// Electrons in a cm³ in the plane of the equator at a radius of one. They get fewer with
    /// `r^-1.1`.
    pub density: f64,
    /// `k T / (m c²)` at a radius of one. It falls with `r^-0.84`.
    pub heat: f64,
    /// Height over radius.
    pub height: f64,
    /// The energy of the magnetic field over what gas would need to be free of the hole.
    pub magnetism: f64,
    /// 0 for gas that circles, and 1 for gas that falls freely.
    pub infall: f64,
    pub lines: FieldLines,
}

/// A thin disk with a soft surface, for eyes.
///
/// How warm it is follows from the light that matter has to give off on its way in (Page and Thorne
/// 1974). How much light passes and how rough it looks is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftDisk {
    /// Height over radius.
    pub height: f64,
    /// Where it ends.
    pub outer: f64,
    /// How many times light that goes straight down is weakened by a factor of e.
    pub depth: f64,
    /// Temperature in kelvin where it is the hottest.
    pub kelvin: f64,
    /// How rough it is, from 0 to 1. Only on the graphics card.
    pub roughness: f64,
}

/// The wall of a jet along the axis, with field lines that open like a parabola.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet {
    /// Electrons in a cm³ in the wall at a radius of 10. They get fewer with `r^-1.5`.
    pub density: f64,
    /// `k T / (m c²)`, the same everywhere.
    pub heat: f64,
    /// Gauss at a radius of 10. It gets weaker with `r^-1.25`.
    pub field: f64,
    /// `r^0.75 (1 - |cos θ|)` in the middle of the wall.
    pub opening: f64,
    /// Thickness of the wall, as a part of that.
    pub thickness: f64,
    /// Speed times the Lorentz factor far away.
    pub speed: f64,
    /// Radius where the gas neither falls in nor gets away.
    pub still: f64,
}

/// A hot blob that circles in the plane of the equator, and is torn into a spiral because gas
/// further in circles faster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blob {
    pub radius: f64,
    /// Angle around the axis at the time zero.
    pub phase: f64,
    /// Size of the round blob at the time zero.
    pub size: f64,
    pub density: f64,
    pub heat: f64,
    /// 0 for a blob that stays round, and 1 for one that is torn as much as its gas is.
    pub shear: f64,
}

/// The largest number of blobs.
pub const MAX_BLOBS: usize = 4;

/// Gas by formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    HotFlow(HotFlow),
    SoftDisk(SoftDisk),
    Jet(Jet),
}

impl Kerr {
    /// Energy and spin around the axis of something that circles in the plane of the equator, for
    /// each unit of its mass. Inside of the last stable orbit, those of that orbit: things fall in
    /// with them.
    pub fn circle(self, radius: f64) -> (f64, f64) {
        let r = radius.max(r_isco(self.spin));
        let (a, v) = (self.spin, 1.0 / r);
        let turn = a * v * libm::sqrt(v);
        let share = 1.0 / libm::sqrt(1.0 - 3.0 * v + 2.0 * turn);
        (
            (1.0 - 2.0 * v + turn) * share,
            libm::sqrt(r) * (1.0 - 2.0 * turn + a * a * v * v) * share,
        )
    }

    /// The four-velocity of gas that circles, and `infall` of the way to a free fall. All of these
    /// are free to do so in the plane of the equator. Above it, it has less spin and sinks a little
    /// even without `infall`: at about the cosine of the angle to the axis times its speed around it.
    pub fn sinking(self, place: &Place, infall: f64) -> DVec4 {
        let (energy, spin) = self.circle(place.radius);
        let wide = place.width();
        self.falling(
            place,
            energy + infall * (1.0 - energy),
            spin * (1.0 - infall) * wide * wide,
        )
    }

    /// The four-velocity of gas without spin around the axis that changes its radius by `speed` for
    /// each unit of its own time, and goes south by `slope` for each unit of radius.
    pub fn streaming(self, place: &Place, speed: f64, slope: f64) -> DVec4 {
        let (r, z, a) = (place.radius, place.direction.z, self.spin);
        let wide = place.width();
        let (sigma, delta) = (self.sigma(r, z), self.delta(r));
        let out = sigma * speed;
        let square = r * r + a * a;
        let turn = a * wide;
        let aside = out * out * slope * slope;
        let energy = libm::sqrt(
            (delta * (r * r + a * a * z * z + aside) + out * out)
                / (square * square - delta * turn * turn),
        );
        let lead = energy * square;
        let inflow = if out > 0.0 {
            (lead + out) / delta
        } else {
            let part = r * r + a * a * z * z + aside + energy * energy * turn * turn;
            part / (lead - out)
        };
        DVec4::new(
            lead + 2.0 * r * inflow - turn * turn * energy,
            out,
            out * slope,
            turn * (inflow - energy),
        ) / sigma
    }

    /// The part of a direction that is at right angles to a velocity, with the length `strength`.
    fn field(self, place: &Place, velocity: DVec4, along: DVec4, strength: f64) -> DVec4 {
        let field = along + velocity * self.dot(place, velocity, along);
        let length = libm::sqrt(self.dot(place, field, field).max(1e-300));
        field * (strength / length)
    }
}

impl FieldLines {
    fn at(self, place: &Place) -> DVec4 {
        let (z, wide, r) = (place.direction.z, place.width(), place.radius);
        // The field turns over in the plane of the equator, over a tenth of the radius.
        let side = z / libm::sqrt(z * z + 0.01);
        DVec4::new(
            0.0,
            self.radial * side + self.vertical * z,
            -self.vertical * wide / r,
            self.around / r,
        )
    }
}

impl HotFlow {
    fn at(&self, kerr: Kerr, place: &Place) -> Matter {
        let r = place.radius;
        let (z, wide) = (place.direction.z, place.width());
        let part = z / (self.height * wide.max(1e-6));
        let density = self.density * libm::pow(r, -1.1) * libm::exp(-0.5 * part * part);
        let velocity = kerr.sinking(place, self.infall);
        let strength =
            libm::sqrt(8.0 * PI * self.magnetism * density * PROTON * LIGHT * LIGHT / (6.0 * r));
        Matter {
            density,
            heat: self.heat * libm::pow(r, -0.84),
            velocity,
            field: kerr.field(place, velocity, self.lines.at(place), strength),
        }
    }
}

impl Jet {
    fn at(&self, kerr: Kerr, place: &Place) -> Matter {
        let r = place.radius;
        let (z, wide) = (place.direction.z, place.width().max(1e-6));
        let open = 1.0 - z.abs();
        let sheet = libm::pow(r, 0.75) * open;
        let part = (sheet / self.opening - 1.0) / self.thickness;
        let speed = if r > self.still {
            self.speed * (1.0 - self.still / r)
        } else {
            -libm::sqrt(2.0 / r * (1.0 - r / self.still))
        };
        // Along a line where `sheet` stays the same.
        let slope = -0.75 * open / (r * wide) * z.signum();
        let velocity = kerr.streaming(place, speed, slope);
        let along = DVec4::new(0.0, 1.0, slope, 0.0) * z.signum();
        let strength = self.field * libm::pow(0.1 * r, -1.25);
        Matter {
            density: self.density * libm::pow(0.1 * r, -1.5) * libm::exp(-0.5 * part * part),
            heat: self.heat,
            velocity,
            field: kerr.field(place, velocity, along, strength),
        }
    }
}

impl Blob {
    /// How much of it is at a place, from 0 to 1.
    pub fn share(&self, kerr: Kerr, place: &Place) -> f64 {
        let own = kerr.turning(self.radius);
        let there = kerr.turning(place.radius.max(r_isco(kerr.spin)));
        // Go back with the gas to the time zero, when it was round.
        let back = -(own + self.shear * (there - own)) * place.time;
        let (sin, cos) = libm::sincos(back);
        let n = place.direction;
        let old = DVec3::new(cos * n.x - sin * n.y, sin * n.x + cos * n.y, n.z) * place.radius;
        let (sin, cos) = libm::sincos(self.phase);
        let apart = old - DVec3::new(cos, sin, 0.0) * self.radius;
        libm::exp(-0.5 * apart.length_squared() / (self.size * self.size))
    }
}

impl Kerr {
    /// How fast something circles at a radius, for each unit of time far away.
    pub fn turning(self, radius: f64) -> f64 {
        1.0 / (radius * libm::sqrt(radius) + self.spin)
    }
}

/// How a telescope looks at gas: the size of the hole, and the frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Radio {
    /// Mass of the hole in suns.
    pub suns: f64,
    /// Frequency at the telescope in Hz.
    pub frequency: f64,
    /// If polarisation turns on its way, by rotation and conversion.
    pub faraday: bool,
}

impl Radio {
    /// `G M / c²` in cm.
    pub fn length(&self) -> f64 {
        self.suns * SUN_SECONDS * LIGHT
    }
}

/// Gas by formula with blobs in it, seen by a telescope.
#[derive(Debug, Clone)]
pub struct RadioGas {
    pub shape: Shape,
    pub blobs: Vec<Blob>,
    pub radio: Radio,
    /// There is none further out.
    pub reach: f64,
    /// Time that all of the gas is seen at, instead of when its light left.
    pub frozen: Option<f64>,
}

impl RadioGas {
    /// The gas, and the blobs in it with their own temperature.
    fn parts(&self, kerr: Kerr, place: &Place) -> (Matter, Option<Matter>) {
        let mut place = *place;
        if let Some(time) = self.frozen {
            place.time = time;
        }
        let base = self.shape.matter(kerr, &place);
        let mut more = Matter {
            density: 0.0,
            heat: 0.0,
            ..base
        };
        for blob in &self.blobs {
            let density = blob.density * blob.share(kerr, &place);
            more.density += density;
            more.heat += density * blob.heat;
        }
        more.heat /= more.density.max(1e-300);
        (base, (more.density > 1e-6 * base.density).then_some(more))
    }
}

impl Shape {
    /// What is at a place.
    pub fn matter(&self, kerr: Kerr, place: &Place) -> Matter {
        match self {
            Self::HotFlow(flow) => flow.at(kerr, place),
            Self::Jet(jet) => jet.at(kerr, place),
            Self::SoftDisk(disk) => Matter {
                density: disk.cover(kerr, place),
                heat: 0.0,
                velocity: disk.velocity(kerr, place),
                field: DVec4::ZERO,
            },
        }
    }

    /// The longest step through it here, as a part of the radius.
    pub fn stride(&self, place: &Place) -> f64 {
        let z = place.direction.z.abs();
        match self {
            Self::HotFlow(flow) => (0.35 * flow.height).clamp(0.03, 0.12),
            Self::Jet(jet) => {
                let sheet = libm::pow(place.radius, 0.75) * (1.0 - z);
                let off = (sheet / jet.opening - 1.0).abs();
                (0.3 * jet.thickness.max(0.5 * off) * place.width()).clamp(0.01, 0.12)
            }
            Self::SoftDisk(disk) => (0.5 * disk.height)
                .max(0.4 * (z - 3.0 * disk.height))
                .min(0.3),
        }
    }
}

impl Gas for RadioGas {
    fn flow(&self, kerr: Kerr, place: &Place) -> Option<Flow> {
        let matter = self.parts(kerr, place).0;
        (matter.density > 0.0).then_some(Flow {
            velocity: matter.velocity,
            field: matter.field,
        })
    }

    fn medium(&self, kerr: Kerr, place: &Place, frequency: f64, cos: f64) -> Medium {
        let (base, blob) = self.parts(kerr, place);
        let field = libm::sqrt(kerr.dot(place, base.field, base.field).max(0.0));
        let length = self.radio.length();
        let mut all = Medium::default();
        for matter in [Some(base), blob].into_iter().flatten() {
            let electrons = Electrons {
                density: matter.density,
                heat: matter.heat,
                field,
            };
            let medium = electrons.medium(self.radio.frequency * frequency, cos);
            for part in 0..4 {
                all.emission[part] += medium.emission[part] * length;
                all.absorption[part] += medium.absorption[part] * length;
            }
            if self.radio.faraday {
                for part in 0..3 {
                    all.rotation[part] += medium.rotation[part] * length;
                }
            }
        }
        all
    }

    fn reach(&self) -> f64 {
        self.reach
    }

    fn stride(&self, place: &Place) -> f64 {
        let blobs = self.blobs.iter();
        let small = blobs.fold(1.0_f64, |least, blob| {
            let near = (place.radius - blob.radius).abs() < 5.0 * blob.size;
            let part = 0.4 * blob.size / place.radius;
            least.min(if near { part } else { 1.0 })
        });
        self.shape.stride(place).min(small)
    }
}

impl SoftDisk {
    fn velocity(&self, kerr: Kerr, place: &Place) -> DVec4 {
        if place.radius > r_isco(kerr.spin) {
            let omega = kerr.turning(place.radius);
            let along = DVec4::new(1.0, 0.0, 0.0, omega * place.width());
            along / libm::sqrt(-kerr.dot(place, along, along))
        } else {
            kerr.sinking(place, 0.0)
        }
    }

    /// How dense it is, against the middle of its plane.
    fn cover(&self, kerr: Kerr, place: &Place) -> f64 {
        let (r, inner) = (place.radius, r_isco(kerr.spin));
        let part = place.direction.z / self.height;
        // Gas that falls in is thin, and the edge outside is soft.
        let inside = smooth((r / inner - 0.75) / 0.35);
        let outside = 1.0 - smooth((r / self.outer - 0.75) / 0.25);
        libm::exp(-0.5 * part * part) * inside * outside
    }

    /// Temperature in kelvin: at the surface that which belongs to the light, and more below it
    /// (Eddington 1926).
    pub fn kelvin(&self, kerr: Kerr, place: &Place) -> f64 {
        let above = libm::erfc(place.direction.z.abs() / (self.height * std::f64::consts::SQRT_2));
        self.effective(kerr, hottest(kerr), place.radius)
            * libm::pow(0.75 * (0.5 * self.depth * above + 2.0 / 3.0), 0.25)
    }

    /// Temperature in kelvin of a black body that gives off as much light as the disk at a radius.
    pub(crate) fn effective(&self, kerr: Kerr, hottest: f64, radius: f64) -> f64 {
        // Inside of the last orbit no more heat is made. The gas keeps what it had a little outside.
        let radius = radius.max(1.1 * r_isco(kerr.spin));
        let bright = page_thorne_flux(radius, kerr.spin) / radius;
        self.kelvin * libm::pow(bright / hottest, 0.25)
    }
}

/// The most light from any radius of a thin disk.
pub(crate) fn hottest(kerr: Kerr) -> f64 {
    let inner = r_isco(kerr.spin);
    (1..400)
        .map(|index| {
            let r = inner * (1.0 + 0.005 * f64::from(index));
            page_thorne_flux(r, kerr.spin) / r
        })
        .fold(0.0, f64::max)
}

/// From 0 to 1 without a corner.
fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// A soft disk for the light of one colour, in units of the brightness of a black body at the
/// hottest place. `I` only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlowingDisk {
    pub disk: SoftDisk,
    /// Frequency at the eye in Hz.
    pub frequency: f64,
}

impl Gas for GlowingDisk {
    fn flow(&self, kerr: Kerr, place: &Place) -> Option<Flow> {
        (self.disk.cover(kerr, place) > 0.0).then(|| Flow {
            velocity: self.disk.velocity(kerr, place),
            field: DVec4::ZERO,
        })
    }

    fn medium(&self, kerr: Kerr, place: &Place, frequency: f64, _: f64) -> Medium {
        use crate::synchrotron::{BOLTZMANN, PLANCK};
        // Straight down through the middle it is `depth` in all.
        let height = self.disk.height * place.radius * libm::sqrt(2.0 * PI);
        let take = self.disk.depth * self.disk.cover(kerr, place) / height;
        let glow = |frequency: f64, kelvin: f64| {
            let x = PLANCK * frequency / (BOLTZMANN * kelvin);
            libm::pow(frequency / self.frequency, 3.0) / libm::expm1(x)
        };
        let kelvin = self.disk.kelvin(kerr, place);
        let bright =
            glow(self.frequency * frequency, kelvin) / glow(self.frequency, self.disk.kelvin);
        Medium {
            emission: [take * bright, 0.0, 0.0, 0.0],
            absorption: [take, 0.0, 0.0, 0.0],
            rotation: [0.0; 3],
        }
    }

    fn reach(&self) -> f64 {
        self.disk.outer * 1.05
    }

    fn stride(&self, place: &Place) -> f64 {
        Shape::SoftDisk(self.disk).stride(place)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kind of gas moves slower than light and has its field at right angles, near the
    /// horizon and on the axis too.
    #[test]
    fn velocities_have_length_one() {
        let lines = FieldLines {
            radial: 0.5,
            vertical: 1.0,
            around: -0.7,
        };
        let flow = HotFlow {
            density: 1e6,
            heat: 50.0,
            height: 0.5,
            magnetism: 0.1,
            infall: 0.3,
            lines,
        };
        let jet = Jet {
            density: 1e3,
            heat: 30.0,
            field: 10.0,
            opening: 2.0,
            thickness: 0.3,
            speed: 3.0,
            still: 5.0,
        };
        let shapes = [
            Shape::HotFlow(flow),
            Shape::HotFlow(HotFlow {
                infall: 1.0,
                ..flow
            }),
            Shape::Jet(jet),
        ];
        let mut worst: f64 = 0.0;
        for spin in [0.0, 0.9, -0.9] {
            let kerr = Kerr { spin };
            for shape in &shapes {
                for radius in [kerr.horizon() * 1.001, 2.5, 4.0, 5.5, 20.0, 300.0] {
                    for theta in [1e-6, 0.3, 1.2, PI / 2.0, 2.8] {
                        let place = Place::new(0.0, radius, theta, 0.7);
                        let matter = shape.matter(kerr, &place);
                        let u = matter.velocity;
                        assert!(u.x > 0.0);
                        worst = worst.max((kerr.dot(&place, u, u) + 1.0).abs() / (u.x * u.x));
                        let size = libm::sqrt(kerr.dot(&place, matter.field, matter.field));
                        let off = kerr.dot(&place, u, matter.field) / (u.x * size.max(1e-300));
                        assert!(off.abs() < 1e-8, "{shape:?} {place:?}: {off:.1e}");
                    }
                }
            }
        }
        println!("lengths of velocities are {worst:.1e} off");
        assert!(worst < 1e-10);
    }

    /// A blob that isn't torn comes back after one turn, and its light is where it was.
    #[test]
    fn blobs_come_around() {
        let kerr = Kerr { spin: 0.5 };
        let blob = Blob {
            radius: 9.0,
            phase: 0.3,
            size: 1.0,
            density: 1.0,
            heat: 1.0,
            shear: 0.0,
        };
        let turn = 2.0 * PI / kerr.turning(9.0);
        assert!((turn / (2.0 * PI) - 27.5).abs() < 1e-12);
        for (time, share) in [(0.0, 1.0), (turn, 1.0), (0.5 * turn, 0.0)] {
            let there = blob.share(kerr, &Place::new(time, 9.0, PI / 2.0, 0.3));
            assert!((there - share).abs() < 1e-9);
        }
    }
}
