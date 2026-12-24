//! What can be chosen about a liquid.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::Vec3;
use ferron_grid::{GridError, GridSettings};
use thiserror::Error;

use super::kernel::{self, REACH};

/// Most kinds of liquid at once.
pub const MAX_LIQUIDS: usize = 8;

/// The kind of a particle that isn't in the tank right now. Taps bring them back.
pub const PARKED: u32 = 255;

/// Most [`Tap`]s and most [`Drain`]s.
pub(crate) const MAX_TAPS: usize = 8;

/// One kind of liquid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Substance {
    /// Kilograms per cubic metre.
    pub density: f32,
    /// How thick it is, in pascal seconds.
    pub viscosity: f32,
    /// Its surface tension against air, in newtons per metre. Between two liquids it is the
    /// difference of their numbers, which is Antonow's rule.
    pub tension: f32,
}

impl Substance {
    /// Water at 20 °C.
    pub const WATER: Self = Self {
        density: 998.0,
        viscosity: 0.001,
        tension: 0.0728,
    };
    /// Olive oil at 20 °C.
    pub const OIL: Self = Self {
        density: 911.0,
        viscosity: 0.084,
        tension: 0.032,
    };
    /// Honey at 20 °C. It varies a lot.
    pub const HONEY: Self = Self {
        density: 1420.0,
        viscosity: 10.0,
        tension: 0.06,
    };
    /// Glycerol at 20 °C.
    pub const GLYCEROL: Self = Self {
        density: 1261.0,
        viscosity: 1.41,
        tension: 0.0634,
    };
}

/// How to keep the particles from crowding together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pressure {
    /// After divergence-free SPH (Bender and Koschier 2017): find the pressures with which the
    /// velocities don't make the liquid any denser, and then small shifts of the particles that
    /// make up for what is still wrong. Momentum is conserved.
    DivergenceFree {
        /// Go on until a step makes the liquid denser by no more than this, as a fraction. It is
        /// the root of the mean square over all particles. The shifts leave up to ten times as
        /// much.
        tolerance: f32,
        /// Stop after this many rounds in any case. Liquid that is 40 particles deep needs about 45
        /// when it is let go, and 10 when it is calm. It also works with fewer, but is softer then:
        /// it bounces a little before it comes to rest.
        ///
        /// Rounds that turn out not to be needed cost little each, but with few particles they add
        /// up. A lower limit is fine for splashes, while eddies need every round of the shifts.
        most: u32,
    },
    /// Implicit Position-Based Fluids (Diaz et al. 2025): move every particle to where the
    /// density is right, over and over. It doesn't blow up at any step size.
    PositionBased {
        /// How many rounds.
        rounds: u32,
    },
}

/// Pushes and pulls the liquid around a point, or around a line through a scene in 3D.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hand<D: Dim> {
    /// Where it is.
    pub at: D::Vec,
    /// The direction of the line. Zero for a point.
    pub along: D::Vec,
    /// How fast it moves.
    pub velocity: D::Vec,
    /// How far it reaches.
    pub radius: f32,
    /// How much it carries the liquid along with it, as a rate per second.
    pub grip: f32,
    /// How strongly it pulls the liquid in, as an acceleration. Pushes if it is negative.
    pub pull: f32,
}

/// Where liquid comes in: a stream from a round opening. It takes [`PARKED`] particles, and stops
/// when there are none left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tap<D: Dim> {
    /// The middle of the opening.
    pub at: D::Vec,
    /// Which way the liquid leaves, and how fast.
    pub velocity: D::Vec,
    /// The radius of the opening.
    pub radius: f32,
    /// Which of the liquids it is.
    pub kind: u32,
}

/// A box in which all liquid disappears. Its particles get [`PARKED`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drain<D: Dim> {
    /// The corner with the smallest coordinates.
    pub lower: D::Vec,
    /// The length of each side.
    pub size: D::Vec,
}

/// Everything about a [`Liquid`](super::Liquid) except where it is.
#[derive(Clone, Debug, PartialEq)]
pub struct LiquidSettings<D: Dim> {
    /// The corner with the smallest coordinates of the space that the liquid can be in. This is
    /// only for finding neighbours. What keeps the liquid in are [`Solid`](super::Solid)s.
    pub lower: D::Vec,
    /// The length of each side of that space.
    pub size: D::Vec,
    /// Whether what leaves on one side comes back on the other.
    pub wrap: D::PerAxis<bool>,
    /// The distance between particles at rest. A particle stands for a square or cube as wide.
    pub spacing: f32,
    /// What the liquids are. The numbers in a [`Fill`](super::Fill) refer to these.
    pub liquids: Vec<Substance>,
    /// Acceleration in metres per second squared.
    pub gravity: D::Vec,
    /// Seconds in one step. See [`LiquidSettings::good_time_step`].
    pub time_step: f32,
    /// How to keep the density right.
    pub pressure: Pressure,
    /// Viscosity in square metres per second that only acts on motion too small for the particles
    /// to show: on the part of the speed between neighbours that doesn't change evenly from place
    /// to place. Without it, particles of water never come to rest, because real viscosity is far
    /// too weak for things of their size. Waves and eddies hardly notice.
    ///
    /// It isn't physical. [`LiquidSettings::new`] chooses `0.1 * spacing * sqrt(9.81 * spacing)`.
    pub settling: f32,
    /// Something that pushes the liquid around.
    pub hand: Option<Hand<D>>,
    /// Where liquid comes in. At most 8.
    pub taps: Vec<Tap<D>>,
    /// Where it goes out. At most 8.
    pub drains: Vec<Drain<D>>,
}

/// Why there can't be such a liquid.
#[derive(Debug, Error)]
pub enum LiquidError {
    /// A setting is out of range.
    #[error("{name} is {value}, but has to be {range}")]
    Setting {
        /// Which one.
        name: &'static str,
        /// What it is.
        value: f32,
        /// What it can be.
        range: &'static str,
    },
    /// Too many or too few of something.
    #[error("{count} {name}, but there can be {least} to {most}")]
    Count {
        /// Of what.
        name: &'static str,
        /// How many there are.
        count: usize,
        /// The fewest that work.
        least: usize,
        /// The most that work.
        most: usize,
    },
    /// The lists of a [`Fill`](super::Fill) have different lengths.
    #[error("{positions} positions, {velocities} velocities, {kinds} kinds")]
    Lengths {
        /// How many positions there are.
        positions: usize,
        /// How many velocities there are.
        velocities: usize,
        /// How many kinds there are.
        kinds: usize,
    },
    /// Particles or taps of a liquid that isn't in the settings.
    #[error("there is no liquid number {0}")]
    Kind(u32),
    /// A solid that doesn't exist.
    #[error("there is no solid number {0}")]
    Solid(usize),
    /// [`Pressure::PositionBased`] with a solid that the liquid should move.
    #[error("only a liquid with pressures can move solids")]
    Free,
    /// The space, the number of particles or the device doesn't work.
    #[error(transparent)]
    Grid(#[from] GridError),
}

/// An error that names the setting unless `ok`.
fn check(name: &'static str, value: f32, ok: bool, range: &'static str) -> Result<(), LiquidError> {
    if ok {
        Ok(())
    } else {
        Err(LiquidError::Setting { name, value, range })
    }
}

fn positive(name: &'static str, value: f32) -> Result<(), LiquidError> {
    check(
        name,
        value,
        value.is_finite() && value > 0.0,
        "a number above 0",
    )
}

fn not_negative(name: &'static str, value: f32) -> Result<(), LiquidError> {
    check(
        name,
        value,
        value.is_finite() && value >= 0.0,
        "a number, and not below 0",
    )
}

pub(crate) fn finite<D: Dim>(name: &'static str, value: D::Vec) -> Result<(), LiquidError> {
    for axis in 0..D::AXES {
        check(name, value[axis], value[axis].is_finite(), "a number")?;
    }
    Ok(())
}

pub(crate) fn at_most(
    name: &'static str,
    count: usize,
    least: usize,
    most: usize,
) -> Result<(), LiquidError> {
    if (least..=most).contains(&count) {
        Ok(())
    } else {
        Err(LiquidError::Count {
            name,
            count,
            least,
            most,
        })
    }
}

/// The same vector in 3D, with zeros for what is missing.
pub(crate) fn widen<D: Dim>(v: D::Vec) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|axis| {
        if axis < D::AXES { v[axis] } else { 0.0 }
    }))
}

/// Without the axes that `D` doesn't have.
pub(crate) fn narrow<D: Dim>(v: Vec3) -> D::Vec {
    D::vec(|axis| v[axis])
}

impl<D: Dim> LiquidSettings<D> {
    /// Liquids in a space with walls, with Earth's gravity along y, and a time step for things
    /// that fall through half of the space.
    pub fn new(lower: D::Vec, size: D::Vec, spacing: f32, liquids: Vec<Substance>) -> Self {
        let mut settings = Self {
            lower,
            size,
            wrap: D::per_axis(|_| false),
            spacing,
            liquids,
            gravity: D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 }),
            time_step: 0.001,
            pressure: Pressure::DivergenceFree {
                tolerance: 1e-4,
                most: 30,
            },
            settling: 0.1 * spacing * libm::sqrtf(9.81 * spacing),
            hand: None,
            taps: vec![],
            drains: vec![],
        };
        settings.time_step = settings.good_time_step(libm::sqrtf(9.81 * size[1]));
        settings
    }

    /// Seconds in which nothing at `speed` moves further than 0.4 of the distance between
    /// particles, and in which surface tension doesn't tear at them. One and a half times the
    /// first of these is as good for waves and splashes, but eddies die sooner. Twice that is too
    /// much for deep, closed tanks, which start to boil. Whatever would go further than 1.2 of the
    /// distance in a step is slowed down, or it could jump through a wall.
    pub fn good_time_step(&self, speed: f32) -> f32 {
        let mut step = 0.4 * self.spacing / speed.max(1e-6);
        for liquid in &self.liquids {
            if liquid.tension > 0.0 {
                // Half of what the fastest ripple that particles can show allows: capillary waves
                // twice as long as the distance between them (Brackbill et al. 1992). Without the
                // half, drops burst.
                let cube = self.spacing * self.spacing * self.spacing;
                let ripple = liquid.density * cube / (std::f32::consts::TAU * liquid.tension);
                step = step.min(0.5 * libm::sqrtf(ripple));
            }
        }
        step
    }

    /// What a particle stands for, in cubic metres.
    pub fn particle_volume(&self) -> f32 {
        (0..D::AXES).map(|_| self.spacing).product()
    }

    /// Whether viscosity is strong enough that it has to be solved for. Otherwise the steps are
    /// short enough to just add its forces.
    pub fn thick(&self) -> bool {
        self.thicker_than(0.05)
    }

    /// Whether viscosity spreads speeds further than this in a step, as a part of the square of the
    /// distance between particles.
    pub(crate) fn thicker_than(&self, most: f32) -> bool {
        self.liquids.iter().any(|liquid| {
            let spread = liquid.viscosity / liquid.density * self.time_step;
            spread > most * self.spacing * self.spacing
        })
    }

    /// Whether any of the liquids has a surface tension.
    pub(crate) fn pulls(&self) -> bool {
        self.liquids.iter().any(|liquid| liquid.tension > 0.0)
    }

    /// The space and how far particles notice each other.
    pub(crate) fn grid(&self) -> GridSettings<D> {
        GridSettings {
            lower: self.lower,
            size: self.size,
            wrap: self.wrap,
            radius: self.spacing * REACH,
        }
    }

    pub(crate) fn check(&self) -> Result<(), LiquidError> {
        positive("spacing", self.spacing)?;
        positive("time_step", self.time_step)?;
        finite::<D>("gravity", self.gravity)?;
        not_negative("settling", self.settling)?;
        at_most("liquids", self.liquids.len(), 1, MAX_LIQUIDS)?;
        for liquid in &self.liquids {
            positive("density", liquid.density)?;
            not_negative("viscosity", liquid.viscosity)?;
            not_negative("tension", liquid.tension)?;
        }
        match self.pressure {
            Pressure::DivergenceFree { tolerance, most } => {
                not_negative("tolerance", tolerance)?;
                at_most("rounds", most as usize, 1, 1000)?;
            }
            Pressure::PositionBased { rounds } => at_most("rounds", rounds as usize, 1, 1000)?,
        }
        if let Some(hand) = self.hand {
            finite::<D>("at", hand.at)?;
            finite::<D>("along", hand.along)?;
            finite::<D>("velocity", hand.velocity)?;
            positive("radius", hand.radius)?;
            not_negative("grip", hand.grip)?;
            check("pull", hand.pull, hand.pull.is_finite(), "a number")?;
        }
        at_most("taps", self.taps.len(), 0, MAX_TAPS)?;
        for tap in &self.taps {
            finite::<D>("at", tap.at)?;
            finite::<D>("velocity", tap.velocity)?;
            positive("speed", widen::<D>(tap.velocity).length())?;
            positive("radius", tap.radius)?;
            if tap.kind as usize >= self.liquids.len() {
                return Err(LiquidError::Kind(tap.kind));
            }
        }
        at_most("drains", self.drains.len(), 0, MAX_TAPS)?;
        for drain in &self.drains {
            finite::<D>("lower", drain.lower)?;
            finite::<D>("size", drain.size)?;
        }
        Ok(())
    }
}

/// Most neighbours of a particle, solids included. A liquid at rest has 13 in 2D and 33 in 3D.
pub(crate) fn most_neighbours<D: Dim>() -> u32 {
    if D::AXES == 2 { 32 } else { 80 }
}

/// `Kind` in `common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Kind {
    density: f32,
    viscosity: f32,
    tension: f32,
    _pad: f32,
}

/// `DrainBox` in `common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct DrainBox {
    lower: [f32; 4],
    upper: [f32; 4],
}

/// `Settings` in `common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Uniform {
    time_step: f32,
    reach: f32,
    volume: f32,
    norm: f32,
    count: u32,
    room: u32,
    walls: u32,
    drains: u32,
    gravity: [f32; 4],
    skin: f32,
    friction: f32,
    softening: f32,
    simple: u32,
    tolerance: f32,
    relaxation: f32,
    spacing: f32,
    grip: f32,
    hand_at: [f32; 4],
    hand_along: [f32; 4],
    hand_velocity: [f32; 4],
    parking: [f32; 4],
    parking_rows: [u32; 4],
    settling: f32,
    contact: f32,
    whole: f32,
    clasp: f32,
    stick: f32,
    _pad: [f32; 3],
    kinds: [Kind; MAX_LIQUIDS],
    drain_boxes: [DrainBox; MAX_TAPS],
}

const _: () = assert!(size_of::<Uniform>() == 12 * 16 + 16 * MAX_LIQUIDS + 32 * MAX_TAPS);

fn wide<D: Dim>(v: D::Vec, last: f32) -> [f32; 4] {
    widen::<D>(v).extend(last).to_array()
}

impl Uniform {
    pub(crate) fn new<D: Dim>(settings: &LiquidSettings<D>, count: u32, walls: u32) -> Self {
        let spacing = f64::from(settings.spacing);
        let reach = spacing * f64::from(REACH);
        let axes = D::AXES as f64;
        let skin = kernel::Skin::new::<D>(spacing);
        let mut kinds = [Kind::default(); MAX_LIQUIDS];
        for (kind, liquid) in kinds.iter_mut().zip(&settings.liquids) {
            *kind = Kind {
                density: liquid.density,
                viscosity: liquid.viscosity,
                tension: liquid.tension,
                _pad: 0.0,
            };
        }
        let mut drain_boxes = [DrainBox::default(); MAX_TAPS];
        for (slot, drain) in drain_boxes.iter_mut().zip(&settings.drains) {
            *slot = DrainBox {
                lower: wide::<D>(drain.lower, 0.0),
                upper: wide::<D>(drain.lower + drain.size, 0.0),
            };
        }
        let hand = settings.hand.unwrap_or(Hand {
            at: D::vec(|_| 0.0),
            along: D::vec(|_| 0.0),
            velocity: D::vec(|_| 0.0),
            radius: 0.0,
            grip: 0.0,
            pull: 0.0,
        });
        Self {
            time_step: settings.time_step,
            reach: reach as f32,
            volume: settings.particle_volume(),
            norm: (kernel::norm::<D>() / libm::pow(reach, axes)) as f32,
            count,
            room: most_neighbours::<D>(),
            walls,
            drains: settings.drains.len() as u32,
            gravity: wide::<D>(settings.gravity, 0.0),
            skin: if settings.pulls() {
                skin.stress as f32
            } else {
                0.0
            },
            friction: (kernel::friction::<D>() * libm::pow(spacing, -1.0 - axes)) as f32,
            softening: (kernel::SOFTENING * spacing * spacing) as f32,
            simple: 1,
            tolerance: match settings.pressure {
                Pressure::DivergenceFree { tolerance, .. } => tolerance,
                Pressure::PositionBased { .. } => 0.0,
            },
            relaxation: 0.0,
            spacing: settings.spacing,
            // What is left of a difference in speed after a step.
            grip: -libm::expm1f(-hand.grip * settings.time_step),
            hand_at: wide::<D>(hand.at, hand.radius),
            hand_along: wide::<D>(hand.along, hand.pull),
            hand_velocity: wide::<D>(hand.velocity, 0.0),
            parking: [0.0; 4],
            parking_rows: [1; 4],
            settling: settings.settling,
            // The surface of a solid is half a spacing above its samples.
            contact: kernel::sheet::<D>(0.5) as f32,
            whole: skin.whole as f32,
            clasp: skin.clasp as f32,
            stick: skin.stick as f32,
            _pad: [0.0; 3],
            kinds,
            drain_boxes,
        }
    }

    /// Whether viscosity has to be solved for.
    pub(crate) fn with_thick(mut self, thick: bool) -> Self {
        self.simple = u32::from(!thick);
        self
    }

    /// How far the pressure solver goes in each round.
    pub(crate) fn with_relaxation(mut self, relaxation: f32) -> Self {
        self.relaxation = relaxation;
        self
    }

    /// Where unused particles are, and how many fit along x and z.
    pub(crate) fn with_parking(mut self, top: Vec3, [across, deep]: [u32; 2]) -> Self {
        self.parking = top.extend(0.0).to_array();
        self.parking_rows = [across, 1, deep, 1];
        self
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn bad_settings_are_refused() {
        let good = LiquidSettings::<D2>::new(Vec2::ZERO, Vec2::ONE, 0.01, vec![Substance::WATER]);
        assert!(good.check().is_ok());
        type Change = fn(&mut LiquidSettings<D2>);
        let changes: [(&str, Change); 7] = [
            ("spacing", |s| s.spacing = 0.0),
            ("time_step", |s| s.time_step = f32::NAN),
            ("gravity", |s| s.gravity.x = f32::INFINITY),
            ("liquids", |s| s.liquids.clear()),
            ("density", |s| s.liquids[0].density = -1.0),
            ("viscosity", |s| s.liquids[0].viscosity = -1.0),
            ("rounds", |s| {
                s.pressure = Pressure::PositionBased { rounds: 0 }
            }),
        ];
        for (name, change) in changes {
            let mut bad = good.clone();
            change(&mut bad);
            let error = bad.check().expect_err(name).to_string();
            assert!(error.contains(name), "{name}: {error}");
        }
    }

    #[test]
    fn honey_is_thick_and_water_is_not() {
        let mut settings = LiquidSettings::<D3>::new(
            D3::vec(|_| 0.0),
            D3::vec(|_| 1.0),
            0.01,
            vec![Substance::WATER],
        );
        assert!(!settings.thick());
        settings.liquids.push(Substance::HONEY);
        assert!(settings.thick());
    }
}
