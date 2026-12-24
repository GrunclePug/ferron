//! Solid things in the air, and what the air does to them.

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::{Mat3, Vec3};

/// The number of a body and how far its surface is from a place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    /// Less than 0 inside. It must be right near the surface, where it decides where between two
    /// cells the surface is.
    pub distance: f32,
    /// From 0 to one less than the number of bodies.
    pub body: u32,
}

/// How a body moves. Its surface has this velocity, and the air sticks to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion<D: Dim> {
    pub velocity: D::Vec,
    /// What the body turns around. Torque is measured around it too.
    pub centre: D::Vec,
    /// Radians in a unit of time around each axis. Only the last one matters in 2D, where it is
    /// from x to y.
    pub spin: [f32; 3],
}

/// What a [`Shape`] looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Form<D: Dim> {
    Ball {
        radius: f32,
    },
    /// `half` is half of its size along each of its axes. Its edges can be `round`, which doesn't
    /// make it larger.
    Block {
        half: D::Vec,
        round: f32,
    },
    /// Everything that is no farther than `radius` from a line along its y axis. The line goes
    /// `half` in both directions.
    Capsule {
        half: f32,
        radius: f32,
    },
}

/// Something solid that can move. A body can consist of many of these. How it moves is in its
/// [`Motion`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape<D: Dim> {
    pub form: Form<D>,
    /// Where its middle is.
    pub place: D::Vec,
    /// How it is turned, as a quaternion of length 1: x, y, z and w. See [`turned`] for 2D.
    pub turn: [f32; 4],
    /// The number of its body.
    pub body: u32,
}

/// The [`Shape::turn`] for an angle from x to y in radians.
pub fn turned(angle: f32) -> [f32; 4] {
    let (sin, cos) = libm::sincosf(0.5 * angle);
    [0.0, 0.0, sin, cos]
}

/// What the air does to a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Force<D: Dim> {
    /// In 2D this is for each unit of length across the plane.
    pub force: D::DVec,
    /// Around each axis. Only the last one is used in 2D.
    pub torque: [f64; 3],
}

/// What the air needs to know about a body to move it.
///
/// The centre of its [`Motion`] has to be its centre of mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Free<D: Dim> {
    /// One divided by the mass, for each axis. 0 for those it can't move along. In 2D this is the
    /// mass for each unit of length across the plane.
    pub inverse_mass: D::Vec,
    /// The inverse of the inertia around the centre of mass, the way the body is turned now. In 2D
    /// only the number for turning around z counts.
    pub inverse_inertia: Mat3,
    /// How much faster it gets each second because of everything but the air, such as gravity.
    pub pull: D::Vec,
    /// How much faster it turns each second because of that.
    pub twist: Vec3,
}

/// `Shape` in `solids.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuShape {
    place: [f32; 4],
    turn: [f32; 4],
    half: [f32; 4],
}

const _: () = assert!(size_of::<GpuShape>() == 48);

/// `Motion` in `solids.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct GpuMotion {
    velocity: [f32; 4],
    centre: [f32; 4],
    spin: [f32; 4],
}

const _: () = assert!(size_of::<GpuMotion>() == 48);

/// How many vectors there are for each [`Free`].
pub(crate) const FREE_VECTORS: usize = 6;

/// The word for a cell that is far from everything.
pub(crate) const NOTHING: u32 = 0x7fff;

/// The most bodies whose numbers fit in a word.
pub(crate) const MOST_BODIES: u32 = 0x7fff;

/// How many numbers there are for each body: 64 bits for each part of force and torque.
pub(crate) const FORCE_WORDS: usize = 12;

/// Functions about solid things that the shaders share.
pub(crate) const SOURCE: &str = include_str!("solids.wgsl");

/// Fill the axes that a vector doesn't have with zeros.
pub(crate) fn wide<D: Dim>(value: impl Fn(usize) -> f32, last: f32) -> [f32; 4] {
    let mut out = [0.0, 0.0, 0.0, last];
    for (axis, part) in out.iter_mut().enumerate().take(D::AXES) {
        *part = value(axis);
    }
    out
}

impl Solid {
    /// The distance in quarters of a cell with 16 bits, and the body above.
    pub(crate) fn word(self, cell_size: f32, bodies: u32) -> u32 {
        let quarters = (self.distance / cell_size / 4.0).clamp(-1.0, 1.0);
        let distance = libm::roundf(quarters * 32767.0) as i16;
        u32::from(distance as u16) | (self.body.min(bodies - 1) << 16)
    }
}

impl<D: Dim> Motion<D> {
    /// Lengths in cells from the first cell, whose middle is at `first`, and times in steps.
    pub(crate) fn gpu(&self, cell_size: f32, time_step: f32, first: f32) -> GpuMotion {
        let [x, y, z] = self.spin.map(|spin| spin * time_step);
        GpuMotion {
            velocity: wide::<D>(|axis| self.velocity[axis] * time_step / cell_size, 0.0),
            centre: wide::<D>(|axis| self.centre[axis] / cell_size - first, 0.0),
            spin: [x, y, z, 0.0],
        }
    }
}

impl GpuMotion {
    /// The motion outside of the grid.
    pub(crate) fn read<D: Dim>(&self, cell_size: f32, time_step: f32, first: f32) -> Motion<D> {
        let [x, y, z, _] = self.spin.map(|spin| spin / time_step);
        Motion {
            velocity: D::vec(|axis| self.velocity[axis] * cell_size / time_step),
            centre: D::vec(|axis| (self.centre[axis] + first) * cell_size),
            spin: [x, y, z],
        }
    }

    /// The velocity and spin of the body.
    pub(crate) fn speeds(&self) -> [[f32; 4]; 2] {
        [self.velocity, self.spin]
    }
}

impl<D: Dim> Free<D> {
    /// The same in units of the grid, where the density of the air is 1.
    pub(crate) fn gpu(
        &self,
        cell_size: f32,
        time_step: f32,
        density: f32,
    ) -> [[f32; 4]; FREE_VECTORS] {
        let mass = density * (0..D::AXES).fold(1.0, |mass, _| mass * cell_size);
        let inertia = mass * cell_size * cell_size;
        let [a, b, c] = self
            .inverse_inertia
            .to_cols_array_2d()
            .map(|column| [0, 1, 2].map(|row| column[row] * inertia));
        let square = time_step * time_step;
        let twist = self.twist * square;
        [
            wide::<D>(|axis| self.inverse_mass[axis] * mass, 1.0),
            [a[0], a[1], a[2], 0.0],
            [b[0], b[1], b[2], 0.0],
            [c[0], c[1], c[2], 0.0],
            wide::<D>(|axis| self.pull[axis] * square / cell_size, 0.0),
            [twist.x, twist.y, twist.z, 0.0],
        ]
    }
}

impl<D: Dim> Shape<D> {
    pub(crate) fn gpu(&self, cell_size: f32, first: f32, bodies: u32) -> GpuShape {
        // In 2D, everything is as good as endless along the third axis.
        let endless = if D::AXES == 2 { 1e6 } else { 0.0 };
        let (half, round) = match self.form {
            Form::Ball { radius } => ([0.0, 0.0, endless], radius),
            Form::Block { half, round } => {
                let least = (0..D::AXES).map(|axis| half[axis]).fold(f32::MAX, f32::min);
                let round = round.clamp(0.0, least);
                let [x, y, z, _] = wide::<D>(|axis| half[axis] - round, 0.0);
                ([x, y, z + endless], round)
            }
            Form::Capsule { half, radius } => ([0.0, half, endless], radius),
        };
        GpuShape {
            place: wide::<D>(
                |axis| self.place[axis] / cell_size - first,
                round / cell_size,
            ),
            turn: self.turn,
            half: [
                half[0] / cell_size,
                half[1] / cell_size,
                half[2] / cell_size,
                self.body.min(bodies - 1) as f32,
            ],
        }
    }
}

/// Something so small and far inside of itself that nothing is near it.
pub(crate) fn no_shape() -> GpuShape {
    GpuShape {
        place: [0.0, 0.0, 0.0, -1e9],
        turn: [0.0, 0.0, 0.0, 1.0],
        half: [0.0; 4],
    }
}

/// The mean force on each body from sums over `steps` steps. `units` turn the numbers for force
/// and torque into the ones outside.
pub(crate) fn forces<D: Dim>(words: &[u32], steps: u32, units: [f64; 2]) -> Vec<Force<D>> {
    let steps = f64::from(steps.max(1));
    let part = |body: &[u32; FORCE_WORDS], i: usize| {
        let whole = u64::from(body[2 * i]) | (u64::from(body[2 * i + 1]) << 32);
        whole.cast_signed() as f64 / steps * units[i / 3]
    };
    let (bodies, _) = words.as_chunks::<FORCE_WORDS>();
    bodies
        .iter()
        .map(|body| Force {
            force: D::dvec(|axis| part(body, axis)),
            torque: std::array::from_fn(|axis| part(body, axis + 3)),
        })
        .collect()
}
