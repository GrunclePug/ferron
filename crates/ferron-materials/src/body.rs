//! Bodies that matter moves.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::{Mat3, Vec3};

use crate::obstacle::{Push, Record, wide};
use crate::{MAX_OBSTACLES, Obstacle};

/// Something solid that matter moves, made of one or more obstacles.
///
/// Matter finds its speed together with its own steps, so nothing goes wrong if it is much lighter
/// than the matter around it.
#[derive(Clone, Debug, PartialEq)]
pub struct Body<D: Dim> {
    /// The numbers of the obstacles that it is made of. They move with it, whatever their own
    /// velocity and spin say.
    pub parts: Range<usize>,
    /// Its centre of mass.
    pub centre: D::Vec,
    /// How fast that moves.
    pub velocity: D::Vec,
    /// How fast it turns, in radians per second about each axis. In 2D only the third counts.
    pub spin: Vec3,
    /// One divided by the mass, for each axis. 0 for those it can't move along. In 2D this is the
    /// mass for one metre of depth.
    pub inverse_mass: D::Vec,
    /// The inverse of the inertia about the centre of mass, the way the body is turned now. In 2D
    /// only the number for turning about the third axis counts.
    pub inverse_inertia: Mat3,
    /// How much faster it gets each second because of everything but the matter, such as gravity.
    pub pull: D::Vec,
    /// How much faster it turns each second because of that.
    pub twist: Vec3,
}

/// Where matter has moved a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved<D: Dim> {
    /// Its centre of mass.
    pub centre: D::Vec,
    /// How fast that moves.
    pub velocity: D::Vec,
    /// How fast it turns.
    pub spin: Vec3,
    /// How far it has turned since [`Matter::set_bodies`](crate::Matter::set_bodies), in radians
    /// about each axis.
    pub turned: Vec3,
    /// What matter did to it, with the torque about its centre of mass. On average over the steps
    /// of the last [`Matter::encode`](crate::Matter::encode).
    pub push: Push,
}

/// `Free` in `free.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct FreeRecord {
    inverse_mass: [f32; 4],
    inverse_inertia: [[f32; 4]; 3],
    middle: [f32; 4],
    velocity: [f32; 4],
    spin: [f32; 4],
    pull: [f32; 4],
    twist: [f32; 4],
}

/// `Frees` in `free.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Frees {
    pub count: u32,
    pub scale: f32,
    pub pad: [f32; 2],
    pub bodies: [FreeRecord; MAX_OBSTACLES],
}

const _: () = assert!(size_of::<Frees>() == 16 + 144 * MAX_OBSTACLES);

/// `Mover` in `free.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Mover {
    middle: [f32; 4],
    velocity: [f32; 4],
    spin: [f32; 4],
    old: [[f32; 4]; 2],
    turned: [f32; 4],
}

/// The size of `Movers` in `free.wgsl`.
pub(crate) const MOVERS: usize = MAX_OBSTACLES * (size_of::<Mover>() + size_of::<Record>());

const _: () = assert!(MOVERS == MAX_OBSTACLES * (96 + 112));

impl<D: Dim> Body<D> {
    /// Whether all its numbers are finite, no mass is below 0, and it has some of the obstacles.
    pub(crate) fn check(&self, obstacles: &[Obstacle<D>]) -> bool {
        !self.parts.is_empty()
            && self.parts.end <= obstacles.len()
            && [self.centre, self.velocity, self.inverse_mass, self.pull]
                .into_iter()
                .all(|vector| wide::<D>(vector).is_finite())
            && wide::<D>(self.inverse_mass).min_element() >= 0.0
            && self.spin.is_finite()
            && self.inverse_inertia.is_finite()
            && self.twist.is_finite()
    }

    pub(crate) fn record(&self, time_step: f32) -> FreeRecord {
        // In 2D bodies only turn about the third axis.
        let flat = D::AXES == 2;
        let about = |spin: Vec3| {
            let kept = if flat { spin * Vec3::Z } else { spin };
            kept.extend(0.0).to_array()
        };
        let lean = self.inverse_inertia;
        let lean = if flat {
            Mat3::from_diagonal(Vec3::Z * lean.z_axis.z)
        } else {
            lean
        };
        let long = |vector| wide::<D>(vector).extend(0.0).to_array();
        FreeRecord {
            inverse_mass: long(self.inverse_mass),
            inverse_inertia: [lean.x_axis, lean.y_axis, lean.z_axis]
                .map(|column| column.extend(0.0).to_array()),
            middle: long(self.centre),
            velocity: long(self.velocity),
            spin: about(self.spin),
            pull: (wide::<D>(self.pull) * time_step).extend(0.0).to_array(),
            twist: about(self.twist * time_step),
        }
    }
}

impl Mover {
    /// The body after a step that begins where this is.
    pub(crate) fn moved<D: Dim>(&self, push: Push, time_step: f32) -> Moved<D> {
        let after = |from: f32, speed: f32| from + speed * time_step;
        let turned = |axis: usize| after(self.turned[axis], self.spin[axis]);
        Moved {
            centre: D::vec(|axis| after(self.middle[axis], self.velocity[axis])),
            velocity: D::vec(|axis| self.velocity[axis]),
            spin: Vec3::from_array(std::array::from_fn(|axis| self.spin[axis])),
            turned: Vec3::from_array(std::array::from_fn(turned)),
            push,
        }
    }
}
