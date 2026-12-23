//! What physics says should stay the same.

use super::rapier::prelude::*;
use super::{spin, turn};

/// Sums over all bodies that can move and aren't controlled by the program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Totals {
    pub mass: f32,
    pub momentum: Vector,
    /// Around the origin, from both the way and the spin of each body.
    pub angular_momentum: AngVector,
    /// Of moving and of spinning.
    pub kinetic_energy: f32,
    /// Zero at the origin. Falls when something falls.
    pub potential_energy: f32,
}

impl Totals {
    /// Add up the rigid bodies in a world, asleep or not. Soft bodies aren't counted.
    pub fn of(world: &PhysicsWorld) -> Self {
        let mut totals = Self {
            mass: 0.0,
            momentum: Vector::ZERO,
            angular_momentum: AngVector::default(),
            kinetic_energy: 0.0,
            potential_energy: 0.0,
        };
        for (_, body) in world.bodies.iter().filter(|(_, body)| body.is_dynamic()) {
            let momentum = body.linvel() * body.mass();
            totals.mass += body.mass();
            totals.momentum += momentum;
            totals.angular_momentum += spin(body) + turn(body.center_of_mass(), momentum);
            totals.kinetic_energy += body.kinetic_energy();
            totals.potential_energy -= body.mass() * world.gravity.dot(body.center_of_mass());
        }
        totals
    }

    /// Kinetic and potential energy together.
    pub fn energy(&self) -> f32 {
        self.kinetic_energy + self.potential_energy
    }
}
