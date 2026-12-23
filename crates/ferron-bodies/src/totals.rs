//! What physics says should stay the same.

use super::rapier::prelude::*;
use super::{spin, turn};

/// Sums over all rigid and soft bodies that can move and aren't controlled by the program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Totals {
    pub mass: f32,
    pub momentum: Vector,
    /// Around the origin, from both the way and the spin of each body.
    pub angular_momentum: AngVector,
    /// Of moving and of spinning.
    pub kinetic_energy: f32,
    /// Of the height. Zero at the origin. What it took to bend a soft body isn't counted.
    pub potential_energy: f32,
}

impl Totals {
    /// Add up everything in a world, asleep or not.
    pub fn of(world: &PhysicsWorld) -> Self {
        let mut totals = Self {
            mass: 0.0,
            momentum: Vector::ZERO,
            angular_momentum: AngVector::default(),
            kinetic_energy: 0.0,
            potential_energy: 0.0,
        };
        for (_, body) in world.bodies.iter() {
            // Soft bodies have a hidden rigid one as well, which counts as dynamic.
            if body.body_type() == RigidBodyType::Dynamic {
                totals.add(world, body.mass(), body.center_of_mass(), body.linvel());
                totals.angular_momentum += spin(body);
                let moving = body.mass() * body.linvel().length_squared() / 2.0;
                totals.kinetic_energy += body.kinetic_energy() - moving;
            }
        }
        for (_, body) in world.soft_bodies() {
            for particle in body.particles().iter().filter(|p| !p.is_pinned()) {
                totals.add(
                    world,
                    particle.mass(),
                    particle.position(),
                    particle.velocity(),
                );
            }
        }
        totals
    }

    /// Count a mass that doesn't spin.
    fn add(&mut self, world: &PhysicsWorld, mass: f32, at: Vector, velocity: Vector) {
        let momentum = velocity * mass;
        self.mass += mass;
        self.momentum += momentum;
        self.angular_momentum += turn(at, momentum);
        self.kinetic_energy += momentum.dot(velocity) / 2.0;
        self.potential_energy -= mass * world.gravity.dot(at);
    }

    /// Kinetic and potential energy together.
    pub fn energy(&self) -> f32 {
        self.kinetic_energy + self.potential_energy
    }
}
