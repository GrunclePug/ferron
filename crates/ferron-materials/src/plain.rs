//! The same simulation on the processor, in `f64` and one particle after the other.
//!
//! It is slow and simple, so that the one on the GPU can be checked against it. It also knows
//! other ways of moving between particles and grid, to compare them.

use ferron_core::Dim;
use ferron_core::glam::{DMat3, DVec3, Vec3};

use crate::laws::{self, Law};
use crate::obstacle::{Obstacle, Push, wide};
use crate::settings::{MARGIN, MatterError, MatterSettings, Start};

/// How far from an obstacle a node with a liquid already feels it, in cells.
///
/// The walls of the box do the same: they are on nodes, and the next node is a cell away. That one
/// has to stay free for obstacles on nodes, too, however it is rounded. If only the nodes inside an
/// obstacle felt it, water would get into it and be pushed out in every step. That stirs water that
/// should rest, and what is under water feels up to a quarter less than its buoyancy.
///
/// Solids and grains bear shear, which calms them. They only feel an obstacle at nodes inside it:
/// something that falls into sand would otherwise land almost a cell too high.
const NEAR: f64 = 0.95;

/// How far an obstacle moves a particle out of itself in one step at most, in cells.
const WAY_OUT: f64 = 0.1;

/// How particles give their motion to the grid and get it back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transfer {
    /// Quadratic weights over 3 nodes along each axis, and an affine velocity field for each
    /// particle: the moving least squares method by Hu and others (2018). The GPU does this.
    Smooth,
    /// The same, but a particle also keeps this part of the velocity that the grid can't hold:
    /// ASFLIP by Fei and others (2021).
    Lively(f64),
    /// Two grids, half a cell apart, with 2 nodes along each axis: CK-MPM by Liu and others
    /// (2025).
    Compact,
    /// Particles only talk to the middles of cells, and only those to the nodes: MPM Lite by Feng
    /// and others (2026).
    Centres,
}

/// A particle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grain {
    /// Where it is. In 2D the third coordinate is 0.
    pub place: DVec3,
    /// How fast it moves.
    pub velocity: DVec3,
    /// How its velocity changes from place to place.
    pub rate: DMat3,
    /// Its elastic strain: the left Cauchy-Green tensor less 1.
    pub strain: DMat3,
    /// What else its material remembers. For sand and liquids by how much their volume grew, as a
    /// logarithm. For snow the same, and below 0 if it is packed. For mud how far it has flowed.
    /// For elastic matter 0, or 1 and more once it broke.
    pub memory: f64,
    /// Its volume at rest.
    pub volume: f64,
    /// The number of its material.
    pub material: usize,
}

/// Mass and momentum at a point of a grid.
#[derive(Clone, Copy, Default)]
struct Node {
    mass: f64,
    /// The volume at rest of the matter here, and later of what is solid as well.
    room: f64,
    /// The part of the matter that is liquid.
    wet: f64,
    /// Momentum first, then velocity.
    motion: DVec3,
    /// The velocity before any force.
    before: DVec3,
}

/// What the middle of a cell collects from its particles in [`Transfer::Centres`].
#[derive(Clone, Copy, Default)]
struct Centre {
    mass: f64,
    room: f64,
    wet: f64,
    motion: DVec3,
    rate: DMat3,
    stress: DMat3,
}

/// What all particles have together.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    /// Mass, in kilograms.
    pub mass: f64,
    /// Momentum.
    pub momentum: DVec3,
    /// Angular momentum about the origin.
    pub spin: DVec3,
    /// Energy of motion, in joules.
    pub motion: f64,
    /// Energy stored in elastic solids.
    pub strain: f64,
}

/// Matter on the processor.
pub struct Plain<D: Dim> {
    settings: MatterSettings<D>,
    transfer: Transfer,
    laws: Vec<(Law, f64)>,
    obstacles: Vec<Obstacle<D>>,
    pushes: Vec<(DVec3, DVec3)>,
    /// The particles, in the order of the start.
    pub grains: Vec<Grain>,
    size: [usize; 3],
}

impl<D: Dim> Plain<D> {
    /// Set up the particles in `start`.
    pub fn new(
        settings: &MatterSettings<D>,
        start: &Start<D>,
        transfer: Transfer,
    ) -> Result<Self, MatterError> {
        settings.check()?;
        start.check(settings, u32::MAX)?;
        let grains = (0..start.len())
            .map(|i| Grain {
                place: wide::<D>(start.positions[i]).as_dvec3(),
                velocity: wide::<D>(start.velocities[i]).as_dvec3(),
                rate: DMat3::ZERO,
                strain: DMat3::ZERO,
                memory: 0.0,
                volume: start.volumes[i].into(),
                material: start.materials[i] as usize,
            })
            .collect();
        let size = std::array::from_fn(|axis| {
            if axis >= D::AXES {
                1
            } else if settings.walls[axis].is_none() {
                settings.cells[axis] as usize
            } else {
                (settings.cells[axis] + 1 + 2 * MARGIN) as usize
            }
        });
        let laws = settings.materials.iter().map(|material| {
            (
                Law::from(&material.record(settings.cell)),
                f64::from(material.density),
            )
        });
        Ok(Self {
            transfer,
            laws: laws.collect(),
            obstacles: vec![],
            pushes: vec![],
            grains,
            size,
            settings: settings.clone(),
        })
    }

    /// Change the solid things.
    pub fn set_obstacles(&mut self, obstacles: &[Obstacle<D>]) {
        self.obstacles = obstacles.to_vec();
        self.pushes = vec![Default::default(); obstacles.len()];
    }

    /// The force and torque on each obstacle in the last step.
    pub fn pushes(&self) -> Vec<Push> {
        let time_step = f64::from(self.settings.time_step);
        let per_second = |impulse: DVec3| (impulse / time_step).as_vec3();
        self.pushes
            .iter()
            .map(|(force, torque)| Push {
                force: per_second(*force),
                torque: per_second(*torque),
            })
            .collect()
    }

    fn cell(&self) -> f64 {
        self.settings.cell.into()
    }

    /// How much room a cell has. In 2D, for one metre of depth.
    fn cell_volume(&self) -> f64 {
        (0..D::AXES).map(|_| self.cell()).product()
    }

    /// The number of the node at some coordinates, which may be around the corner.
    fn index(&self, at: [i64; 3]) -> usize {
        let mut index = 0;
        for axis in (0..3).rev() {
            let size = self.size[axis] as i64;
            let along = if axis < D::AXES && self.settings.walls[axis].is_none() {
                at[axis].rem_euclid(size)
            } else {
                at[axis].clamp(0, size - 1)
            };
            index = index * self.size[axis] + along as usize;
        }
        index
    }

    /// Where a node is, on a grid that is `shift` cells off.
    fn node_place(&self, index: usize, shift: f64) -> DVec3 {
        let mut rest = index;
        let lower = wide::<D>(self.settings.lower).as_dvec3();
        DVec3::from_array(std::array::from_fn(|axis| {
            let along = rest % self.size[axis];
            rest /= self.size[axis];
            if axis < D::AXES {
                lower[axis] + (along as f64 - self.margin(axis) + shift) * self.cell()
            } else {
                0.0
            }
        }))
    }

    fn margin(&self, axis: usize) -> f64 {
        if axis < D::AXES && self.settings.walls[axis].is_some() {
            f64::from(MARGIN)
        } else {
            0.0
        }
    }

    /// Calls `visit` with the number of each node that a particle touches, the way there from the
    /// particle, the weight, and how the weight changes when the particle moves.
    fn around(
        &self,
        place: DVec3,
        shift: f64,
        wide: bool,
        mut visit: impl FnMut(usize, DVec3, f64, DVec3),
    ) {
        let lower = self::wide::<D>(self.settings.lower).as_dvec3();
        let count = if wide { 3 } else { 2 };
        let mut base = [0_i64; 3];
        let mut weights = [[(1.0, 0.0); 3]; 3];
        let mut within = DVec3::ZERO;
        for axis in 0..D::AXES {
            let x = (place[axis] - lower[axis]) / self.cell() + self.margin(axis) - shift;
            let first = libm::floor(if wide { x - 0.5 } else { x });
            let f = x - first;
            base[axis] = first as i64;
            within[axis] = f;
            weights[axis] = if wide {
                [
                    (0.5 * (1.5 - f) * (1.5 - f), f - 1.5),
                    (0.75 - (f - 1.0) * (f - 1.0), 2.0 * (1.0 - f)),
                    (0.5 * (f - 0.5) * (f - 0.5), f - 0.5),
                ]
            } else {
                let turn = std::f64::consts::TAU * f;
                // Only the compact kernel has the wave.
                let bump = if self.transfer == Transfer::Compact {
                    (libm::sin(turn) / std::f64::consts::TAU, libm::cos(turn))
                } else {
                    (0.0, 0.0)
                };
                [
                    (1.0 - f + bump.0, bump.1 - 1.0),
                    (f - bump.0, 1.0 - bump.1),
                    (0.0, 0.0),
                ]
            };
        }
        for number in 0..count_all(count, D::AXES) {
            let mut rest = number;
            let mut at = base;
            let mut offset = DVec3::ZERO;
            let mut weight = 1.0;
            let mut slope = DVec3::ONE;
            for axis in 0..3 {
                if axis >= D::AXES {
                    slope[axis] = 0.0;
                    continue;
                }
                let step = rest % count;
                rest /= count;
                at[axis] += step as i64;
                offset[axis] = (step as f64 - within[axis]) * self.cell();
                let (value, change) = weights[axis][step];
                weight *= value;
                for other in 0..D::AXES {
                    slope[other] *= if other == axis {
                        change / self.cell()
                    } else {
                        value
                    };
                }
            }
            visit(self.index(at), offset, weight, slope);
        }
    }

    /// Take one step.
    pub fn step(&mut self) {
        self.pushes.fill(Default::default());
        match self.transfer {
            Transfer::Smooth => self.smooth(0.0),
            Transfer::Lively(share) => self.smooth(share),
            Transfer::Compact => self.compact(),
            Transfer::Centres => self.centres(),
        }
        let time_step: f64 = self.settings.time_step.into();
        for obstacle in &mut self.obstacles {
            *obstacle = obstacle.after(time_step);
        }
    }

    fn stress(&self, grain: &Grain) -> DMat3 {
        laws::stress(
            &self.laws[grain.material].0,
            grain.strain,
            grain.memory,
            grain.rate,
        )
    }

    fn mass(&self, grain: &Grain) -> f64 {
        self.laws[grain.material].1 * grain.volume
    }

    /// The volume at rest of a particle that is liquid.
    fn wet(&self, grain: &Grain) -> f64 {
        if self.laws[grain.material].0.kind == crate::material::Record::LIQUID {
            grain.volume
        } else {
            0.0
        }
    }

    fn empty<T: Clone + Default>(&self) -> Vec<T> {
        vec![T::default(); self.size.iter().product()]
    }

    fn smooth(&mut self, share: f64) {
        let time_step: f64 = self.settings.time_step.into();
        // The inverse of the second moment of the weights.
        let spread = 4.0 / (self.cell() * self.cell());
        let mut nodes: Vec<Node> = self.empty();
        for grain in &self.grains {
            let mass = self.mass(grain);
            let along =
                grain.rate * mass - self.stress(grain) * (time_step * spread * grain.volume);
            self.around(grain.place, 0.0, true, |i, offset, weight, _| {
                nodes[i].mass += weight * mass;
                nodes[i].room += weight * grain.volume;
                nodes[i].wet += weight * self.wet(grain);
                nodes[i].motion += (grain.velocity * mass + along * offset) * weight;
                nodes[i].before += (grain.velocity + grain.rate * offset) * mass * weight;
            });
        }
        self.move_nodes(&mut nodes, 0.0);
        let grains = std::mem::take(&mut self.grains);
        self.grains = grains
            .into_iter()
            .map(|grain| {
                let mut velocity = DVec3::ZERO;
                let mut before = DVec3::ZERO;
                let mut rate = DMat3::ZERO;
                let mut room = 0.0;
                self.around(grain.place, 0.0, true, |i, offset, weight, _| {
                    velocity += nodes[i].motion * weight;
                    before += nodes[i].before * weight;
                    room += nodes[i].room * weight;
                    rate += outer(nodes[i].motion, offset) * (weight * spread);
                });
                self.moved(
                    grain,
                    velocity,
                    (grain.velocity - before) * share,
                    rate,
                    rate,
                    room,
                )
            })
            .collect();
    }

    fn compact(&mut self) {
        const SHIFTS: [f64; 2] = [-0.25, 0.25];
        let time_step: f64 = self.settings.time_step.into();
        let mut grids: [Vec<Node>; 2] = [self.empty(), self.empty()];
        // The second moment of the weights, which is different for every particle.
        let spreads: Vec<DMat3> = self
            .grains
            .iter()
            .map(|grain| {
                let mut moment = DMat3::ZERO;
                for shift in SHIFTS {
                    self.around(grain.place, shift, false, |_, offset, weight, _| {
                        moment += outer(offset, offset) * (0.5 * weight);
                    });
                }
                if D::AXES == 2 {
                    moment.z_axis.z = 1.0;
                }
                moment.inverse()
            })
            .collect();
        for (grid, shift) in grids.iter_mut().zip(SHIFTS) {
            for grain in &self.grains {
                let mass = self.mass(grain);
                let force = self.stress(grain) * (-time_step * grain.volume);
                self.around(grain.place, shift, false, |i, offset, weight, slope| {
                    grid[i].mass += weight * mass;
                    grid[i].room += weight * grain.volume;
                    grid[i].wet += weight * self.wet(grain);
                    grid[i].motion +=
                        (grain.velocity + grain.rate * offset) * (weight * mass) + force * slope;
                });
            }
            self.move_nodes(grid, shift);
        }
        let grains = std::mem::take(&mut self.grains);
        self.grains = grains
            .into_iter()
            .zip(spreads)
            .map(|(grain, spread)| {
                let mut velocity = DVec3::ZERO;
                let mut moment = DMat3::ZERO;
                let mut slopes = DMat3::ZERO;
                let mut room = 0.0;
                for (grid, shift) in grids.iter().zip(SHIFTS) {
                    self.around(grain.place, shift, false, |i, offset, weight, slope| {
                        let motion = grid[i].motion * 0.5;
                        velocity += motion * weight;
                        moment += outer(motion, offset) * weight;
                        slopes += outer(motion, slope);
                        room += grid[i].room * 0.5 * weight;
                    });
                }
                self.moved(grain, velocity, DVec3::ZERO, moment * spread, slopes, room)
            })
            .collect();
    }

    fn centres(&mut self) {
        let time_step: f64 = self.settings.time_step.into();
        let mut centres: Vec<Centre> = self.empty();
        for grain in &self.grains {
            let mass = self.mass(grain);
            let stress = self.stress(grain) * grain.volume;
            self.around(grain.place, 0.5, false, |i, offset, weight, _| {
                let centre = &mut centres[i];
                centre.mass += weight * mass;
                centre.room += weight * grain.volume;
                centre.wet += weight * self.wet(grain);
                centre.motion += (grain.velocity + grain.rate * offset) * (weight * mass);
                centre.rate += grain.rate * (weight * mass);
                centre.stress += stress * weight;
            });
        }
        let mut nodes: Vec<Node> = self.empty();
        let corners = 1_usize << D::AXES;
        for (index, centre) in centres.iter().enumerate() {
            if centre.mass == 0.0 {
                continue;
            }
            for corner in 0..corners {
                let (node, offset) = self.corner(index, corner);
                let part = 1.0 / corners as f64;
                // The slope of linear weights in the middle of a cell.
                let slope = offset * (4.0 * part / (self.cell() * self.cell()));
                nodes[node].mass += centre.mass * part;
                nodes[node].room += centre.room * part;
                nodes[node].wet += centre.wet * part;
                nodes[node].motion += (centre.motion + centre.rate * offset) * part
                    - centre.stress * slope * time_step;
            }
        }
        self.move_nodes(&mut nodes, 0.0);
        let moved: Vec<(DVec3, DMat3)> = (0..centres.len())
            .map(|index| {
                let mut velocity = DVec3::ZERO;
                let mut rate = DMat3::ZERO;
                if centres[index].mass > 0.0 {
                    for corner in 0..corners {
                        let (node, offset) = self.corner(index, corner);
                        let motion = nodes[node].motion / corners as f64;
                        velocity += motion;
                        rate += outer(motion, offset * (4.0 / (self.cell() * self.cell())));
                    }
                }
                (velocity, rate)
            })
            .collect();
        let grains = std::mem::take(&mut self.grains);
        self.grains = grains
            .into_iter()
            .map(|grain| {
                let mut velocity = DVec3::ZERO;
                let mut rate = DMat3::ZERO;
                let mut room = 0.0;
                self.around(grain.place, 0.5, false, |i, _, weight, _| {
                    velocity += moved[i].0 * weight;
                    rate += moved[i].1 * weight;
                    room += centres[i].room * weight;
                });
                self.moved(grain, velocity, DVec3::ZERO, rate, rate, room)
            })
            .collect();
    }

    /// One of the nodes around the middle of a cell, and the way there.
    fn corner(&self, centre: usize, corner: usize) -> (usize, DVec3) {
        let mut rest = centre;
        let mut at = [0_i64; 3];
        let mut offset = DVec3::ZERO;
        for axis in 0..D::AXES {
            let far = corner >> axis & 1;
            at[axis] = (rest % self.size[axis] + far) as i64;
            rest /= self.size[axis];
            offset[axis] = (far as f64 - 0.5) * self.cell();
        }
        (self.index(at), offset)
    }

    /// How much of what a node reaches isn't solid.
    fn open_at(&self, place: DVec3) -> f64 {
        let mut open = 1.0;
        for obstacle in &self.obstacles {
            open *= outside(obstacle.record().surface(place).1 / self.cell());
        }
        let lower = wide::<D>(self.settings.lower).as_dvec3();
        let upper = wide::<D>(self.settings.upper()).as_dvec3();
        for axis in 0..D::AXES {
            if self.settings.walls[axis].is_some() {
                open *= outside((place[axis] - lower[axis]) / self.cell());
                open *= outside((upper[axis] - place[axis]) / self.cell());
            }
        }
        open
    }

    /// Turn momentum into velocity and let everything act on it that isn't the matter itself.
    fn move_nodes(&mut self, nodes: &mut [Node], shift: f64) {
        let time_step: f64 = self.settings.time_step.into();
        let fall = wide::<D>(self.settings.gravity).as_dvec3() * time_step;
        let lower = wide::<D>(self.settings.lower).as_dvec3();
        let upper = wide::<D>(self.settings.upper()).as_dvec3();
        let tiny = 1.0e-3 * self.cell();
        let solids: Vec<_> = self.obstacles.iter().map(Obstacle::record).collect();
        let full = self.cell_volume();
        for (index, node) in nodes.iter_mut().enumerate() {
            if node.mass <= 0.0 {
                continue;
            }
            node.wet /= node.room;
            let near = if node.wet > 0.5 {
                NEAR * self.cell()
            } else {
                0.0
            };
            // What is solid is full.
            node.room += (1.0 - self.open_at(self.node_place(index, shift))) * full;
            node.before /= node.mass;
            let mut velocity = node.motion / node.mass + fall;
            let place = self.node_place(index, shift);
            for (solid, push) in solids.iter().zip(&mut self.pushes) {
                let (normal, distance) = solid.surface(place);
                if distance >= near {
                    continue;
                }
                let arm = place - Vec3::from_array(solid.place).as_dvec3();
                let own = Vec3::from_array(solid.velocity).as_dvec3()
                    + Vec3::from_array(solid.spin).as_dvec3().cross(arm);
                let after = own + touch(velocity - own, normal, solid.friction.into());
                let impulse = (velocity - after) * node.mass;
                push.0 += impulse;
                push.1 += arm.cross(impulse);
                velocity = after;
            }
            for axis in 0..D::AXES {
                let Some(walls) = self.settings.walls[axis] else {
                    continue;
                };
                let normal = DVec3::AXES[axis];
                if place[axis] <= lower[axis] + tiny {
                    velocity = touch(velocity, normal, walls[0].record().into());
                } else if place[axis] >= upper[axis] - tiny {
                    velocity = touch(velocity, -normal, walls[1].record().into());
                }
            }
            node.motion = velocity;
        }
    }

    /// The particle after it got its velocity from the grid. `slopes` is what deforms it, and
    /// `room` the volume at rest of the matter in a cell around it.
    fn moved(
        &mut self,
        grain: Grain,
        velocity: DVec3,
        extra: DVec3,
        rate: DMat3,
        slopes: DMat3,
        room: f64,
    ) -> Grain {
        let time_step: f64 = self.settings.time_step.into();
        let change = slopes * time_step;
        let law = &self.laws[grain.material].0;
        let (strain, mut memory) = laws::settle(
            law,
            time_step,
            laws::deform(grain.strain, change),
            grain.memory,
            change,
        );
        if law.kind == crate::material::Record::LIQUID {
            let full = room / self.cell_volume();
            memory = laws::crowded(law, time_step, memory, full);
        }
        let lower = wide::<D>(self.settings.lower).as_dvec3();
        let upper = wide::<D>(self.settings.upper()).as_dvec3();
        let (velocity, out) = self.meet(&grain, velocity);
        let mut place = grain.place + velocity * time_step + out;
        for axis in 0..D::AXES {
            place[axis] = if self.settings.walls[axis].is_some() {
                place[axis].clamp(lower[axis], upper[axis])
            } else {
                lower[axis] + (place[axis] - lower[axis]).rem_euclid(upper[axis] - lower[axis])
            };
        }
        Grain {
            place,
            velocity: velocity + extra,
            rate,
            strain,
            memory,
            ..grain
        }
    }

    /// What obstacles do to a particle that would move into them: its new velocity, and how far
    /// it is moved out.
    fn meet(&mut self, grain: &Grain, mut velocity: DVec3) -> (DVec3, DVec3) {
        let time_step: f64 = self.settings.time_step.into();
        let mass = self.mass(grain);
        let mut out = DVec3::ZERO;
        for (obstacle, push) in self.obstacles.iter().zip(&mut self.pushes) {
            let solid = obstacle.record();
            let next = grain.place + velocity * time_step + out;
            let (normal, distance) = solid.surface(next);
            if distance >= 0.0 {
                continue;
            }
            let arm = next - Vec3::from_array(solid.place).as_dvec3();
            let own = Vec3::from_array(solid.velocity).as_dvec3()
                + Vec3::from_array(solid.spin).as_dvec3().cross(arm);
            let after = own + touch(velocity - own, normal, solid.friction.into());
            let impulse = (velocity - after) * mass;
            push.0 += impulse;
            push.1 += arm.cross(impulse);
            velocity = after;
            if solid.friction >= 0.0 {
                out += normal * (-distance).min(WAY_OUT * f64::from(self.settings.cell));
            }
        }
        (velocity, out)
    }

    /// Mass, momentum and energy of all particles.
    pub fn totals(&self) -> Totals {
        let mut totals = Totals::default();
        // What the affine velocity of a particle adds, for quadratic weights.
        let spread = self.cell() * self.cell() / 4.0;
        for grain in &self.grains {
            let mass = self.mass(grain);
            let rate = grain.rate;
            let turning = DVec3::new(
                rate.y_axis.z - rate.z_axis.y,
                rate.z_axis.x - rate.x_axis.z,
                rate.x_axis.y - rate.y_axis.x,
            );
            totals.mass += mass;
            totals.momentum += grain.velocity * mass;
            totals.spin += (grain.place.cross(grain.velocity) + turning * spread) * mass;
            let square: f64 = rate.to_cols_array().iter().map(|value| value * value).sum();
            totals.motion += 0.5 * mass * (grain.velocity.length_squared() + spread * square);
            if self.laws[grain.material].0.kind == crate::material::Record::ELASTIC {
                totals.strain +=
                    grain.volume * laws::energy(&self.laws[grain.material].0, grain.strain);
            }
        }
        totals
    }
}

/// How much of what a node reaches is outside something solid whose surface is this many cells
/// away: the integral of its weights from there on.
fn outside(far: f64) -> f64 {
    let x = far.clamp(-1.5, 1.5);
    if x.abs() < 0.5 {
        return 0.5 + x * (0.75 - x * x / 3.0);
    }
    let rest = 1.5 - x.abs();
    let less = rest * rest * rest / 6.0;
    if x > 0.0 { 1.0 - less } else { less }
}

/// The velocity along a surface that something with the velocity `v` relative to it is left with.
fn touch(v: DVec3, normal: DVec3, friction: f64) -> DVec3 {
    if friction < 0.0 {
        return DVec3::ZERO;
    }
    let into = v.dot(normal);
    if into >= 0.0 {
        return v;
    }
    let along = v - normal * into;
    let speed = along.length();
    if speed <= -friction * into {
        return DVec3::ZERO;
    }
    along * (1.0 + friction * into / speed)
}

/// The matrix `a bᵀ`.
fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

fn count_all(side: usize, axes: usize) -> usize {
    if axes == 2 {
        side * side
    } else {
        side * side * side
    }
}
