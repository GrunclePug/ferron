//! The box that matter is in, and the matter at the start.

use bytemuck::{Pod, Zeroable};
use ferron_core::{Dim, Rng};
use ferron_gpu::GpuError;
use thiserror::Error;

use crate::material::{Law, MAX_MATERIALS, Material, MaterialError};
use crate::obstacle::{Contact, MAX_OBSTACLES, wide};

/// Nodes of the grid beyond a wall. A particle at the wall reaches one node beyond it, and one
/// more keeps rounding harmless.
pub(crate) const MARGIN: u32 = 2;

/// How much of the step that is just stable is used. The rest is for matter that got stiffer
/// because something squeezed it.
const STEP_SHARE: f32 = 0.7;

/// Most cells of the grid, with those beyond the walls.
pub const MAX_CELLS: u32 = 1 << 24;

/// The box, its grid, and what is in it.
#[derive(Clone, Debug, PartialEq)]
pub struct MatterSettings<D: Dim> {
    /// The corner of the box with the lowest coordinates, in metres.
    pub lower: D::Vec,
    /// The width of a cell of the grid, in metres. Matter doesn't notice anything smaller, and a
    /// cell of it needs about 4 particles in 2D and 8 in 3D.
    pub cell: f32,
    /// How many cells the box has along each axis.
    pub cells: D::PerAxis<u32>,
    /// What the two walls across each axis are like, the lower one first. None if matter that
    /// leaves on one side comes back on the other. The number of cells along such an axis has to
    /// be a multiple of [`MatterSettings::BLOCK`].
    pub walls: D::PerAxis<Option<[Contact; 2]>>,
    /// How fast falling matter gets faster, in metres per second squared.
    pub gravity: D::Vec,
    /// The time step, in seconds. At most [`MatterSettings::longest_time_step`].
    pub time_step: f32,
    /// What the particles are made of.
    pub materials: Vec<Material>,
}

/// Why matter can't be simulated.
#[derive(Debug, Error)]
pub enum MatterError {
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
    /// A material makes no sense.
    #[error("material {0}: {1}")]
    Material(usize, MaterialError),
    /// Too many or no materials.
    #[error("{0} materials, but there have to be 1 to {MAX_MATERIALS}")]
    Materials(usize),
    /// The box has too many cells or none.
    #[error("{0} cells, but there have to be 1 to {MAX_CELLS}")]
    Cells(u64),
    /// The number of cells along an axis without walls doesn't fit.
    #[error("{0} cells along an axis without walls, but it has to be a multiple of {1}")]
    Wrap(u32, u32),
    /// Pressure waves would outrun the steps.
    #[error("a time step of {time_step} is too long for these materials, which need {longest}")]
    TimeStep {
        /// The time step asked for.
        time_step: f32,
        /// The longest that works.
        longest: f32,
    },
    /// The box, its grid, or whether it has walls can't change while matter is in it.
    #[error("the box of matter that is already there can't change")]
    Box,
    /// The lists that describe the particles have different lengths, or there are none.
    #[error(
        "{positions} positions, {velocities} velocities, {volumes} volumes, {materials} materials"
    )]
    Lengths {
        /// How many positions there are.
        positions: usize,
        /// How many velocities there are.
        velocities: usize,
        /// How many volumes there are.
        volumes: usize,
        /// How many numbers of materials there are.
        materials: usize,
    },
    /// There are more particles than one simulation can have.
    #[error("{0} particles, but there can be at most {1}")]
    Particles(usize, u32),
    /// A particle is outside the box, or has a bad velocity, volume or material.
    #[error("particle {0} makes no sense")]
    Particle(usize),
    /// Too many obstacles.
    #[error("{0} obstacles, but there can be at most {MAX_OBSTACLES}")]
    Obstacles(usize),
    /// An obstacle has a size that isn't above 0, or something that isn't a number.
    #[error("obstacle {0} makes no sense")]
    Obstacle(usize),
    /// A body has no obstacles, or something that isn't a number.
    #[error("body {0} makes no sense")]
    Body(usize),
    /// The device can't do it.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// `Space` in `matter.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Record {
    pub lower: [f32; 3],
    pub cell: f32,
    /// How many blocks of the grid there are along each axis.
    pub blocks: [u32; 3],
    pub time_step: f32,
    /// Cells between the walls.
    pub cells: [u32; 3],
    pub count: u32,
    pub gravity: [f32; 3],
    /// Bit `axis` is set if the box has no walls across that axis.
    pub wrap: u32,
    /// The friction of the lower and the upper walls, like `Contact::record`.
    pub walls: [[f32; 4]; 2],
    /// Whether any of the materials is a liquid.
    pub wet: u32,
    pub pad: [u32; 3],
    pub materials: [crate::material::Record; MAX_MATERIALS],
}

const _: () = assert!(size_of::<Record>() == 112 + 32 * MAX_MATERIALS);

impl<D: Dim> MatterSettings<D> {
    /// Cells along each side of a block of the grid. Every block has 64 of them.
    pub const BLOCK: u32 = if D::AXES == 2 { 8 } else { 4 };

    /// The longest time step that works for some materials on a grid.
    ///
    /// A pressure wave may cross at most one cell in a step (Bai and Schroeder 2022). What can be
    /// pulled, such as jelly, needs shorter steps, because a piece of it on its own swings as if
    /// it was pressed along all axes at once. And what is viscous may not even out over a cell in
    /// one step.
    pub fn longest_time_step(materials: &[Material], cell: f32) -> f32 {
        let longest = |material: &Material| {
            let axes = D::AXES as f32;
            let pulls = matches!(material.law, Law::Elastic { .. } | Law::Mud { .. });
            let swing = STEP_SHARE * cell / material.speed(if pulls { axes } else { 1.0 });
            match material.law {
                Law::Liquid { viscosity, .. } if viscosity > 0.0 => {
                    let even = cell * cell * material.density / (4.0 * axes * viscosity);
                    // Both slow it down together.
                    1.0 / (1.0 / swing + 1.0 / even)
                }
                _ => swing,
            }
        };
        materials.iter().map(longest).fold(f32::INFINITY, f32::min)
    }

    /// The corner of the box with the highest coordinates.
    pub fn upper(&self) -> D::Vec {
        D::vec(|axis| self.lower[axis] + self.cells[axis] as f32 * self.cell)
    }

    /// How many blocks of the grid there are along each axis.
    pub(crate) fn blocks(&self) -> [u32; 3] {
        std::array::from_fn(|axis| {
            if axis >= D::AXES {
                1
            } else if self.walls[axis].is_none() {
                self.cells[axis] / Self::BLOCK
            } else {
                // The nodes from one wall to the other, and those beyond them.
                (self.cells[axis] + 1 + 2 * MARGIN).div_ceil(Self::BLOCK)
            }
        })
    }

    /// Whether the settings make sense.
    pub fn check(&self) -> Result<(), MatterError> {
        let setting = |name, value, range| Err(MatterError::Setting { name, value, range });
        for (name, value) in [("the cell", self.cell), ("the time step", self.time_step)] {
            if !(value.is_finite() && value > 0.0) {
                return setting(name, value, "a number above 0");
            }
        }
        for axis in 0..D::AXES {
            for (name, value) in [
                ("a corner of the box", self.lower[axis]),
                ("gravity", self.gravity[axis]),
            ] {
                if !value.is_finite() {
                    return setting(name, value, "a number");
                }
            }
            match self.walls[axis] {
                Some(walls) => {
                    if let Some(wall) = walls.iter().find(|wall| !wall.check()) {
                        return setting("friction", wall.record(), "a number, and not below 0");
                    }
                }
                None if !self.cells[axis].is_multiple_of(Self::BLOCK) => {
                    return Err(MatterError::Wrap(self.cells[axis], Self::BLOCK));
                }
                None => {}
            }
        }
        // Checked as a product of numbers that can't overflow.
        let cells: u64 = (0..D::AXES)
            .map(|axis| u64::from(self.cells[axis].min(MAX_CELLS)))
            .fold(1, u64::saturating_mul);
        let most = u64::from(MAX_CELLS);
        if cells == 0 || cells > most || self.grid_len() > most {
            return Err(MatterError::Cells(cells));
        }
        if !(1..=MAX_MATERIALS).contains(&self.materials.len()) {
            return Err(MatterError::Materials(self.materials.len()));
        }
        for (i, material) in self.materials.iter().enumerate() {
            material
                .check()
                .map_err(|error| MatterError::Material(i, error))?;
        }
        let longest = Self::longest_time_step(&self.materials, self.cell);
        if self.time_step > longest {
            return Err(MatterError::TimeStep {
                time_step: self.time_step,
                longest,
            });
        }
        Ok(())
    }

    /// How many nodes the grid has.
    pub(crate) fn grid_len(&self) -> u64 {
        self.blocks()
            .iter()
            .map(|blocks| u64::from(*blocks))
            .product::<u64>()
            * 64
    }

    pub(crate) fn record(&self, count: u32) -> Record {
        let mut materials = [crate::material::Record::default(); MAX_MATERIALS];
        for (record, material) in materials.iter_mut().zip(&self.materials) {
            *record = material.record(self.cell);
        }
        let mut walls = [[0.0; 4]; 2];
        let mut wrap = 0;
        let mut cells = [1; 3];
        for axis in 0..D::AXES {
            cells[axis] = self.cells[axis];
            match self.walls[axis] {
                Some(pair) => {
                    for (walls, wall) in walls.iter_mut().zip(pair) {
                        walls[axis] = wall.record();
                    }
                }
                None => wrap |= 1 << axis,
            }
        }
        Record {
            lower: wide::<D>(self.lower).to_array(),
            cell: self.cell,
            blocks: self.blocks(),
            time_step: self.time_step,
            cells,
            count,
            gravity: wide::<D>(self.gravity).to_array(),
            wrap,
            walls,
            wet: self
                .materials
                .iter()
                .any(|material| matches!(material.law, Law::Liquid { .. }))
                .into(),
            pad: [0; 3],
            materials,
        }
    }
}

/// The particles at the start. Each stands for a small piece of matter.
#[derive(Clone, Debug, PartialEq)]
pub struct Start<D: Dim> {
    /// Where they are, in metres.
    pub positions: Vec<D::Vec>,
    /// How fast they move, in metres per second.
    pub velocities: Vec<D::Vec>,
    /// How much room each takes at rest, in cubic metres. In 2D, for one metre of depth.
    pub volumes: Vec<f32>,
    /// The number of the material of each.
    pub materials: Vec<u32>,
}

impl<D: Dim> Default for Start<D> {
    fn default() -> Self {
        Self {
            positions: vec![],
            velocities: vec![],
            volumes: vec![],
            materials: vec![],
        }
    }
}

/// A piece of matter to fill with particles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece<D: Dim> {
    /// The number of its material.
    pub material: u32,
    /// The corner with the lowest coordinates of a box around it.
    pub lower: D::Vec,
    /// The opposite corner.
    pub upper: D::Vec,
    /// How far the particles are apart.
    pub spacing: f32,
    /// How fast it moves.
    pub velocity: D::Vec,
    /// How irregular the particles are: 0 for a lattice, 1 for anywhere around their place in it.
    pub jitter: f32,
}

impl<D: Dim> Start<D> {
    /// How many particles there are.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Fill the part of a piece's box that is `inside` with particles. None of them is outside of
    /// the box, even if its size isn't a multiple of their spacing.
    pub fn fill(&mut self, piece: &Piece<D>, rng: &mut Rng, inside: impl Fn(D::Vec) -> bool) {
        let counts: [u32; 3] = std::array::from_fn(|axis| {
            if axis < D::AXES {
                let width = piece.upper[axis] - piece.lower[axis];
                (width / piece.spacing).round().max(0.0) as u32
            } else {
                1
            }
        });
        let volume = (0..D::AXES).fold(1.0, |volume, _| volume * piece.spacing);
        for z in 0..counts[2] {
            for y in 0..counts[1] {
                for x in 0..counts[0] {
                    let at = [x, y, z];
                    let place = D::vec(|axis| {
                        let off = 0.5 + piece.jitter * (rng.next_f32() - 0.5);
                        let place = piece.lower[axis] + (at[axis] as f32 + off) * piece.spacing;
                        // The last layer can stick out.
                        let out = (place - piece.upper[axis]).max(0.0);
                        place.min(piece.upper[axis]) - out
                    });
                    if inside(place) {
                        self.positions.push(place);
                        self.velocities.push(piece.velocity);
                        self.volumes.push(volume);
                        self.materials.push(piece.material);
                    }
                }
            }
        }
    }

    /// Whether the particles make sense in this box.
    pub(crate) fn check(&self, settings: &MatterSettings<D>, most: u32) -> Result<(), MatterError> {
        let len = self.positions.len();
        if len == 0
            || self.velocities.len() != len
            || self.volumes.len() != len
            || self.materials.len() != len
        {
            return Err(MatterError::Lengths {
                positions: len,
                velocities: self.velocities.len(),
                volumes: self.volumes.len(),
                materials: self.materials.len(),
            });
        }
        if len > most as usize {
            return Err(MatterError::Particles(len, most));
        }
        let upper = settings.upper();
        for i in 0..len {
            let place = self.positions[i];
            let fits = (0..D::AXES).all(|axis| {
                (settings.lower[axis]..=upper[axis]).contains(&place[axis])
                    && self.velocities[i][axis].is_finite()
            });
            let volume = self.volumes[i];
            if !fits
                || !(volume.is_finite() && volume > 0.0)
                || self.materials[i] as usize >= settings.materials.len()
            {
                return Err(MatterError::Particle(i));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::D3;

    use super::*;

    #[test]
    fn a_piece_keeps_its_particles_inside() {
        for spacing in [0.09, 0.1, 0.11, 0.13, 0.17, 0.3, 0.6] {
            let piece = Piece::<D3> {
                material: 0,
                lower: [-0.5, 0.0, 2.0].into(),
                upper: [0.5, 0.4, 2.7].into(),
                spacing,
                velocity: [0.0; 3].into(),
                jitter: 1.0,
            };
            let mut start = Start::default();
            start.fill(&piece, &mut Rng::new(1, 0), |_| true);
            assert!(!start.is_empty());
            for place in &start.positions {
                let fits = place.cmpge(piece.lower).all() && place.cmple(piece.upper).all();
                assert!(fits, "{place} with {spacing}");
            }
        }
    }
}
