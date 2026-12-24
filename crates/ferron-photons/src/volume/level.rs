//! Surfaces that numbers on a grid describe, such as that of a liquid made of particles.
//!
//! Between the nodes, the numbers change evenly along each axis, so along a ray they follow a
//! polynomial of the third degree in each cell. A ray meets the first place where it is zero, so it
//! misses nothing, however thin (Parker et al. 1998). The normal comes from differences between
//! nodes on both sides, blended in between, so it has no edges where cells meet (Levoy 1988).
//!
//! [`Level::cross`] is the `f64` version. The shader has the same functions in `f32`, and a test
//! compares them.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError};
use glam::{DVec3, Vec3};

use super::shape::{Crossing, Shape};

/// Most nodes along each side of a [`Level`].
pub const MOST_NODES: u32 = 512;
/// Cells along each side of a block that rays can skip.
const BLOCK: u32 = 8;
/// Words for each block: whether the surface goes through it, and a bit for each of its cells.
const BLOCK_WORDS: u32 = 1 + BLOCK * BLOCK * BLOCK / 32;
/// Rounding puts the start of a ray that leaves the surface on either side of it. Up to this part
/// of a cell, it counts as being on the right one.
const TOUCH: f64 = 0.02;
/// Least cosine between a ray and the normal. The blended normal can point away from a ray that just
/// touches the surface.
const GRAZING: f64 = 1e-3;

/// The part of a block where the numbers on a grid are below zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    /// Half the size of the block. The outermost nodes are on its sides.
    pub half: Vec3,
    /// Nodes along x, y and z, from 2 to [`MOST_NODES`].
    pub nodes: [u32; 3],
}

/// What [`Tracer::set_levels`](super::Tracer::set_levels) reads for a [`Level`]. All buffers go
/// through the nodes along x first, then along y and z, and need [`wgpu::BufferUsages::COPY_SRC`].
#[derive(Debug, Clone, Copy)]
pub struct LevelBuffers<'a> {
    /// An `f32` for each node: about how far it is outside of the surface in metres, or below zero
    /// inside.
    pub distances: &'a wgpu::Buffer,
    /// For [`Matter::Painted`](super::scene::Matter::Painted), a `u32` for each node: the square
    /// roots of red, green and blue, linear Rec. 709, in 8 bits each with red in the lowest ones.
    /// The highest 8 bits say how much this node counts: usually 255, or 0 if it has no colour.
    pub colours: Option<&'a wgpu::Buffer>,
    /// For [`Guides`](super::Guides), how fast what is at each node moves in metres per second: x,
    /// y, z and 0 as numbers of 16 bits in two `u32`. The number is the time in seconds since the
    /// picture before. Without this, everything moves along with the block.
    pub velocities: Option<(&'a wgpu::Buffer, f32)>,
}

impl Level {
    fn count(self) -> u32 {
        self.nodes.iter().product()
    }

    fn blocks(self) -> [u32; 3] {
        self.nodes.map(|nodes| (nodes - 1).div_ceil(BLOCK))
    }

    /// Words of the blocks, in front of the distances.
    fn header(self) -> u32 {
        self.blocks().iter().product::<u32>() * BLOCK_WORDS
    }

    /// Nodes for each metre.
    fn scale(self) -> DVec3 {
        let cells = self.nodes.map(|nodes| f64::from(nodes - 1));
        0.5 * DVec3::from_array(cells) / self.half.as_dvec3()
    }

    /// The numbers at the corners of a cell, along x first.
    fn corners(self, distances: &[f32], cell: [u32; 3]) -> [f64; 8] {
        let [across, up, _] = self.nodes;
        std::array::from_fn(|corner| {
            let [x, y, z] = [0, 1, 2].map(|axis| cell[axis] + (corner >> axis & 1) as u32);
            f64::from(distances[(x + across * (y + up * z)) as usize])
        })
    }

    /// The number at a place that is given in nodes.
    fn at_node(self, distances: &[f32], at: DVec3) -> f64 {
        let last = DVec3::from_array(self.nodes.map(|nodes| f64::from(nodes - 1)));
        let at = at.clamp(DVec3::ZERO, last);
        let cell = [0, 1, 2].map(|axis| (at[axis] as u32).min(self.nodes[axis] - 2));
        let part = at - DVec3::from_array(cell.map(f64::from));
        along_ray(&self.corners(distances, cell), part, DVec3::ZERO)[0]
    }

    /// The direction in which the numbers grow fastest, at a place that is given in nodes.
    fn normal(self, distances: &[f32], at: DVec3) -> DVec3 {
        let last = DVec3::from_array(self.nodes.map(|nodes| f64::from(nodes - 1)));
        let slope = [DVec3::X, DVec3::Y, DVec3::Z].map(|step| {
            let [low, high] = [at - step, at + step].map(|at| at.clamp(DVec3::ZERO, last));
            let apart = (high - low).dot(step);
            (self.at_node(distances, high) - self.at_node(distances, low)) / apart
        });
        (DVec3::from_array(slope) * self.scale()).normalize_or(DVec3::Y)
    }

    /// The number at a place, counted from the middle of the block. Outside of the block, it is the
    /// one on the side of the block.
    ///
    /// # Panics
    ///
    /// If there are fewer distances than nodes, here and in [`Level::cross`].
    pub fn value(self, distances: &[f32], place: DVec3) -> f64 {
        self.at_node(distances, (place + self.half.as_dvec3()) * self.scale())
    }

    /// First place where a ray leaves the matter, for a ray that starts `inside` it, or enters it,
    /// for one that doesn't. `along` is a unit vector.
    pub fn cross(
        self,
        distances: &[f32],
        from: DVec3,
        along: DVec3,
        inside: bool,
    ) -> Option<Crossing> {
        let half = self.half.as_dvec3();
        let scale = self.scale();
        let touch = TOUCH / scale.max_element();
        let block = Shape::block(self.half);
        // From a little behind the start, which can be on a side of the block.
        let begin = if inside {
            None
        } else {
            block.cross(from - touch * along, along, false)
        };
        if !inside && begin.is_none() && !from.abs().cmple(half).all() {
            return None;
        }
        let mut at = begin.map_or(0.0, |begin| (begin.at - touch).max(0.0));
        let end = block.cross(from + at * along, along, true)?;
        let end_at = at + end.at;
        if !inside && end.at < touch {
            // It leaves the block, or cuts off an edge.
            return None;
        }

        let start = (from + half) * scale;
        let way = along * scale;
        // Above zero on the side of the surface where the ray is.
        let own = if inside { -1.0 } else { 1.0 };
        let first = own * self.at_node(distances, start + at * way);
        if first < -touch
            && let Some(Crossing { normal, .. }) = begin
        {
            return Some(Crossing { at, normal });
        }
        let mut clear = first > touch;
        let mut cell = [0, 1, 2].map(|axis| {
            let place = (start[axis] + at * way[axis]).floor().max(0.0);
            (place as u32).min(self.nodes[axis] - 2)
        });
        loop {
            let ends = [0, 1, 2].map(|axis| {
                let side = f64::from(cell[axis]) + f64::from(u8::from(way[axis] > 0.0));
                if way[axis] == 0.0 {
                    f64::INFINITY
                } else {
                    (side - start[axis]) / way[axis]
                }
            });
            let axis = (0..3).min_by(|a, b| ends[*a].total_cmp(&ends[*b]))?;
            let to = ends[axis].clamp(at, end_at);
            let corners = self.corners(distances, cell).map(|value| own * value);
            let within = start + at * way - DVec3::from_array(cell.map(f64::from));
            let change = along_ray(&corners, within, way * (to - at));
            if let Some(part) = first_below(change, touch, &mut clear) {
                let at = at + part * (to - at);
                let normal = self.normal(distances, start + at * way);
                return Some(Crossing {
                    at,
                    normal: facing(normal, along, -own),
                });
            }
            at = to;
            let next = if way[axis] > 0.0 {
                cell[axis] + 1
            } else {
                cell[axis].wrapping_sub(1)
            };
            if at >= end_at || next > self.nodes[axis] - 2 {
                break;
            }
            cell[axis] = next;
        }
        inside.then_some(Crossing {
            at: end_at,
            normal: end.normal,
        })
    }
}

/// The normal, turned a little if it doesn't point along a ray that leaves (`side` 1), or against one
/// that enters (-1).
fn facing(normal: DVec3, along: DVec3, side: f64) -> DVec3 {
    let short = GRAZING - side * normal.dot(along);
    if short > 0.0 {
        (normal + side * short * along).normalize()
    } else {
        normal
    }
}

/// The number between the corners of a cell along a ray, as `a + b t + c t² + d t³`. The ray starts
/// at `from`, in parts of the cell, and has gone `way` at `t = 1`.
fn along_ray(corners: &[f64; 8], from: DVec3, way: DVec3) -> [f64; 4] {
    let [v0, vx, vy, vxy, vz, vxz, vyz, vxyz] = *corners;
    // The factors of 1, x, y, z, xy, yz, xz and xyz.
    let [x, y, z] = [vx - v0, vy - v0, vz - v0];
    let [xy, yz, xz] = [vxy - vx - vy + v0, vyz - vy - vz + v0, vxz - vx - vz + v0];
    let xyz = vxyz - vxy - vyz - vxz + vx + vy + vz - v0;
    let (a, b) = (from, way);
    [
        v0 + x * a.x
            + y * a.y
            + z * a.z
            + xy * a.x * a.y
            + yz * a.y * a.z
            + xz * a.x * a.z
            + xyz * a.x * a.y * a.z,
        x * b.x
            + y * b.y
            + z * b.z
            + xy * (a.x * b.y + a.y * b.x)
            + yz * (a.y * b.z + a.z * b.y)
            + xz * (a.x * b.z + a.z * b.x)
            + xyz * (a.x * a.y * b.z + a.x * a.z * b.y + a.y * a.z * b.x),
        xy * b.x * b.y
            + yz * b.y * b.z
            + xz * b.x * b.z
            + xyz * (a.x * b.y * b.z + a.y * b.x * b.z + a.z * b.x * b.y),
        xyz * b.x * b.y * b.z,
    ]
}

/// The first `t` from 0 to 1 where the polynomial falls below zero. Until it has been above `touch`
/// once, which `clear` says, it has to fall below `-touch`.
fn first_below([a, b, c, d]: [f64; 4], touch: f64, clear: &mut bool) -> Option<f64> {
    let value = |t: f64| a + t * (b + t * (c + t * d));
    // Between the places where it turns, it only rises or only falls.
    let square = c * c - 3.0 * d * b;
    let q = -(c + square.max(0.0).sqrt().copysign(c));
    let turns = if square > 0.0 {
        [q / (3.0 * d), b / q]
    } else {
        [f64::NAN; 2]
    };
    let mut stops = turns.map(|t| if t > 0.0 && t < 1.0 { t } else { 1.0 });
    stops.sort_by(f64::total_cmp);
    let mut low = 0.0;
    for stop in [0.0, stops[0], stops[1], 1.0] {
        let there = value(stop);
        let bound = if *clear { 0.0 } else { -touch };
        if there < bound {
            let mut high = stop;
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if value(middle) < bound {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            return Some(high);
        }
        *clear |= there > touch;
        low = stop;
    }
    None
}

/// Where the numbers of a level are in the buffer that the shaders read, in words.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Place {
    /// The blocks, with the distances behind them.
    pub(super) first: u32,
    /// Nodes along each side in 10 bits each, or 0 for a level without numbers.
    pub(super) nodes: u32,
    /// 0 if there are none.
    pub(super) colours: u32,
    pub(super) velocities: u32,
}

/// `struct Level` in `shaders/volume_levels.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    nodes: [u32; 3],
    first: u32,
}

/// The numbers of all levels in one buffer, with what helps rays to skip empty cells.
pub(super) struct Levels {
    pipeline: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    numbers: wgpu::Buffer,
    /// What to copy from the caller's buffers: from where, to which word, and how many.
    copies: Vec<(wgpu::Buffer, u32, u32)>,
    rows: Vec<(Row, [u32; 3])>,
    changed: bool,
}

impl Levels {
    pub(super) fn new(gpu: &GpuContext) -> Self {
        let source = include_str!("../shaders/volume_levels.wgsl");
        Self {
            pipeline: gpu.compute_pipeline(source, "mark_cells"),
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("volume-level"),
                size: size_of::<Row>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            numbers: gpu.storage_buffer("volume-no-levels", 1),
            copies: vec![],
            rows: vec![],
            changed: false,
        }
    }

    /// What the shaders read.
    pub(super) fn numbers(&self) -> &wgpu::Buffer {
        &self.numbers
    }

    /// Forget the caller's buffers.
    pub(super) fn clear(&mut self) {
        self.copies.clear();
        self.rows.clear();
        self.changed = false;
    }

    /// Make room for what is in these buffers, and say where it will be.
    pub(super) fn place(
        &mut self,
        gpu: &GpuContext,
        levels: &[(Level, LevelBuffers<'_>)],
    ) -> Result<Vec<Place>, GpuError> {
        let mut words = 0_u64;
        for (level, buffers) in levels {
            let count = u64::from(level.count());
            let colours = u64::from(buffers.colours.is_some());
            let velocities = 2 * u64::from(buffers.velocities.is_some());
            words += u64::from(level.header()) + count * (1 + colours + velocities);
        }
        let defaults = wgpu::Limits::default();
        gpu.require_limits(&wgpu::Limits {
            max_storage_buffer_binding_size: defaults
                .max_storage_buffer_binding_size
                .max(4 * words),
            max_buffer_size: defaults.max_buffer_size.max(4 * words),
            ..defaults
        })?;
        if self.numbers.size() < 4 * words {
            // The limits of a device count in `u32`.
            let words = u32::try_from(words).unwrap_or(u32::MAX);
            self.numbers = gpu.storage_buffer("volume-levels", words);
        }
        self.clear();
        self.changed = true;
        let mut free = 0;
        let places = levels.iter().map(|(level, buffers)| {
            let first = free;
            free += level.header();
            let mut copy = |buffer: &wgpu::Buffer, words: u32| {
                let to = free;
                self.copies.push((buffer.clone(), to, words));
                free += words;
                to
            };
            let count = level.count();
            copy(buffers.distances, count);
            let colours = buffers.colours.map_or(0, |buffer| copy(buffer, count));
            let velocities = buffers
                .velocities
                .map_or(0, |(buffer, _)| copy(buffer, 2 * count));
            let row = Row {
                nodes: level.nodes,
                first,
            };
            self.rows.push((row, level.blocks()));
            let [x, y, z] = level.nodes;
            Place {
                first,
                nodes: x | y << 10 | z << 20,
                colours,
                velocities,
            }
        });
        Ok(places.collect())
    }

    /// Copy the numbers, once after each [`Levels::place`], and mark the cells with a surface.
    pub(super) fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if !std::mem::take(&mut self.changed) {
            return;
        }
        for (from, to, words) in &self.copies {
            let size = (4 * u64::from(*words)).min(from.size());
            encoder.copy_buffer_to_buffer(from, 0, &self.numbers, 4 * u64::from(*to), size);
        }
        let group = gpu.bind_group(&self.pipeline, &[(0, &self.settings), (1, &self.numbers)]);
        for (row, [x, y, z]) in &self.rows {
            gpu.record_write(encoder, &self.settings, &[*row]);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("volume-levels"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(*x, *y, *z);
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::Rng;

    use super::*;

    const LEVEL: Level = Level {
        half: Vec3::new(1.0, 0.8, 1.1),
        nodes: [41, 33, 45],
    };

    fn numbers(of: impl Fn(DVec3) -> f64) -> Vec<f32> {
        let [across, up, deep] = LEVEL.nodes;
        let mut numbers = vec![];
        for z in 0..deep {
            for y in 0..up {
                for x in 0..across {
                    let node = DVec3::new(x.into(), y.into(), z.into());
                    numbers.push(of(node / LEVEL.scale() - LEVEL.half.as_dvec3()) as f32);
                }
            }
        }
        numbers
    }

    /// Any direction or place in a cube.
    fn any(rng: &mut Rng) -> DVec3 {
        DVec3::from_array([0; 3].map(|_| 2.0 * f64::from(rng.next_f32()) - 1.0))
    }

    /// A ball on a grid is met where the ball is, with its normal.
    #[test]
    fn a_ball_is_met_where_it_is() {
        const RADIUS: f64 = 0.6;
        let distances = numbers(|place| place.length() - RADIUS);
        let ball = Shape::Ball(RADIUS as f32);
        let mut rng = Rng::new(3, 1);
        let (mut met, mut far, mut turned) = (0, 0.0_f64, 0.0_f64);
        for _ in 0..4000 {
            let from = 2.5 * any(&mut rng).normalize();
            let along = (0.55 * any(&mut rng) - from).normalize();
            // Rays that only graze the ball can miss it.
            let nearest = (from - from.dot(along) * along).length();
            if nearest > 0.9 * RADIUS {
                continue;
            }
            let mut place = from;
            for inside in [false, true] {
                let wanted = ball.cross(place, along, inside).expect("meets the ball");
                let found = LEVEL.cross(&distances, place, along, inside);
                let found = found.expect("meets the level");
                met += 1;
                far = far.max((found.at - wanted.at).abs());
                turned = turned.max(found.normal.angle_between(wanted.normal));
                assert_eq!(found.normal.dot(along) > 0.0, inside);
                place += found.at * along;
            }
            assert!(LEVEL.cross(&distances, place, along, false).is_none());
        }
        println!(
            "{met} crossings, off by up to {far:.5} m and {:.3}°",
            turned.to_degrees()
        );
        assert!(met > 5000 && far < 0.003 && turned < 0.02);
    }

    /// Water that fills the block to a height has the sides and the floor of the block.
    #[test]
    fn the_block_cuts_the_matter_off() {
        let distances = numbers(|place| place.y - 0.123);
        let down = |x: f64, inside, y: f64| {
            LEVEL.cross(&distances, DVec3::new(x, y, 0.2), DVec3::NEG_Y, inside)
        };
        let top = down(0.3, false, 2.0).expect("meets the water");
        assert!((top.at - 1.877).abs() < 1e-6 && top.normal.y > 0.999_999);
        let floor = down(0.3, true, 0.123).expect("leaves through the floor");
        assert!((floor.at - 0.923).abs() < 1e-6 && floor.normal == DVec3::NEG_Y);
        assert!(down(1.2, false, 2.0).is_none());
        let from = DVec3::new(-3.0, -0.5, 0.0);
        let side = LEVEL.cross(&distances, from, DVec3::X, false);
        let side = side.expect("meets the side");
        assert!((side.at - 2.0).abs() < 1e-6 && side.normal == DVec3::NEG_X);
        let above = LEVEL.cross(&distances, from + DVec3::Y, DVec3::X, false);
        assert!(above.is_none(), "{above:?}");
    }

    /// Walking from surface to surface agrees with the numbers in between, however wild they are.
    #[test]
    fn crossings_agree_with_the_numbers() {
        let mut rng = Rng::new(5, 2);
        let waves: Vec<(DVec3, f64)> = (0..6)
            .map(|_| (9.0 * any(&mut rng), 6.0 * f64::from(rng.next_f32())))
            .collect();
        let distances = numbers(|place| {
            let sum: f64 = waves
                .iter()
                .map(|(k, phase)| libm::sin(k.dot(place) + phase))
                .sum();
            0.05 * sum
        });
        let half = LEVEL.half.as_dvec3();
        let (mut met, mut wrong) = (0, 0);
        for _ in 0..3000 {
            let from = any(&mut rng) * half;
            let along = any(&mut rng).normalize();
            let mut inside = LEVEL.value(&distances, from) < 0.0;
            let mut place = from;
            for _ in 0..40 {
                let Some(hit) = LEVEL.cross(&distances, place, along, inside) else {
                    assert!(!inside, "no way out from {place}");
                    break;
                };
                met += 1;
                let middle = LEVEL.value(&distances, place + 0.5 * hit.at * along);
                // Less than what counts as touching.
                wrong += u32::from((middle < 0.0) != inside && middle.abs() > 0.002);
                assert_eq!(hit.normal.dot(along) > 0.0, inside);
                place += hit.at * along;
                inside = !inside;
            }
            assert!(!inside, "stays inside");
        }
        println!("{met} crossings");
        assert!(met > 5000 && wrong == 0, "{wrong} of {met}");
    }
}
