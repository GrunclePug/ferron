//! Diffraction at the opening of the camera: small bright lights become stars.
//!
//! Light that goes through an opening spreads, by the more the smaller the opening is. Far behind it, or
//! behind a lens in its focus, the field is the Fourier transform of the opening (Fraunhofer). An opening
//! with straight blades makes two spikes for each blade, at right angles to it, so those of an even number
//! fall together in pairs. A round one makes the rings of Airy (1835).
//!
//! The simple way would be to bend each path from the eye by a random angle. Almost all of these see
//! nothing bright, and the few that hit the Sun make a dot each. Here a pass keeps the light of each pixel
//! at its four wavelengths, and a second shader gathers it: each pixel looks at some others, chosen by how
//! bright they are or by how much of their light comes here, and weighs both ways together (Veach and
//! Guibas 1995). It adds the difference to its own light, times the part that comes over. So an even
//! picture stays as it is without any noise, and all light that spreads is taken from where it was.
//!
//! The light of a pixel counts as if it came from anywhere in that pixel, so stars are as sharp as the
//! picture, and no sharper. Where many fringes of the pattern lie within a pixel, their mean stands for them.
//! What isn't in the picture sends nothing into it: light from outside counts as if it were as strong as in
//! the pixel that asks for it.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, RANDOM};
use glam::{DVec2, Vec3, dvec2};
use std::f64::consts::{PI, TAU};

/// Numbers that one path of the shader adds up, and most groups along a side of a dispatch: `BLOCK` and
/// `GROUPS` there.
const BLOCK: u32 = 64;
const GROUPS: u32 = 1024;

/// Most blades of an opening.
pub const MOST_BLADES: u32 = 12;

/// The opening that light goes through in a camera.
///
/// It only makes light spread. Everything is still in focus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opening {
    /// Diameter of the circle through its corners in metres, or its own if it is round. A phone has about
    /// 0.002, an eye in the sun too, and a camera with its lens closed down about 0.003.
    pub width: f32,
    /// Number of straight blades around it, at most [`MOST_BLADES`]. Fewer than 3 make it round.
    pub blades: u32,
    /// Angle of its first corner in radians, from the right of the picture towards the upper edge.
    pub turn: f32,
}

impl Default for Opening {
    fn default() -> Self {
        Self {
            width: 0.002,
            blades: 6,
            turn: 0.0,
        }
    }
}

/// An opening whose circle has a radius of one.
#[derive(Debug, Clone, Copy)]
struct Outline {
    blades: u32,
    turn: f64,
    /// Length of a blade, and its distance from the middle.
    long: f64,
    far: f64,
    area: f64,
}

impl Outline {
    fn normal(&self, blade: u32) -> DVec2 {
        let angle = self.turn + f64::from(2 * blade + 1) * PI / f64::from(self.blades);
        dvec2(libm::cos(angle), libm::sin(angle))
    }

    /// Part of the light that goes farther than this in the plane of [`Outline::power`]. So far away, only
    /// the length of the edge counts.
    fn beyond(&self, far: f64) -> f64 {
        let around = if self.blades == 0 {
            TAU
        } else {
            f64::from(self.blades) * self.long
        };
        around / (PI * self.area * far)
    }

    /// Part of the light for each unit of the plane in which the pattern of all wavelengths is the same.
    fn power(&self, at: DVec2) -> f64 {
        let square = at.length_squared();
        if square < 1e-12 {
            return self.area / (TAU * TAU);
        }
        if self.blades == 0 {
            let far = square.sqrt();
            let part = libm::j1(far) / far;
            return part * part / PI;
        }
        // The integral over the area becomes one along the edge (Gauss), and each blade has a formula.
        let (mut re, mut im) = (0.0, 0.0);
        for blade in 0..self.blades {
            let normal = self.normal(blade);
            let across = normal.dot(at);
            let along = 0.5 * self.long * normal.perp().dot(at);
            let part = if along.abs() < 1e-6 {
                across
            } else {
                across * libm::sin(along) / along
            };
            re += part * libm::sin(self.far * across);
            im += part * libm::cos(self.far * across);
        }
        let field = self.long / square;
        field * field * (re * re + im * im) / (TAU * TAU * self.area)
    }
}

impl Opening {
    fn outline(&self) -> Outline {
        if self.blades < 3 {
            return Outline {
                blades: 0,
                turn: 0.0,
                long: 0.0,
                far: 0.0,
                area: PI,
            };
        }
        let blades = self.blades.min(MOST_BLADES);
        let half = PI / f64::from(blades);
        let (long, far) = (2.0 * libm::sin(half), libm::cos(half));
        Outline {
            blades,
            turn: self.turn.into(),
            long,
            far,
            area: 0.5 * f64::from(blades) * long * far,
        }
    }

    /// How fast the phase changes from the middle to a corner with the direction, in radians.
    pub(super) fn waves(&self, nanometres: f64) -> f64 {
        PI * f64::from(self.width.max(1e-6)) / (nanometres * 1e-9)
    }

    /// Whether light gets through at a place, if the circle through the corners has a radius of one.
    pub(super) fn holds(&self, place: DVec2) -> bool {
        let outline = self.outline();
        if outline.blades == 0 {
            return place.length_squared() < 1.0;
        }
        (0..outline.blades).all(|blade| outline.normal(blade).dot(place) < outline.far)
    }

    /// How much light of a wavelength goes in another direction. `apart` is the difference between both
    /// directions of unit length, along the right and the upper edge of the picture. Over all of those
    /// differences, this adds up to one.
    pub fn strength(&self, nanometres: f64, apart: DVec2) -> f64 {
        let waves = self.waves(nanometres);
        waves * waves * self.outline().power(waves * apart)
    }

    /// Angle from the middle of a small lamp to the first dark ring, for green light and a round opening.
    /// Everything in the picture is blurred by about this much.
    pub fn blur(&self) -> f32 {
        1.2197 * 550e-9 / self.width.max(1e-6)
    }

    /// Part of the light of a wavelength that goes farther away than a small angle. This is for angles
    /// many times as large as the wavelength over the width.
    pub fn beyond(&self, nanometres: f64, angle: f64) -> f64 {
        self.outline().beyond(self.waves(nanometres) * angle)
    }

    /// Spikes of a star.
    pub fn spikes(&self) -> u32 {
        match self.outline().blades {
            blades if blades % 2 == 1 => 2 * blades,
            blades => blades,
        }
    }
}

/// `struct Opening` in `shaders/volume_opening.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    to_x: [f32; 4],
    to_y: [f32; 4],
    to_z: [f32; 4],
    waves: [f32; 4],
    edge: [f32; 2],
    size: [u32; 2],
    blades: u32,
    long: f32,
    far: f32,
    area: f32,
    seed: u32,
    pass_number: u32,
    pad: [u32; 2],
    normals: [[f32; 4]; MOST_BLADES as usize],
}

// The layout must match the WGSL struct byte for byte.
const _: () = {
    assert!(size_of::<Row>() == 112 + 16 * MOST_BLADES as usize);
    assert!(std::mem::offset_of!(Row, normals) == 112);
};

impl Row {
    fn new(opening: &Opening, pass: &Pass) -> Self {
        let outline = opening.outline();
        Self {
            to_x: pass.to_xyz[0],
            to_y: pass.to_xyz[1],
            to_z: pass.to_xyz[2],
            waves: pass.lengths.map(|length| opening.waves(length) as f32),
            edge: pass.edges.map(Vec3::length),
            size: pass.size,
            blades: outline.blades,
            long: outline.long as f32,
            far: outline.far as f32,
            area: outline.area as f32,
            seed: pass.seed,
            pass_number: pass.number,
            pad: [0; 2],
            normals: std::array::from_fn(|blade| {
                if (blade as u32) < outline.blades {
                    let normal = outline.normal(blade as u32).as_vec2();
                    [normal.x, normal.y, 0.0, 0.0]
                } else {
                    [0.0; 4]
                }
            }),
        }
    }
}

/// What a pass knows about its light.
pub(in super::super) struct Pass {
    pub(in super::super) size: [u32; 2],
    /// To the right and to the upper edge of the picture.
    pub(in super::super) edges: [Vec3; 2],
    pub(in super::super) lengths: [f64; 4],
    pub(in super::super) to_xyz: [[f32; 4]; 3],
    pub(in super::super) seed: u32,
    pub(in super::super) number: u32,
}

/// Lets the light of a pass go through an opening.
pub(in super::super) struct Spread {
    /// Four levels of sums, and then the light.
    kernels: [wgpu::ComputePipeline; 5],
    settings: wgpu::Buffer,
    /// The sums, and how many fit.
    sums: (wgpu::Buffer, u32),
}

impl Spread {
    pub(in super::super) fn new(gpu: &GpuContext) -> Self {
        let source = [RANDOM, include_str!("../../shaders/volume_opening.wgsl")].concat();
        let kernel = |entry| gpu.compute_pipeline(&source, entry);
        Self {
            kernels: [
                kernel("sum_pixels"),
                kernel("sum_second"),
                kernel("sum_third"),
                kernel("sum_fourth"),
                kernel("spread"),
            ],
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("volume-opening"),
                size: size_of::<Row>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sums: (gpu.storage_buffer("volume-opening-sums", 1), 1),
        }
    }

    /// Spread the light that the paths of a pass have left behind the film, and add the difference to it.
    pub(in super::super) fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        opening: &Opening,
        pass: &Pass,
        film: &wgpu::Buffer,
    ) {
        let [width, height] = pass.size;
        // Of the four levels, and all together.
        let mut counts = [width.div_ceil(8) * height.div_ceil(8) * BLOCK; 4];
        for level in 1..4 {
            counts[level] = counts[level - 1].div_ceil(BLOCK);
        }
        let count = counts.iter().sum();
        if count > self.sums.1 {
            self.sums = (gpu.storage_buffer("volume-opening-sums", count), count);
        }
        let row = Row::new(opening, pass);
        gpu.record_write(encoder, &self.settings, &[row]);
        let [pixels, second, third, fourth] = counts.map(|count| count.div_ceil(64 * BLOCK));
        let groups = [
            [pixels.min(GROUPS), pixels.div_ceil(GROUPS)],
            [second, 1],
            [third, 1],
            [fourth, 1],
            [width.div_ceil(8), height.div_ceil(8)],
        ];
        for (at, (kernel, [x, y])) in self.kernels.iter().zip(groups).enumerate() {
            let all = [(0, &self.settings), (1, &self.sums.0), (2, film)];
            // Sums of sums don't need the light.
            let bound = if (1..4).contains(&at) {
                &all[..2]
            } else {
                &all[..]
            };
            let group = gpu.bind_group(kernel, bound);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("volume-opening"),
                timestamp_writes: None,
            });
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENGTHS: [f64; 4] = [450.0, 520.0, 580.0, 650.0];

    fn openings() -> [Opening; 5] {
        [0, 3, 5, 6, 9].map(|blades| Opening {
            width: 1e-3,
            blades,
            turn: 0.3,
        })
    }

    /// Part of the light within a circle, by rings.
    fn within(outline: &Outline, radius: f64) -> f64 {
        let (rings, turns) = ((radius * 20.0) as u32, 720);
        let step = radius / f64::from(rings);
        let mut sum = 0.0;
        for ring in 0..rings {
            let far = (f64::from(ring) + 0.5) * step;
            for turn in 0..turns {
                let angle = TAU * f64::from(turn) / f64::from(turns);
                sum += far * outline.power(far * dvec2(libm::cos(angle), libm::sin(angle)));
            }
        }
        sum * step * TAU / f64::from(turns)
    }

    #[test]
    fn a_round_opening_makes_the_rings_of_airy() {
        let round = Opening {
            blades: 0,
            ..Opening::default()
        };
        // In wavelengths over the width: the zeros, and the light within them (Born and Wolf, section
        // 8.5.2).
        let middle = round.strength(550.0, DVec2::ZERO);
        let unit = 550e-9 / f64::from(round.width);
        for (place, inside) in [(1.2197, 0.838), (2.2331, 0.910), (3.2383, 0.938)] {
            let dark = round.strength(550.0, dvec2(0.0, place * unit)) / middle;
            let found = within(&round.outline(), place * PI);
            println!(
                "ring {place}: {dark:.1e} of the middle, {found:.4} of the light within {inside}"
            );
            assert!(dark < 1e-8);
            assert!((found - inside).abs() < 1e-3);
        }
        // The brightest place of the first ring.
        let ring = round.strength(550.0, dvec2(1.635 * unit, 0.0)) / middle;
        println!("first ring: {ring:.5} of the middle, should be 0.0175");
        assert!((ring - 0.0175).abs() < 1e-4);
    }

    #[test]
    fn the_formula_is_the_transform_of_the_opening() {
        // Add up the waves from many small squares.
        const SIDE: i32 = 500;
        let mut worst: f64 = 0.0;
        for opening in openings() {
            let outline = opening.outline();
            let inside = |at: DVec2| {
                if outline.blades == 0 {
                    return at.length() < 1.0;
                }
                (0..outline.blades).all(|blade| outline.normal(blade).dot(at) < outline.far)
            };
            let cell = 1.0 / f64::from(SIDE);
            let cells = (-SIDE..SIDE).flat_map(|y| (-SIDE..SIDE).map(move |x| (x, y)));
            let cells: Vec<DVec2> = cells
                .map(|(x, y)| cell * dvec2(f64::from(x) + 0.5, f64::from(y) + 0.5))
                .filter(|at| inside(*at))
                .collect();
            for at in [
                dvec2(0.0, 0.0),
                dvec2(0.7, 0.2),
                dvec2(3.0, -2.0),
                dvec2(-9.0, 4.0),
            ] {
                let (mut re, mut im) = (0.0, 0.0);
                for place in &cells {
                    re += libm::cos(at.dot(*place));
                    im -= libm::sin(at.dot(*place));
                }
                let square = cell * cell;
                let right = square * square * (re * re + im * im) / (TAU * TAU * outline.area);
                worst = worst.max((outline.power(at) - right).abs() / outline.power(DVec2::ZERO));
            }
        }
        println!("formula and sum differ by {worst:.1e} of the middle at most");
        assert!(worst < 3e-3);
    }

    #[test]
    fn all_light_goes_somewhere() {
        for opening in openings() {
            let outline = opening.outline();
            let found = within(&outline, 80.0) + outline.beyond(80.0);
            println!("{} blades: {found:.5} of the light", outline.blades);
            assert!((found - 1.0).abs() < 5e-4);
        }
    }

    #[test]
    fn blades_make_spikes() {
        for (blades, spikes) in [(3, 6), (4, 4), (5, 10), (6, 6), (7, 14), (8, 8), (9, 18)] {
            let opening = Opening {
                blades,
                ..Opening::default()
            };
            let outline = opening.outline();
            // Light in each direction, a good way out.
            let turns = 720;
            let bright: Vec<f64> = (0..turns)
                .map(|turn| {
                    let angle = TAU * f64::from(turn) / f64::from(turns);
                    let way = dvec2(libm::cos(angle), libm::sin(angle));
                    let steps = (0..600).map(|step| 60.0 + 0.1 * f64::from(step));
                    steps.map(|far| outline.power(far * way)).sum()
                })
                .collect();
            let mean = bright.iter().sum::<f64>() / f64::from(turns);
            let count = (0..turns as usize)
                .filter(|at| {
                    let near = |by: usize| bright[(at + by) % turns as usize];
                    let around = (1..=6).flat_map(|by| [near(by), near(turns as usize - by)]);
                    bright[*at] > 3.0 * mean && around.fold(0.0, f64::max) <= bright[*at]
                })
                .count();
            println!("{blades} blades: {count} spikes");
            assert_eq!(count, spikes);
            assert_eq!(opening.spikes(), spikes as u32);
        }
    }

    #[test]
    fn the_shader_has_the_same_pattern() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        // How it goes in each direction, and how likely the shader goes there.
        let entry = "@group(0) @binding(20) var<storage, read> places: array<vec4<f32>>;\n\
            @group(0) @binding(21) var<storage, read_write> found: array<array<vec4<f32>, 2>>;\n\
            @compute @workgroup_size(64)\n\
            fn check(@builtin(global_invocation_id) id: vec3<u32>) {\n    \
            let place = places[id.x];\n    \
            random_key = vec2(1u, id.x);\n    \
            let away = go_near();\n    \
            found[id.x][0] = pattern(place.xy);\n    \
            found[id.x][1] = pattern(away) / chance_near(away);\n}\n";
        let source = [
            RANDOM,
            include_str!("../../shaders/volume_opening.wgsl"),
            entry,
        ]
        .concat();
        let pipeline = gpu.compute_pipeline(&source, "check");
        const COUNT: u32 = 1 << 18;
        // Closer together near the middle, up to half a radian away.
        let places: Vec<[f32; 4]> = (0..COUNT)
            .map(|at| {
                let far = 0.5 * libm::pow(f64::from(at) / f64::from(COUNT), 6.0);
                let angle = 2.4 * f64::from(at);
                [
                    (far * libm::cos(angle)) as f32,
                    (far * libm::sin(angle)) as f32,
                    0.0,
                    0.0,
                ]
            })
            .collect();
        let inputs = gpu.storage_buffer("check-places", 4 * COUNT);
        gpu.queue
            .write_buffer(&inputs, 0, bytemuck::cast_slice(&places));
        let outputs = gpu.storage_buffer("check-found", 8 * COUNT);
        let spread = Spread::new(&gpu);
        // With pixels much smaller than the fringes, and with pixels that hold many of them.
        for (opening, side) in openings()
            .map(|opening| (opening, 1 << 20))
            .into_iter()
            .chain(openings().map(|opening| (opening, 256)))
        {
            let pass = Pass {
                size: [side; 2],
                edges: [Vec3::X, Vec3::Y],
                lengths: LENGTHS,
                to_xyz: [[1.0; 4]; 3],
                seed: 0,
                number: 0,
            };
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            gpu.record_write(&mut encoder, &spread.settings, &[Row::new(&opening, &pass)]);
            let bound = [(0, &spread.settings), (20, &inputs), (21, &outputs)];
            let group = gpu.bind_group(&pipeline, &bound);
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(COUNT / 64, 1, 1);
            drop(pass);
            gpu.queue.submit(Some(encoder.finish()));
            let found: Vec<[[f32; 4]; 2]> =
                ferron_gpu::read_buffer(&gpu, &outputs, COUNT as usize).expect("reads it");
            // Far out, the phase of an f32 is a little off, so compare with the light around.
            let mut worst: f64 = 0.0;
            let (mut sums, mut squares) = ([0.0; 4], 0.0);
            for (place, [seen, part]) in places.iter().zip(&found) {
                let apart = dvec2(place[0].into(), place[1].into());
                for (at, length) in LENGTHS.iter().enumerate() {
                    let right = opening.strength(*length, apart);
                    let x = opening.waves(*length) * apart.length();
                    let around = opening.strength(*length, DVec2::ZERO) / (1.0 + x * x);
                    worst = worst.max((f64::from(seen[at]) - right).abs() / around);
                    sums[at] += f64::from(part[at]) / f64::from(COUNT);
                    squares += f64::from(part[at] * part[at]) / f64::from(4 * COUNT);
                }
            }
            println!(
                "{} blades, {side} pixels: off by {worst:.1e}, all light {sums:.4?}, spread {:.2}",
                opening.blades,
                (squares - 1.0).sqrt()
            );
            assert!(worst < 5e-4 || side == 256);
            assert!(sums.iter().all(|sum| (sum - 1.0).abs() < 4e-3));
        }
    }
}
