//! Clear plastic and glass under stress, which delays light by the direction of its field
//! (photoelasticity).
//!
//! Stress in the plane across a ray splits the light in two parts, whose fields lie along the two main
//! directions of the stress there. Their indices differ by the stress-optic coefficient times the
//! difference of both stresses (Maxwell 1853; Brewster found the effect in 1815). Without polarisers
//! there is nothing to see. Between them, light whose parts are a whole wave apart stays dark.
//!
//! Rays stay straight, because the index changes by a thousandth at most. How the coefficient depends
//! on the wavelength is left out.

use std::f64::consts::{PI, TAU};

use ferron_core::random_at;

use super::super::shape::Shape;
use super::super::spectrum::Glass;
use super::polar::Stokes;
use super::{Maps, Row};

/// Clear plastic or glass with a load on it. It has to be a [`Shape::Cut`],
/// whose `z` is across the plate, or a [`Shape::Turned`](super::super::Shape::Turned), whose `y` is.
/// The stress is the same at all depths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stressed {
    /// How it bends light. [`Glass::Ideal`] keeps all colours together at its faces, which makes much
    /// calmer pictures.
    pub glass: Glass,
    /// Difference of the indices for each pascal of difference between the stresses.
    pub coefficient: f32,
    /// What the stress comes from.
    pub load: Load,
}

/// Stress-optic coefficient of polycarbonate in 1/Pa.
pub const POLYCARBONATE: f32 = -78e-12;

/// Where the stress in a plate comes from. Lengths are in metres, stresses in pascals, and pull is above
/// zero.
///
/// `x` is that of the thing. `y` too in a plate across `z`, and in one across `y` it is the `-z` of the
/// thing, so that it points up when the plate is turned towards `z`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Load {
    /// A disc pressed together from above and below.
    Disc {
        /// Its radius.
        radius: f32,
        /// Newtons for each metre of its thickness.
        force: f32,
    },
    /// A beam along `x` that is bent, so that its upper edge is pulled and its lower one is pressed.
    Beam {
        /// Half its height.
        half: f32,
        /// Stress at the upper edge in the middle.
        stress: f32,
        /// It stays the same up to here on both sides, between the two inner loads.
        inner: f32,
        /// From there it falls to zero up to here, where the supports are.
        outer: f32,
    },
    /// The numbers of the [`StressMap`] with this number, times a factor.
    Map(u32, f32),
}

impl Load {
    /// Stress along `x`, along `y` and between them. Maps aren't known here and have none.
    pub fn at(&self, x: f64, y: f64) -> [f64; 3] {
        match *self {
            Self::Disc { radius, force } => {
                // Two loads on the edges of two half planes, and an even pull that frees the edge of the
                // disc (Hertz 1883; Timoshenko and Goodier, Theory of Elasticity, section 41).
                let (radius, force) = (f64::from(radius), f64::from(force));
                let scale = 2.0 * force / PI;
                let (over, under) = (radius - y, radius + y);
                // The load isn't a point, so the stress ends somewhere.
                let least = 1e-4 * radius * radius;
                let a = (x * x + over * over).max(least);
                let b = (x * x + under * under).max(least);
                let (a, b) = (1.0 / (a * a), 1.0 / (b * b));
                let even = 1.0 / (2.0 * radius);
                [
                    scale * (even - x * x * (over * a + under * b)),
                    scale * (even - over * over * over * a - under * under * under * b),
                    scale * x * (over * over * a - under * under * b),
                ]
            }
            Self::Beam {
                half,
                stress,
                inner,
                outer,
            } => {
                let [half, stress, inner, outer] = [half, stress, inner, outer].map(f64::from);
                let (away, side) = (x.abs(), if x < 0.0 { 1.0 } else { -1.0 });
                if away >= outer {
                    return [0.0; 3];
                }
                let part = ((outer - away) / (outer - inner)).min(1.0);
                // Where the bending changes, the beam also shears.
                let change = if away > inner {
                    side * stress / (outer - inner)
                } else {
                    0.0
                };
                [
                    stress * part * y / half,
                    0.0,
                    change * (half * half - y * y) / (2.0 * half),
                ]
            }
            Self::Map(..) => [0.0; 3],
        }
    }
}

/// Stress at the places of a plate, for shapes and loads without a formula.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StressMap {
    /// Half the width and height that it covers, in metres.
    pub half: [f32; 2],
    /// Numbers in a row, and rows. The first row is the lowest one.
    pub size: [u32; 2],
    /// Stress along `x`, along `y` and between them, in pascals.
    pub cells: Vec<[f32; 3]>,
}

impl StressMap {
    /// Stress that stays in a plate which was cast and cooled unevenly, like a ruler: a made-up pattern,
    /// but one that a plate can have. It is in balance everywhere, and no force acts on the edges.
    ///
    /// Such a field is what the second derivatives of a surface give that lies flat at the edges (Airy
    /// 1862). `waves` is how often the pattern changes over the shorter side, and `strongest` the largest
    /// stress in pascals.
    pub fn frozen(half: [f32; 2], size: [u32; 2], waves: f64, strongest: f32, seed: u32) -> Self {
        let [wide, high] = half.map(f64::from);
        let random = |index: u32| {
            random_at([seed, 3], [index, 0]).map(|bits| f64::from(bits) / 4_294_967_296.0)
        };
        // Waves in all directions with their phases.
        let parts: Vec<[f64; 3]> = (0..24)
            .map(|index| {
                let ([a, b], [c, _]) = (random(2 * index), random(2 * index + 1));
                let length = (0.3 + 0.7 * a) * waves * PI / wide.min(high);
                let (sine, cosine) = (libm::sin(TAU * b), libm::cos(TAU * b));
                [length * cosine, length * sine, TAU * c]
            })
            .collect();
        // The surface and its derivatives: `value, x, y, xx, yy, xy`.
        let surface = |x: f64, y: f64| {
            let mut sum = [0.0; 6];
            for &[kx, ky, phase] in &parts {
                let angle = kx * x + ky * y + phase;
                // The same strength of stress in all of them.
                let scale = 1.0 / (kx * kx + ky * ky);
                let (sine, cosine) = (scale * libm::sin(angle), scale * libm::cos(angle));
                let terms = [
                    sine,
                    kx * cosine,
                    ky * cosine,
                    -kx * kx * sine,
                    -ky * ky * sine,
                    -kx * ky * sine,
                ];
                for (sum, term) in sum.iter_mut().zip(terms) {
                    *sum += term;
                }
            }
            sum
        };
        // `(1 - t²)²` and its derivatives, which is flat at both edges.
        let window = |place: f64, half: f64| {
            let t = place / half;
            let s = 1.0 - t * t;
            [
                s * s,
                -4.0 * t * s / half,
                (12.0 * t * t - 4.0) / (half * half),
            ]
        };
        let mut cells = Vec::with_capacity((size[0] * size[1]) as usize);
        for row in 0..size[1] {
            for column in 0..size[0] {
                let x = (2.0 * (f64::from(column) + 0.5) / f64::from(size[0]) - 1.0) * wide;
                let y = (2.0 * (f64::from(row) + 0.5) / f64::from(size[1]) - 1.0) * high;
                let [f, fx, fy, fxx, fyy, fxy] = surface(x, y);
                let ([a, ax, axx], [b, by, byy]) = (window(x, wide), window(y, high));
                let along_x = a * (byy * f + 2.0 * by * fy + b * fyy);
                let along_y = b * (axx * f + 2.0 * ax * fx + a * fxx);
                let between = -(ax * by * f + ax * b * fy + a * by * fx + a * b * fxy);
                cells.push([along_x, along_y, between]);
            }
        }
        let most = (cells.iter().flatten()).fold(1e-30_f64, |most, part| most.max(part.abs()));
        let scale = f64::from(strongest) / most;
        Self {
            half,
            size,
            cells: (cells.iter())
                .map(|cell| cell.map(|part| (part * scale) as f32))
                .collect(),
        }
    }

    /// Rows of four numbers that it takes.
    pub(in super::super) fn rows(&self) -> usize {
        self.size[0] as usize * self.size[1] as usize
    }

    pub(in super::super) fn packed(&self) -> impl Iterator<Item = [f32; 4]> {
        (0..self.rows()).map(|index| {
            let [x, y, between] = self.cells.get(index).copied().unwrap_or_default();
            [x, y, between, 0.0]
        })
    }
}

impl Stressed {
    /// What `strain` in `shaders/volume_stress.wgsl` reads.
    pub(super) fn rows(&self, shape: &Shape, lengths: [f64; 4], maps: &Maps) -> [Row; 4] {
        let turned = matches!(shape, Shape::Turned(_));
        let (load, size, map) = match self.load {
            Load::Disc { radius, force } => {
                let strong = 2.0 * force / std::f32::consts::PI;
                ([radius, strong, 0.0, 0.0], radius / 32.0, [0; 3])
            }
            Load::Beam {
                half,
                stress,
                inner,
                outer,
            } => ([half, stress, inner, outer], half / 12.0, [0; 3]),
            Load::Map(which, factor) => {
                let map = maps.stresses.get(which as usize).copied();
                let half = maps.halves.get(which as usize).copied();
                let ([wide, high], map) = (half.unwrap_or([1.0; 2]), map.unwrap_or_default());
                ([wide, high, factor, 0.0], wide.min(high) / 32.0, map)
            }
        };
        let which = match self.load {
            Load::Disc { .. } => 0.0,
            Load::Beam { .. } => 1.0,
            Load::Map(..) => 2.0,
        };
        let [first, across, down] = map.map(|number| number as f32);
        [
            [5.0, which, if turned { 1.0 } else { 0.0 }, size],
            lengths.map(|length| (TAU / (length * 1e-9) * f64::from(self.coefficient)) as f32),
            load,
            [first, across, down, 0.0],
        ]
    }

    /// What is left of the polarisation of light with a wavelength in nanometres on its way through the
    /// plate, from one place to another in its frame (`x`, `y`, and `z` across it). The frame of the light
    /// has its `side` along `side` before and after. This goes in `steps` straight steps.
    pub fn pass(
        &self,
        mut light: Stokes,
        nanometres: f64,
        [from, to]: [[f64; 3]; 2],
        side: [f64; 3],
        steps: u32,
    ) -> Stokes {
        let way = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
        let long = libm::sqrt(way.iter().map(|part| part * part).sum());
        let along = way.map(|part| part / long);
        let other = [
            along[1] * side[2] - along[2] * side[1],
            along[2] * side[0] - along[0] * side[2],
        ];
        let turn =
            TAU / (nanometres * 1e-9) * f64::from(self.coefficient) * long / f64::from(steps);
        for step in 0..steps {
            let part = (f64::from(step) + 0.5) / f64::from(steps);
            let [x, y, between] = self
                .load
                .at(from[0] + part * way[0], from[1] + part * way[1]);
            let seen = |a: &[f64], b: &[f64]| {
                a[0] * b[0] * x + a[1] * b[1] * y + (a[0] * b[1] + a[1] * b[0]) * between
            };
            // The delay of the field across over the one along `side`, and the same half a right angle
            // further.
            let axis = [
                turn * (seen(&other, &other) - seen(&side, &side)),
                -2.0 * turn * seen(&side, &other),
            ];
            light = light.delayed(axis);
        }
        light
    }
}

#[cfg(test)]
mod tests {
    use super::super::Needs;
    use super::super::check;
    use super::*;

    #[test]
    fn stress_is_in_balance() {
        // The forces on each piece have to cancel: the slopes of the stress along `x` and between.
        let disc = Load::Disc {
            radius: 0.03,
            force: 1e5,
        };
        let beam = Load::Beam {
            half: 0.01,
            stress: 1e7,
            inner: 0.02,
            outer: 0.06,
        };
        for (load, x, y, size) in [
            (disc, 0.008, 0.011, 0.03),
            (disc, -0.012, -0.004, 0.03),
            (beam, 0.03, 0.004, 0.01),
            (beam, -0.05, -0.003, 0.01),
            (beam, 0.01, 0.002, 0.01),
        ] {
            let step = 1e-6;
            let slope = |dx: f64, dy: f64, which: usize| {
                let (ahead, behind) = (load.at(x + dx, y + dy), load.at(x - dx, y - dy));
                (ahead[which] - behind[which]) / (2.0 * step)
            };
            let scale = load.at(x, y).iter().map(|part| part.abs()).sum::<f64>() / size;
            let along_x = (slope(step, 0.0, 0) + slope(0.0, step, 2)) / scale;
            let along_y = (slope(step, 0.0, 2) + slope(0.0, step, 1)) / scale;
            println!("{load:?}: {along_x:.1e} {along_y:.1e}");
            assert!(along_x.abs() < 1e-5 && along_y.abs() < 1e-5);
        }
        // Nothing presses on the edge of the disc between the loads.
        for step in 1..12 {
            let angle = PI * f64::from(step) / 13.0 - PI / 2.0;
            let (nx, ny) = (libm::cos(angle), libm::sin(angle));
            let [x, y, between] = disc.at(0.03 * nx, 0.03 * ny);
            let force = [x * nx + between * ny, between * nx + y * ny];
            let middle = disc.at(0.0, 0.0)[1].abs();
            assert!(
                force.iter().all(|part| part.abs() < 1e-6 * middle),
                "{force:?}"
            );
        }
        // And in its middle, there is a pull across and three times that as pressure.
        let [x, y, _] = disc.at(0.0, 0.0);
        let unit = 1e5 / (PI * 0.03);
        assert!((x / unit - 1.0).abs() < 1e-6 && (y / unit + 3.0).abs() < 1e-6);
    }

    #[test]
    fn frozen_stress_is_in_balance() {
        let map = StressMap::frozen([0.1, 0.015], [800, 120], 3.0, 2e6, 5);
        let at = |column: usize, row: usize| map.cells[row * 800 + column].map(f64::from);
        let step = 0.2 / 800.0;
        let mut worst = 0.0_f64;
        for row in 1..119 {
            for column in 1..799 {
                let slope_x =
                    |which: usize| at(column + 1, row)[which] - at(column - 1, row)[which];
                let slope_y =
                    |which: usize| at(column, row + 1)[which] - at(column, row - 1)[which];
                let sums = [slope_x(0) + slope_y(2), slope_x(2) + slope_y(1)];
                worst = worst.max(sums[0].abs().max(sums[1].abs()) / (2.0 * step));
            }
        }
        // Next to the slopes themselves.
        let scale = 2e6 / 0.015 * 3.0 * PI;
        let edge = (0..800).map(|column| at(column, 0)[1].abs().max(at(column, 0)[2].abs()));
        let edge = edge.fold(0.0, f64::max) / 2e6;
        println!(
            "forces of {:.1e} of the slopes, {edge:.1e} at the edge",
            worst / scale
        );
        assert!(worst / scale < 2e-3);
        assert!(edge < 0.05);
    }

    #[test]
    fn the_shader_delays_light_as_the_exact_way_does() {
        let disc = |force| Stressed {
            glass: Glass::Ideal,
            coefficient: POLYCARBONATE,
            load: Load::Disc {
                radius: 0.03,
                force,
            },
        };
        let beam = Stressed {
            load: Load::Beam {
                half: 0.01,
                stress: 5e6,
                inner: 0.005,
                outer: 0.06,
            },
            ..disc(0.0)
        };
        let lengths = [450.0, 520.0, 590.0, 650.0];
        for (name, stressed, slope, middle) in [
            ("disc, straight through", disc(2e5), 0.0, 0.0),
            ("disc, leaning", disc(2e5), 0.6, 0.0),
            ("beam, leaning", beam, 0.5, 0.028),
        ] {
            let mut inputs = Vec::new();
            let mut right = Vec::new();
            for index in 0..200_u32 {
                let [a, b] =
                    random_at([9, 9], [index, 0]).map(|bits| f64::from(bits) / 4_294_967_296.0);
                let [c, d] =
                    random_at([9, 8], [index, 0]).map(|bits| f64::from(bits) / 4_294_967_296.0);
                // Places in the inner part, 6 mm deep.
                let from = [middle + 0.034 * (a - 0.5), 0.017 * (b - 0.5), -0.003];
                let to = [
                    from[0] + slope * 0.006 * (c - 0.5),
                    from[1] + slope * 0.006 * (d - 0.5),
                    0.003,
                ];
                let along: Vec<f32> = (0..3).map(|i| (to[i] - from[i]) as f32).collect();
                let long = libm::sqrtf(along.iter().map(|part| part * part).sum());
                let along: Vec<f32> = along.iter().map(|part| part / long).collect();
                inputs.push([
                    [from[0] as f32, from[1] as f32, from[2] as f32, long],
                    [along[0], along[1], along[2], 0.0],
                ]);
                // The side that the shader starts with: across `along` and `y`.
                let (x, z) = (f64::from(along[0]), f64::from(along[2]));
                let wide = libm::hypot(x, z);
                let side = [-z / wide, 0.0, x / wide];
                for which in [0, 1] {
                    let light = Stokes([1.0, 0.6, -0.48, 0.64]);
                    let out = stressed.pass(light, lengths[3 * which], [from, to], side, 400);
                    right.push([out.0[1], out.0[2], out.0[3], 0.0]);
                }
            }
            let block = Shape::block(glam::Vec3::ONE);
            let rows = stressed.rows(&block, lengths, &Maps::default());
            let needs = Needs {
                polar: true,
                stress: true,
                ..Needs::default()
            };
            let body = "
                let side = across(b.xyz, vec3(0.0, 1.0, 0.0));
                polar = Polar(side, Light(0.6), Light(-0.48), Light(0.64));
                strain(0u, a.xyz, b.xyz, side, a.w);
                out[0] = vec4(polar.q.x, polar.u.x, polar.v.x, 0.0);
                out[1] = vec4(polar.q.w, polar.u.w, polar.v.w, 0.0);";
            let found = check::run(needs, &rows, &inputs, body);
            let worst = check::worst(found.as_flattened(), &right);
            println!("{name}: off by {worst:.1e}");
            // The state turns five times in the plate. Light that leans meets other stress on its way, and
            // the shader takes at most 32 steps for that.
            let limit = if slope > 0.0 { 3e-2 } else { 1e-4 };
            assert!(worst < limit, "{name}: {worst}");
            if !matches!(stressed.load, Load::Beam { .. }) {
                continue;
            }
            // The same beam as a map. Between two cells, that is a straight line.
            let map = StressMap {
                half: [0.05, 0.01],
                size: [160, 40],
                cells: (0..160 * 40)
                    .map(|index| {
                        let x = 0.05 * ((f64::from(index % 160) + 0.5) / 80.0 - 1.0);
                        let y = 0.01 * ((f64::from(index / 160) + 0.5) / 20.0 - 1.0);
                        beam.load.at(x, y).map(|part| part as f32)
                    })
                    .collect(),
            };
            let maps = Maps {
                stresses: vec![[4, 160, 40]],
                halves: vec![map.half],
                ..Maps::default()
            };
            let load = Load::Map(0, 1.0);
            let mapped = Stressed { load, ..stressed };
            let mut rows = mapped.rows(&block, lengths, &maps).to_vec();
            rows.extend(map.packed());
            let found = check::run(needs, &rows, &inputs, body);
            let worst = check::worst(found.as_flattened(), &right);
            println!("{name}, as a map: off by {worst:.1e}");
            assert!(worst < limit, "{name}: {worst}");
        }
    }
}
