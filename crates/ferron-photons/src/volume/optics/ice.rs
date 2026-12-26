//! Halos: how crystals of ice in the air turn the light of the Sun.
//!
//! Small crystals of ice are prisms with six sides. Flat ones fall with their faces level, long ones fall
//! with their axis level, and very small ones tumble. Light that goes through two faces at 60 degrees to
//! each other makes the halo at 22 degrees and the sundogs, and faces at right angles make the arcs far
//! above and below the Sun (Wegener 1926, Tricker 1970, Greenler 1980). They are much larger than a wave,
//! so rays give all of this (Wendling et al. 1979).
//!
//! Where the light goes depends on how high the Sun is, so there is no table for all time. [`IceTable`]
//! lets the GPU follow rays through many random crystals, and counts where they leave. Each pass of a
//! picture adds more of them, so the noise of the table goes away together with that of the picture.
//!
//! What this leaves out: light bends around crystals too, which makes a bright spot right at the Sun; ice
//! splits light in two a little, by 0.1 degrees at the halo; and light that isn't from the Sun gets a
//! smooth curve without halos. Halos are polarised a little, which this leaves out as well.

mod table;

pub(in super::super) use table::{IceTable, ROWS as TABLE_ROWS};

/// Most kinds of crystals in one cloud.
pub const MOST_KINDS: usize = 3;

/// Crystals of ice in the air.
///
/// Light that passes a crystal without a turn, through two faces that are parallel, doesn't count as
/// scattered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ice {
    /// Up to three kinds. Those with a share of zero don't count.
    pub kinds: [Crystals; MOST_KINDS],
}

/// Crystals that are alike.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crystals {
    /// Part of the surface of all crystals that they have. The sum over all kinds can be anything.
    pub share: f32,
    /// How they lie in the air.
    pub fall: Fall,
    /// How long they are along their axis, over their width from corner to corner.
    pub length: f32,
    /// How far they swing away from that, in degrees: the width of a bell curve for each of two directions.
    pub swing: f32,
}

/// How crystals lie in the air.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fall {
    /// Every way alike.
    Tumbling,
    /// With their axis upright, as plates do.
    Upright,
    /// With their axis level, as columns do, and turned around it every way.
    Level,
    /// With their axis level and two of their sides level too, which is rare (Parry 1820).
    LevelSides,
}

impl Crystals {
    /// None.
    pub const NONE: Self = Self {
        share: 0.0,
        fall: Fall::Tumbling,
        length: 1.0,
        swing: 0.0,
    };
    /// Small ones that tumble. They make the halo at 22 degrees.
    pub const TUMBLING: Self = Self {
        share: 1.0,
        ..Self::NONE
    };
    /// Flat ones. They make sundogs, the arc around the point overhead, and the circle through the Sun.
    pub const PLATES: Self = Self {
        share: 1.0,
        fall: Fall::Upright,
        length: 0.3,
        swing: 1.0,
    };
    /// Long ones. They make the arcs that touch the halo above and below the Sun.
    pub const COLUMNS: Self = Self {
        share: 1.0,
        fall: Fall::Level,
        length: 2.0,
        swing: 0.5,
    };
}

impl Ice {
    /// Only one kind.
    pub const fn only(kind: Crystals) -> Self {
        Self {
            kinds: [kind, Crystals::NONE, Crystals::NONE],
        }
    }
}

/// Index of refraction of ice at -7 degrees Celsius, by Warren and Brandt (2008), from 380 nm on in steps of
/// 50. Their table has nothing between 180 and 390 nm, so the first number goes on from the next ones.
const INDEX: [f32; 10] = [
    1.3213, 1.3170, 1.3140, 1.3117, 1.3100, 1.3085, 1.3073, 1.3062, 1.3053, 1.3044,
];

/// Index of refraction of ice.
pub fn index(nanometres: f64) -> f64 {
    let place = ((nanometres - 380.0) / 50.0).clamp(0.0, 8.999);
    let (first, part) = (place as usize, place.fract());
    f64::from(INDEX[first]) * (1.0 - part) + f64::from(INDEX[first + 1]) * part
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_3, PI, TAU};

    use ferron_core::Rng;
    use ferron_gpu::GpuContext;
    use glam::{DVec3, Vec3, dvec3, vec3};

    use super::super::{Needs, Row, check};
    use super::table::{IceTable, ROWS, SIZE};
    use super::*;

    /// The Sun at a height in degrees, towards -z.
    fn sun(height: f64) -> Vec3 {
        let height = height.to_radians();
        dvec3(0.0, libm::sin(height), -libm::cos(height)).as_vec3()
    }

    /// Light for each steradian in the cells of a table for one wavelength, after some passes.
    fn table(ice: Ice, sun: (Vec3, f32), passes: u32, nanometres: f64) -> Vec<f64> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let rows = gpu.storage_buffer("ice-check", 4 * ROWS as u32);
        let mut table = IceTable::new(&gpu, ice, sun);
        for _ in 0..passes {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            table.encode(&gpu, &mut encoder, [nanometres; 4], (&rows, 0));
            gpu.queue.submit(Some(encoder.finish()));
        }
        let rows: Vec<[f32; 4]> =
            ferron_gpu::read_buffer(&gpu, &rows, ROWS).expect("reads the table");
        rows.iter().map(|row| f64::from(row[0])).collect()
    }

    /// The height and the angle around the vertical of a cell, in degrees. Both are of the way that light
    /// goes.
    fn angles(cell: usize) -> [f64; 2] {
        let [across, down] = SIZE;
        let turned = ((cell % across) as f64 + 0.5) / across as f64 * 180.0;
        [
            ((cell / across) as f64 + 0.5) / down as f64 * 180.0 - 90.0,
            turned,
        ]
    }

    fn cell_size(cell: usize) -> f64 {
        let step = PI / SIZE[1] as f64;
        let height = angles(cell)[0].to_radians();
        4.0 * PI / SIZE[0] as f64 * libm::cos(height) * libm::sin(0.5 * step)
    }

    /// Direction of the way of a cell, for the Sun towards -z.
    fn way(cell: usize) -> DVec3 {
        let [height, turned] = angles(cell).map(f64::to_radians);
        let level = libm::cos(height);
        dvec3(
            level * libm::sin(turned),
            libm::sin(height),
            level * libm::cos(turned),
        )
    }

    /// Light by its angle to the way that it came, in steps of a part of a degree, for each steradian.
    fn by_angle(found: &[f64], sun: Vec3, per_degree: usize) -> Vec<f64> {
        let along = -sun.as_dvec3();
        let mut sums = vec![[0.0; 2]; 180 * per_degree];
        for (cell, light) in found.iter().enumerate() {
            let angle = along.angle_between(way(cell)).to_degrees();
            let sum = &mut sums[((angle * per_degree as f64) as usize).min(180 * per_degree - 1)];
            sum[0] += light * cell_size(cell);
            sum[1] += cell_size(cell);
        }
        sums.iter()
            .map(|[light, size]| light / size.max(1e-12))
            .collect()
    }

    /// Crystals that tumble make rings where their pairs of faces turn light the least.
    #[test]
    fn halos_are_where_the_least_turn_is() {
        let toward = sun(30.0);
        for nanometres in [430.0, 680.0] {
            let found = table(Ice::only(Crystals::TUMBLING), (toward, 0.01), 4, nanometres);
            let light = by_angle(&found, toward, 4);
            for (name, edge) in [("22", PI / 6.0), ("46", PI / 4.0)] {
                let turned = 2.0 * libm::asin(index(nanometres) * libm::sin(edge)) - 2.0 * edge;
                let turned = turned.to_degrees();
                // The steepest step near there.
                let near = |step: &usize| (*step as f64 / 4.0 - turned).abs() < 3.0;
                let best = (1..light.len())
                    .filter(near)
                    .max_by(|a, b| {
                        let rise = |step: usize| light[step] - light[step - 1];
                        rise(*a).total_cmp(&rise(*b))
                    })
                    .unwrap();
                let found = best as f64 / 4.0;
                println!("{nanometres} nm: halo at {found:.2}, least turn {turned:.2} degrees");
                assert!((found - turned).abs() < 0.3, "{name}");
            }
        }
    }

    /// Plates that lie level make sundogs, and arcs around the point overhead or far below the Sun.
    #[test]
    fn plates_put_their_light_where_the_formulas_say() {
        let plates = Ice::only(Crystals {
            swing: 0.0,
            ..Crystals::PLATES
        });
        let n = index(580.0);
        for height in [10.0_f64, 25.0, 40.0, 65.0] {
            let found = table(plates, (sun(height), 0.05), 2, 580.0);
            let (sine, cosine) = (
                libm::sin(height.to_radians()),
                libm::cos(height.to_radians()),
            );
            let brightest = |keep: &dyn Fn([f64; 2]) -> bool| {
                let cells = (0..ROWS).filter(|cell| keep(angles(*cell)));
                angles(
                    cells
                        .max_by(|a, b| found[*a].total_cmp(&found[*b]))
                        .unwrap(),
                )
            };
            // Seen from above, light goes through a prism with this index (Bravais 1847).
            let flat = (n * n - sine * sine).sqrt() / cosine;
            if flat < 2.0 {
                let wanted = (2.0 * libm::asin(0.5 * flat)).to_degrees() - 60.0;
                let level = |[up, turned]: [f64; 2]| {
                    (up + height).abs() < 0.3 && (5.0..110.0).contains(&turned)
                };
                let [_, turned] = brightest(&level);
                println!(
                    "Sun at {height}: sundog at {turned:.2}, by the formula {wanted:.2} degrees"
                );
                assert!((turned - wanted).abs() < 0.4);
            }
            // In through the top and out of a side, or in through a side and out of the bottom.
            let overhead = n * n - cosine * cosine;
            let below = n * n - sine * sine;
            let wanted = if overhead < 1.0 {
                libm::asin(overhead.sqrt())
            } else if below < 1.0 {
                libm::acos(below.sqrt())
            } else {
                continue;
            };
            let wanted = wanted.to_degrees();
            let [up, _] = brightest(&|[up, turned]| (up + wanted).abs() < 4.0 && turned < 20.0);
            println!(
                "Sun at {height}: arc at {:.2}, by the formula {wanted:.2} degrees",
                -up
            );
            assert!((up + wanted).abs() < 0.3);
        }
    }

    /// Follows a ray through a crystal the plain way: it comes from anywhere, and at each face chance says
    /// whether it is reflected. `None` if it misses. The axis of the crystal is `z`.
    fn follow(
        half: f64,
        along: DVec3,
        index: f64,
        random: &mut impl FnMut() -> f64,
    ) -> Option<DVec3> {
        let reach = libm::hypot(half, 2.0 / 3.0_f64.sqrt());
        let (side, up) = along.any_orthonormal_pair();
        let offset = [random(), random()].map(|chance| reach * (2.0 * chance - 1.0));
        let mut at = side * offset[0] + up * offset[1] - 3.0 * reach * along;
        let mut faces: Vec<(DVec3, f64)> = (0..6)
            .map(|side| f64::from(side) * FRAC_PI_3)
            .map(|angle| (dvec3(libm::cos(angle), libm::sin(angle), 0.0), 1.0))
            .collect();
        faces.extend([(DVec3::Z, half), (DVec3::NEG_Z, half)]);
        // Where it comes in: past the last of the faces that it sees, but before the first of the others.
        let (mut into, mut out) = ((0.0, DVec3::ZERO), f64::MAX);
        for (normal, distance) in &faces {
            let toward = normal.dot(along);
            let length = (distance - normal.dot(at)) / toward;
            if toward < 0.0 && length > into.0 {
                into = (length, *normal);
            } else if toward > 0.0 {
                out = out.min(length);
            }
        }
        if into.0 >= out || into.0 == 0.0 {
            return None;
        }
        at += into.0 * along;
        let glass = |cosine: f64, ratio: f64| -> (f64, f64) {
            let square = 1.0 - ratio * ratio * (1.0 - cosine * cosine);
            if square <= 0.0 {
                return (1.0, 0.0);
            }
            let behind = square.sqrt();
            let s = (ratio * cosine - behind) / (ratio * cosine + behind);
            let p = (cosine - ratio * behind) / (cosine + ratio * behind);
            (0.5 * (s * s + p * p), behind)
        };
        let normal = into.1;
        let cosine = -normal.dot(along);
        let (back, behind) = glass(cosine, 1.0 / index);
        if random() < back {
            return Some(along + 2.0 * cosine * normal);
        }
        let mut way = along / index + (cosine / index - behind) * normal;
        for _ in 0..200 {
            let (length, normal) = (faces.iter())
                .filter(|(normal, _)| normal.dot(way) > 1e-12)
                .map(|(normal, distance)| ((distance - normal.dot(at)) / normal.dot(way), *normal))
                .min_by(|a, b| a.0.total_cmp(&b.0))?;
            at += length.max(0.0) * way;
            let cosine = normal.dot(way);
            let (back, behind) = glass(cosine, index);
            if random() >= back {
                return Some(index * way + (behind - index * cosine) * normal);
            }
            way -= 2.0 * cosine * normal;
        }
        None
    }

    /// The GPU and a plain program with chance at each face agree on how much light turns by which angle.
    #[test]
    fn the_table_agrees_with_plain_rays() {
        let toward = sun(35.0);
        let mut rng = Rng::new(7, 0);
        let mut random = || (f64::from(rng.next_u32()) + 0.5) / 4_294_967_296.0;
        for length in [0.4, 1.5] {
            let kind = Crystals {
                length,
                ..Crystals::TUMBLING
            };
            let found = by_angle(&table(Ice::only(kind), (toward, 0.01), 4, 580.0), toward, 1);
            let half = f64::from(length) * 2.0 / 3.0_f64.sqrt();
            let mut rings = [0.0; 18];
            let (mut hits, mut ahead, mut lean) = (0.0, 0.0, 0.0);
            while hits < 1e6 {
                let up = 2.0 * random() - 1.0;
                let turn = TAU * random();
                let level = (1.0 - up * up).sqrt();
                let along = dvec3(level * libm::cos(turn), level * libm::sin(turn), up);
                let Some(out) = follow(half, along, index(580.0), &mut random) else {
                    continue;
                };
                hits += 1.0;
                if out.distance(along) < 1e-3 {
                    ahead += 1.0;
                    continue;
                }
                lean += out.dot(along);
                rings[(out.angle_between(along).to_degrees() / 10.0).min(17.9) as usize] += 1.0;
            }
            let turned = hits - ahead;
            println!(
                "length {length}: {:.4} of the light isn't turned, the rest has a mean cosine of {:.4}",
                ahead / hits,
                lean / turned
            );
            for (ring, right) in rings.iter().enumerate() {
                let size = |degree: usize| {
                    let edge = |degree: usize| libm::cos((degree as f64).to_radians());
                    TAU * (edge(degree) - edge(degree + 1))
                };
                let light: f64 = (10 * ring..10 * ring + 10)
                    .map(|degree| found[degree] * size(degree))
                    .sum();
                let right = right / turned;
                println!("  {} degrees: {light:.5}, plain {right:.5}", 10 * ring);
                assert!((light - right).abs() < 0.002);
            }
        }
    }

    /// The shader finds the cells of a table, also for paths that go to the Sun backwards, and nothing else
    /// than the smooth curve for other light.
    #[test]
    fn shader_reads_the_table() {
        let toward = vec3(0.5, 0.4, -0.8).normalize();
        let head = super::super::HEAD;
        let mut rows = vec![[0.0; 4]; head + ROWS];
        rows[2] = toward.extend(1e-4).to_array();
        rows[3][1] = head as f32;
        for (cell, row) in rows[head..].iter_mut().enumerate() {
            *row = [
                cell as f32,
                (cell % SIZE[0]) as f32,
                (cell / SIZE[0]) as f32,
                1.0,
            ];
        }
        let level = vec3(-toward.x, 0.0, -toward.z).normalize();
        let beside = level.cross(Vec3::Y);
        let cells: Vec<usize> = (0..ROWS).step_by(997).collect();
        let inputs: Vec<[Row; 2]> = (cells.iter())
            .map(|cell| {
                let way = way(*cell).as_vec3();
                let side = if cell % 2 == 0 { -beside } else { beside };
                let way = way.z * level + way.y * Vec3::Y + way.x * side;
                [way.extend(0.0).to_array(), toward.extend(0.0).to_array()]
            })
            .collect();
        let needs = Needs {
            polar: true,
            ice: true,
            ..Default::default()
        };
        let body = "    let there = ice_lobe(ICE_LEAN, -b.xyz, a.xyz);
            let back = ice_lobe(ICE_LEAN, -a.xyz, b.xyz);
            let other = ice_lobe(ICE_LEAN, b.zxy, a.xyz);
            out[0] = there.light;
            out[1] = vec4(back.light.x, other.light.x - other.ahead, there.ahead, back.ahead);";
        let found = check::run(needs, &rows, &inputs, body);
        for ([first, second], cell) in found.iter().zip(&cells) {
            let right = [cell % SIZE[0], cell / SIZE[0]].map(|part| part as f32);
            assert!(
                (first[1] - right[0]).abs() < 0.01 && (first[2] - right[1]).abs() < 0.01,
                "{first:?} {right:?}"
            );
            assert!(
                (second[0] - first[0]).abs() < 8.0 && second[1] == 0.0 && second[2] == second[3],
                "{second:?}"
            );
        }
    }
}
