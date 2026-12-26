//! The sky behind a black hole: stars that are points, and the Milky Way.
//!
//! A star is far smaller than a pixel, so a ray never hits one. Instead, four rays that are next
//! to each other mark a patch of the sky, and `shaders/sky.wgsl` looks for the stars in each patch.
//! A star in it is seen between these rays, as bright as the patch is large on the picture against
//! its size on the sky. So a star stays a point, no light is lost or made up, and near the hole it
//! gets brighter just as gravity does it. All images of a star are found, as each has its own patch.
//!
//! Directions are those of the galaxy: `x` points to the middle of the Milky Way, and `z` to its
//! north.

use ferron_gpu::GpuContext;
use ferron_view::spectrum::BlackbodyLut;
use glam::{DMat3, DVec3};

/// A star as seen without a black hole.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Star {
    /// Where it is on the sky.
    pub direction: DVec3,
    /// Its light, against a star of magnitude 0.
    pub light: f64,
    /// The temperature of a black body with its colour.
    pub kelvin: f64,
}

/// From the sky as catalogues have it (right ascension and declination of the year 2000) to the
/// directions of the galaxy: the Hipparcos catalogue, volume 1, equation 1.5.11.
pub const TO_GALAXY: DMat3 = DMat3::from_cols(
    DVec3::new(-0.054_875_560_4, 0.494_109_427_9, -0.867_666_149_0),
    DVec3::new(-0.873_437_090_2, -0.444_829_630_0, -0.198_076_373_4),
    DVec3::new(-0.483_835_015_5, 0.746_982_244_5, 0.455_983_776_2),
);

impl Star {
    /// From a catalogue: right ascension and declination in degrees, magnitude, and temperature.
    pub fn new(ascension: f64, declination: f64, magnitude: f64, kelvin: f64) -> Self {
        let (east, ahead) = libm::sincos(ascension.to_radians());
        let (up, wide) = libm::sincos(declination.to_radians());
        Self {
            direction: (TO_GALAXY * DVec3::new(wide * ahead, wide * east, up)).normalize(),
            light: libm::pow(10.0, -0.4 * magnitude),
            kelvin,
        }
    }

    /// `count` stars that are too faint for the eye, made up: of magnitudes 6 to 10, more of them
    /// the fainter they are, and crowded towards the Milky Way as real ones are.
    pub fn made_up(count: usize, seed: u64) -> Vec<Self> {
        let mut state = seed;
        // SplitMix64 (Steele, Lea and Flood 2014).
        let mut random = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut stars = Vec::with_capacity(count);
        while stars.len() < count {
            let up = 2.0 * random() - 1.0;
            // About a tenth as many at the poles as in the middle.
            if random() > 0.1 + 0.9 * libm::exp(-up.abs() / 0.25) {
                continue;
            }
            let (east, ahead) = libm::sincos(std::f64::consts::TAU * random());
            let wide = libm::sqrt(1.0 - up * up);
            // Three times as many for each magnitude.
            let magnitude = 6.0 + libm::log(1.0 + random() * 80.0) / libm::log(3.0);
            stars.push(Self {
                direction: DVec3::new(wide * ahead, wide * east, up),
                light: libm::pow(10.0, -0.4 * magnitude),
                kelvin: 3500.0 * libm::exp(1.1 * random() * random() + 0.2 * random()),
            });
        }
        stars
    }
}

/// How the sky is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyLook {
    /// From the directions of the galaxy to those of the hole, whose axis is `z`.
    pub turn: DMat3,
    /// How bright a patch of one sterad with a star of magnitude 0 in it is drawn.
    pub stars: f64,
    /// The same for the Milky Way. The same number for both is how they are in the sky.
    pub milky_way: f64,
}

/// Buckets along each side of the six faces of a cube.
pub(crate) const BUCKETS: usize = 64;
/// The largest patch between four rays in which stars are looked for, in radians.
pub(crate) const LARGEST: f64 = 0.012;

/// Stars on the graphics card, sorted by where they are.
pub struct Stars {
    /// `stars` in the shader: direction and light, then temperature and the logarithm of the
    /// brightness of a black body of that temperature.
    pub(crate) stars: wgpu::Buffer,
    pub(crate) buckets: wgpu::Buffer,
    pub(crate) list: wgpu::Buffer,
    /// The mean light from one sterad.
    pub(crate) mean: f64,
}

impl Stars {
    /// Put stars on the graphics card. No stars at all are fine.
    pub fn new(gpu: &GpuContext, stars: &[Star]) -> Self {
        let table = BlackbodyLut::build();
        let rows: Vec<[[f32; 4]; 2]> = stars
            .iter()
            .map(|star| {
                let bright = table.sample_xyz(star.kelvin)[1] / table.y_ref;
                [
                    star.direction.extend(star.light).as_vec4().to_array(),
                    [star.kelvin as f32, libm::log(bright) as f32, 0.0, 0.0],
                ]
            })
            .collect();
        let (starts, list) = sorted(stars);
        let upload = |name: &str, bytes: &[u8]| {
            let buffer = gpu.storage_buffer(name, (bytes.len() / 4).max(8) as u32);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            gpu.record_write(&mut encoder, &buffer, bytes);
            gpu.queue.submit(Some(encoder.finish()));
            buffer
        };
        let all: f64 = stars.iter().map(|star| star.light).sum();
        Self {
            stars: upload("sky-stars", bytemuck::cast_slice(&rows)),
            buckets: upload("sky-buckets", bytemuck::cast_slice(&starts)),
            list: upload("sky-list", bytemuck::cast_slice(&list)),
            mean: all / (4.0 * std::f64::consts::PI),
        }
    }
}

/// Where the stars of each bucket start in the list, and the list. A star is in every bucket that
/// it is closer to than [`LARGEST`].
fn sorted(stars: &[Star]) -> (Vec<u32>, Vec<u32>) {
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for (index, star) in stars.iter().enumerate() {
        let at = star.direction;
        for face in 0..6 {
            // The same order as in `bucket_of` in the shader.
            let (ahead, on) = match face / 2 {
                0 => (at.x, [at.y, at.z]),
                1 => (at.y, [at.z, at.x]),
                _ => (at.z, [at.x, at.y]),
            };
            let ahead = if face % 2 == 0 { ahead } else { -ahead };
            if ahead < 0.5 {
                continue;
            }
            let on = on.map(|part| part / ahead);
            // A cube stretches the sky by no more than this.
            let near = 1.1 * LARGEST * (1.0 + on[0] * on[0] + on[1] * on[1]);
            let cell = |part: f64| ((0.5 * part + 0.5) * BUCKETS as f64).floor();
            let range = on.map(|part| {
                let most = BUCKETS as f64 - 1.0;
                let (from, to) = (cell(part - near), cell(part + near));
                // Empty where the star is beyond the edge of the face.
                (
                    from.max(0.0) as usize,
                    (to.min(most) + 1.0).max(0.0) as usize,
                )
            });
            for row in range[1].0..range[1].1 {
                for column in range[0].0..range[0].1 {
                    let bucket = (face * BUCKETS + row) * BUCKETS + column;
                    pairs.push((bucket as u32, index as u32));
                }
            }
        }
    }
    pairs.sort_unstable();
    let mut starts = vec![0_u32; 6 * BUCKETS * BUCKETS + 1];
    for (bucket, _) in &pairs {
        starts[*bucket as usize + 1] += 1;
    }
    for bucket in 1..starts.len() {
        starts[bucket] += starts[bucket - 1];
    }
    (starts, pairs.into_iter().map(|pair| pair.1).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pole of the galaxy, its middle, and the angle to the pole of the sky. The middle is the
    /// one of Reid & Brunthaler (2004), who turned the definition of 1958 to the year 2000 in their
    /// own way. It is 0.33 seconds of arc from where that of Hipparcos has it.
    #[test]
    fn the_galaxy_is_where_it_is() {
        for (ascension, declination, wanted, most) in [
            (192.859_48, 27.128_25, DVec3::Z, 1e-10),
            (266.405_10, -28.936_17, DVec3::X, 2e-6),
        ] {
            let star = Star::new(ascension, declination, 0.0, 5000.0);
            let off = star.direction.distance(wanted);
            println!("{off:.1e} off");
            assert!(off < most);
        }
        let pole = Star::new(0.0, 90.0, 5.0, 5000.0);
        let along = libm::atan2(pole.direction.y, pole.direction.x).to_degrees();
        assert!((along - 122.931_92).abs() < 1e-4);
        assert!((pole.light - 0.01).abs() < 1e-15);
    }

    /// Every star is in the bucket of every direction close to it.
    #[test]
    fn buckets_hold_what_is_near() {
        let stars = Star::made_up(4000, 7);
        let (starts, list) = sorted(&stars);
        let bucket = |way: DVec3| {
            let size = way.abs();
            let (face, ahead, on) = if size.y >= size.x && size.y >= size.z {
                (2, way.y, [way.z, way.x])
            } else if size.z >= size.x {
                (4, way.z, [way.x, way.y])
            } else {
                (0, way.x, [way.y, way.z])
            };
            let cell = on.map(|part| {
                (((0.5 * part / ahead.abs() + 0.5) * BUCKETS as f64) as usize).min(BUCKETS - 1)
            });
            let face = face + usize::from(ahead < 0.0);
            (face * BUCKETS + cell[1]) * BUCKETS + cell[0]
        };
        for (index, star) in stars.iter().enumerate() {
            for step in 0..12 {
                let (sin, cos) = libm::sincos(f64::from(step));
                let side = star.direction.any_orthonormal_vector();
                let other = star.direction.cross(side);
                let near = star.direction + (side * sin + other * cos) * (0.999 * LARGEST);
                let place = bucket(near.normalize());
                let held = &list[starts[place] as usize..starts[place + 1] as usize];
                assert!(held.contains(&(index as u32)));
            }
        }
        println!("{} entries for {} stars", list.len(), stars.len());
        assert!(list.len() < 8 * stars.len());
    }
}
