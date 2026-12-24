//! The Earth's air: how much light gets through it, how bright it is itself, and the light that it
//! bends into the shadow behind the Earth, which makes the eclipsed Moon red.
//!
//! The numbers of the air are those of Bruneton and Neyret (2008) and Hillaire (2020), for red,
//! green and blue light of 680, 550 and 440 nm. The light of the sky after the first scattering is
//! Hillaire's approximation, "A Scalable and Production Ready Sky and Atmosphere Rendering
//! Technique" (EGSR 2020). The light in the shadow is computed as in Link's theory of lunar
//! eclipses (see Vollmer and Gedzelman 2008, "Simulating irradiance during lunar eclipses").

use std::f64::consts::{PI, TAU};
use std::sync::LazyLock;

use ferron_core::glam::DVec3;
use ferron_photons::volume::spectrum::{SAMPLES, Spectrum, develop};

use super::bodies::RADII;
use crate::solar::{BODY_EARTH, BODY_SUN};

/// Height in km above which there is no air.
pub const TOP: f64 = 100.0;
/// Radius of the Earth here, in km. Heights count from the real ground, which isn't as round.
pub(crate) const GROUND: f64 = RADII[BODY_EARTH][0];

/// Red, green and blue.
pub type Rgb = [f64; 3];

/// Light scattered by the molecules of the air at the ground, per km.
pub(crate) const MOLECULES: Rgb = [5.802e-3, 13.558e-3, 33.1e-3];
/// The height over which there is less of them by a factor of e, in km.
pub(crate) const MOLECULES_HEIGHT: f64 = 8.0;
/// Light scattered by haze at the ground, per km, and swallowed by it.
pub(crate) const HAZE: f64 = 3.996e-3;
pub(crate) const HAZE_SWALLOWS: f64 = 4.4e-4;
pub(crate) const HAZE_HEIGHT: f64 = 1.2;
/// Light swallowed by ozone where it is densest, at 25 km.
pub(crate) const OZONE: Rgb = [0.650e-3, 1.881e-3, 0.085e-3];
/// How much of the light the ground throws back, on average.
const GROUND_BRIGHTNESS: f64 = 0.3;
/// By how much the air at the ground slows light down: refractive index minus 1.
pub(crate) const SLOWS: f64 = 2.93e-4;

/// What the air at a height does to light, per km: scattered by molecules, by haze, and lost
/// altogether.
fn air_at(height: f64) -> (Rgb, f64, Rgb) {
    let height = height.max(0.0);
    let molecules = libm::exp(-height / MOLECULES_HEIGHT);
    let haze = libm::exp(-height / HAZE_HEIGHT);
    let ozone = (1.0 - (height - 25.0).abs() / 15.0).max(0.0);
    let scattered = MOLECULES.map(|m| m * molecules);
    let lost =
        std::array::from_fn(|c| scattered[c] + (HAZE + HAZE_SWALLOWS) * haze + OZONE[c] * ozone);
    (scattered, HAZE * haze, lost)
}

/// Distance to the end of the air, or to the ground if that is closer.
fn way_out(radius: f64, up: f64) -> (f64, bool) {
    let along = radius * up;
    let ground = along * along - radius * radius + GROUND * GROUND;
    if up < 0.0 && ground > 0.0 {
        return ((-along - libm::sqrt(ground)).max(0.0), true);
    }
    let top = GROUND + TOP;
    let far = along * along - radius * radius + top * top;
    ((-along + libm::sqrt(far.max(0.0))).max(0.0), false)
}

/// Columns and rows of the table of what gets through the air.
pub(crate) const THROUGH: [usize; 2] = [128, 48];
/// Columns and rows of the table of light that was scattered more than once.
pub(crate) const AGAIN: [usize; 2] = [32, 32];
/// Length of the table of the sky's light on the ground.
pub(crate) const SKY: usize = 64;

/// Tables of the air, for the shader.
pub(crate) struct Tables {
    /// How much of the sunlight arrives, by the height and the angle to the Sun.
    pub through: Vec<Rgb>,
    /// Light that comes from all sides after more than one scattering, for sunlight of 1.
    pub again: Vec<Rgb>,
    /// Light of the whole sky on flat ground, by the height of the Sun, for sunlight of 1.
    pub sky: Vec<Rgb>,
}

/// The tables. They are made once, which takes about a tenth of a second.
pub(crate) fn tables() -> &'static Tables {
    static TABLES: LazyLock<Tables> = LazyLock::new(Tables::new);
    &TABLES
}

/// Distance to the horizon and the largest one, for the coordinates of `through`.
fn horizon(radius: f64) -> [f64; 2] {
    let top = GROUND + TOP;
    [
        libm::sqrt((radius * radius - GROUND * GROUND).max(0.0)),
        libm::sqrt(top * top - GROUND * GROUND),
    ]
}

/// Look up a table with rows of the given width. Both coordinates are from 0 to 1.
fn look_up(table: &[Rgb], [width, height]: [usize; 2], x: f64, y: f64) -> Rgb {
    let x = x.clamp(0.0, 1.0) * (width - 1) as f64;
    let y = y.clamp(0.0, 1.0) * (height - 1) as f64;
    let (i, j) = (
        (x as usize).min(width.saturating_sub(2)),
        (y as usize).min(height.saturating_sub(2)),
    );
    let (u, v) = (x - i as f64, y - j as f64);
    let at = |i: usize, j: usize| table[(j.min(height - 1)) * width + i.min(width - 1)];
    let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
    std::array::from_fn(|k| {
        (a[k] * (1.0 - u) + b[k] * u) * (1.0 - v) + (c[k] * (1.0 - u) + d[k] * u) * v
    })
}

/// The angle to the Sun as a coordinate of `again` and `sky`: finest at the horizon.
fn sun_column(up: f64) -> f64 {
    0.5 + 0.5 * up.signum() * libm::sqrt(up.abs())
}

fn sun_of_column(x: f64) -> f64 {
    let side = 2.0 * x - 1.0;
    side * side.abs()
}

impl Tables {
    fn new() -> Self {
        let mut tables = Self {
            through: Vec::with_capacity(THROUGH[0] * THROUGH[1]),
            again: Vec::new(),
            sky: Vec::new(),
        };
        for j in 0..THROUGH[1] {
            let [_, widest] = horizon(GROUND);
            let away = widest * j as f64 / (THROUGH[1] - 1) as f64;
            let radius = libm::sqrt(away * away + GROUND * GROUND);
            let (shortest, longest) = (GROUND + TOP - radius, away + widest);
            for i in 0..THROUGH[0] {
                let x = i as f64 / (THROUGH[0] - 1) as f64;
                let way = shortest + x * (longest - shortest);
                let up = if way <= 0.0 {
                    1.0
                } else {
                    (widest * widest - away * away - way * way) / (2.0 * radius * way)
                };
                tables
                    .through
                    .push(dimmed(radius, up.clamp(-1.0, 1.0), way));
            }
        }
        tables.again = tables.light_from_all_sides();
        tables.sky = (0..SKY)
            .map(|i| tables.light_on_the_ground(sun_of_column(i as f64 / (SKY - 1) as f64)))
            .collect();
        tables
    }

    /// How much sunlight arrives at a height, with the Sun at an angle whose cosine to straight up
    /// is `up`.
    pub fn through(&self, height: f64, up: f64) -> Rgb {
        let radius = GROUND + height.clamp(0.0, TOP);
        let (way, ground) = way_out(radius, up);
        if ground {
            return [0.0; 3];
        }
        let [away, widest] = horizon(radius);
        let (shortest, longest) = (GROUND + TOP - radius, away + widest);
        look_up(
            &self.through,
            THROUGH,
            (way - shortest) / (longest - shortest),
            away / widest,
        )
    }

    /// Hillaire's sum of all scatterings from the second one on, for each height and angle.
    fn light_from_all_sides(&self) -> Vec<Rgb> {
        let row = |j: usize| -> Vec<Rgb> {
            let height = TOP * (j as f64 + 0.5) / AGAIN[1] as f64;
            (0..AGAIN[0])
                .map(|i| self.second(height, sun_of_column(i as f64 / (AGAIN[0] - 1) as f64)))
                .collect()
        };
        let mut rows = vec![Vec::new(); AGAIN[1]];
        std::thread::scope(|scope| {
            for (chunk, part) in rows.chunks_mut(8).enumerate() {
                let row = &row;
                scope.spawn(move || {
                    for (k, place) in part.iter_mut().enumerate() {
                        *place = row(chunk * 8 + k);
                    }
                });
            }
        });
        rows.concat()
    }

    fn second(&self, height: f64, up: f64) -> Rgb {
        let radius = GROUND + height;
        let sun = DVec3::new(libm::sqrt((1.0 - up * up).max(0.0)), 0.0, up);
        let (mut light, mut again) = ([0.0; 3], [0.0; 3]);
        const SIDES: usize = 64;
        for side in 0..SIDES {
            let along = on_a_ball(side, SIDES);
            let (way, ground) = way_out(radius, along.z);
            let steps = 20;
            let length = way / f64::from(steps);
            let mut left = [1.0; 3];
            let start = DVec3::Z * radius;
            for step in 0..steps {
                let place = start + along * (length * (f64::from(step) + 0.5));
                let away = place.length();
                let (molecules, haze, lost) = air_at(away - GROUND);
                let sunlight = self.through(away - GROUND, place.dot(sun) / away);
                for c in 0..3 {
                    let scattered = molecules[c] + haze;
                    let kept = libm::exp(-lost[c] * length);
                    let share = left[c] * scattered * (1.0 - kept) / lost[c].max(1e-12);
                    // The same in all directions: 1 / 4π of it.
                    light[c] += share * sunlight[c] / (4.0 * PI);
                    again[c] += share;
                    left[c] *= kept;
                }
            }
            if ground {
                let place = (start + along * way).normalize();
                let up = place.dot(sun);
                let sunlight = self.through(0.0, up);
                for c in 0..3 {
                    light[c] += left[c] * sunlight[c] * up.max(0.0) * GROUND_BRIGHTNESS / PI;
                }
            }
        }
        std::array::from_fn(|c| {
            let (light, again) = (light[c] / SIDES as f64, again[c] / SIDES as f64);
            light / (1.0 - again)
        })
    }

    /// Light that was scattered more than once.
    fn again(&self, height: f64, up: f64) -> Rgb {
        let y = (height / TOP * AGAIN[1] as f64 - 0.5) / (AGAIN[1] - 1) as f64;
        look_up(&self.again, AGAIN, sun_column(up), y)
    }

    /// Radiance of the sky from the ground, for sunlight of 1.
    pub fn sky_from_ground(&self, along: DVec3, sun: DVec3) -> Rgb {
        let start = DVec3::Z * (GROUND + 0.01);
        let (way, _) = way_out(start.z, along.z);
        let steps = 32;
        let cos = along.dot(sun);
        let by_molecules = 3.0 / (16.0 * PI) * (1.0 + cos * cos);
        let by_haze = haze_phase(cos);
        let (mut left, mut light) = ([1.0; 3], [0.0; 3]);
        let mut before = 0.0;
        for step in 1..=steps {
            // Denser steps at the start, where the air is.
            let part = f64::from(step) / f64::from(steps);
            let now = way * part * part;
            let (length, middle) = (now - before, 0.5 * (now + before));
            before = now;
            let place = start + along * middle;
            let away = place.length();
            let height = away - GROUND;
            let up = place.dot(sun) / away;
            let (molecules, haze, lost) = air_at(height);
            let (sunlight, again) = (self.through(height, up), self.again(height, up));
            for c in 0..3 {
                let kept = libm::exp(-lost[c] * length);
                let source = sunlight[c] * (molecules[c] * by_molecules + haze * by_haze)
                    + again[c] * (molecules[c] + haze);
                light[c] += left[c] * source * (1.0 - kept) / lost[c].max(1e-12);
                left[c] *= kept;
            }
        }
        light
    }

    fn light_on_the_ground(&self, up: f64) -> Rgb {
        let sun = DVec3::new(libm::sqrt((1.0 - up * up).max(0.0)), 0.0, up);
        let mut sum = [0.0; 3];
        const SIDES: usize = 128;
        for side in 0..SIDES {
            let along = on_a_ball(side, SIDES);
            if along.z > 0.0 {
                let light = self.sky_from_ground(along, sun);
                for c in 0..3 {
                    sum[c] += light[c] * along.z * 4.0 * PI / SIDES as f64;
                }
            }
        }
        sum
    }
}

/// How haze spreads light (Cornette and Shanks 1992, with a mean cosine of 0.8).
fn haze_phase(cos: f64) -> f64 {
    const G: f64 = 0.8;
    let below = 1.0 + G * G - 2.0 * G * cos;
    3.0 / (8.0 * PI) * (1.0 - G * G) * (1.0 + cos * cos)
        / ((2.0 + G * G) * below * libm::sqrt(below))
}

/// Points spread evenly over a ball, as on a sunflower.
fn on_a_ball(index: usize, count: usize) -> DVec3 {
    let z = 1.0 - (2.0 * index as f64 + 1.0) / count as f64;
    let around = index as f64 * PI * (3.0 - 5.0_f64.sqrt());
    let (sin, cos) = libm::sincos(around);
    let wide = libm::sqrt(1.0 - z * z);
    DVec3::new(cos * wide, sin * wide, z)
}

/// What is left of light on its way out.
fn dimmed(radius: f64, up: f64, way: f64) -> Rgb {
    let steps = 200;
    let length = way / f64::from(steps);
    let mut lost = [0.0; 3];
    for step in 0..steps {
        let t = length * (f64::from(step) + 0.5);
        let height = libm::sqrt(radius * radius + t * t + 2.0 * radius * up * t) - GROUND;
        let (_, _, here) = air_at(height);
        for c in 0..3 {
            lost[c] += here[c] * length;
        }
    }
    lost.map(|lost| libm::exp(-lost))
}

/// How bright the Sun's disc is at a distance from its middle, in parts of its radius, against its
/// middle. This is the power law of Hestroffer and Magnan (1998) at 640, 550 and 450 nm.
pub(crate) const LIMB: Rgb = [0.433, 0.508, 0.626];

/// How much a ray that passes the ground at a height is bent, in radians, by the time it has left
/// the air again.
pub fn bent(height: f64) -> f64 {
    let height = height.max(0.0);
    SLOWS
        * libm::sqrt(TAU * (GROUND + height) / MOLECULES_HEIGHT)
        * libm::exp(-height / MOLECULES_HEIGHT)
}

/// Dust from volcanoes, between 16 and 24 km, as its optical depth for light from straight above.
/// It is 0.005 in clean years and was 0.15 after the eruption of Pinatubo in 1991, which made the
/// eclipse of December 1992 very dark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dust(pub f64);

impl Default for Dust {
    fn default() -> Self {
        Self(0.005)
    }
}

/// How strongly ozone swallows light from 400 to 700 nm, every 20 nm, in 1e-22 cm² (Serdyuchenko
/// and others 2014, at 223 K).
const OZONE_BY_COLOUR: [f64; 16] = [
    0.10, 0.41, 1.20, 2.90, 6.22, 11.81, 18.62, 29.17, 38.80, 45.34, 48.62, 40.22, 29.36, 20.41,
    13.36, 8.39,
];

/// The colour of sunlight of one wavelength, for each sample of a [`Spectrum`]. All of them
/// together are white.
static COLOURS: LazyLock<[Rgb; SAMPLES]> = LazyLock::new(|| {
    let sun = Spectrum::glow(5772.0);
    let white = develop(sun.xyz()) / sun.xyz().y;
    std::array::from_fn(|sample| {
        let mut one = Spectrum::new(|_| 0.0);
        one.0[sample] = sun.0[sample];
        (white * one.xyz()).to_array()
    })
});

/// What gets through of light that passes the ground at a height and leaves the air again. It is
/// computed for each wavelength, because the reds that are left look orange together.
///
/// Clouds are a guess: they stop nine of ten rays below 4 km and none above 12.
pub fn past_the_earth(height: f64, dust: Dust) -> Rgb {
    if height < 0.0 {
        return [0.0; 3];
    }
    if height > TOP {
        return [1.0; 3];
    }
    let radius = GROUND + height;
    let way = way_out(radius, 0.0).0;
    // How much of everything is on the way, as km at the height where it is densest.
    let steps = 200;
    let length = way / f64::from(steps);
    let [mut molecules, mut haze, mut ozone] = [0.0; 3];
    for step in 0..steps {
        let along = length * (f64::from(step) + 0.5);
        let height = libm::sqrt(radius * radius + along * along) - GROUND;
        molecules += 2.0 * length * libm::exp(-height / MOLECULES_HEIGHT);
        haze += 2.0 * length * libm::exp(-height / HAZE_HEIGHT);
        ozone += 2.0 * length * (1.0 - (height - 25.0).abs() / 15.0).max(0.0);
    }
    let layer = {
        let through = |edge: f64| {
            let edge = GROUND + edge;
            libm::sqrt((edge * edge - radius * radius).max(0.0))
        };
        2.0 * (through(24.0) - through(16.0)) / 8.0 * dust.0
    };
    let clear = ((height - 4.0) / 8.0).clamp(0.0, 1.0) * 0.9 + 0.1;
    let mut colour = [0.0; 3];
    for (sample, part) in COLOURS.iter().enumerate() {
        let nanometres = Spectrum::wavelength(sample);
        let place = ((nanometres - 400.0) / 20.0).clamp(0.0, 14.999);
        let (below, above) = (
            OZONE_BY_COLOUR[place as usize],
            OZONE_BY_COLOUR[place as usize + 1],
        );
        let swallows = OZONE[1] / 33.98 * (below + (above - below) * place.fract());
        let scatters = MOLECULES[1] * libm::pow(550.0 / nanometres, 4.08);
        let lost = scatters * molecules + swallows * ozone + (HAZE + HAZE_SWALLOWS) * haze + layer;
        let left = libm::exp(-lost) * clear;
        for c in 0..3 {
            colour[c] += part[c] * left;
        }
    }
    colour
}

/// Entries of [`past_table`].
pub(crate) const PAST: usize = 160;

/// [`past_the_earth`] from the ground to [`TOP`].
pub(crate) fn past_table(dust: Dust) -> Vec<Rgb> {
    (0..PAST)
        .map(|i| {
            let height = TOP * i as f64 / (PAST - 1) as f64;
            past_the_earth(height, dust).map(|part| part.max(0.0))
        })
        .collect()
}

/// The Earth's shadow at the distance of the Moon.
pub struct Shadow {
    /// How far the table goes from the middle of the shadow, in km.
    pub reach: f64,
    /// How much of the sunlight there is, from the middle to `reach`.
    pub light: Vec<Rgb>,
}

/// Entries of [`Shadow::light`].
pub const SHADOW: usize = 192;

impl Shadow {
    /// The light behind the Earth: straight from the parts of the Sun that one sees from there,
    /// and bent around the Earth by its air.
    ///
    /// Distances are from the Earth to the Sun and from the Earth to the Moon, in km.
    pub fn new(sun: f64, moon: f64, dust: Dust) -> Self {
        // A ray that comes from the middle of the Sun and passes the middle of the Earth at a
        // distance r arrives this far from the middle of the shadow. Those from the rest of the
        // disc make a small picture of the Sun around it.
        let spread = 1.0 + moon / sun;
        let picture = RADII[BODY_SUN][0] * moon / sun;
        let reach = GROUND * spread + picture + 100.0;
        // Rings of light, by where they land and how much there is in them.
        let mut rings: Vec<(f64, Rgb)> = Vec::new();
        let mut add = |height: f64, thick: f64| {
            let radius = GROUND + height;
            let lands = (radius * spread - bent(height) * moon).abs();
            let light = TAU * radius * thick * spread * spread;
            rings.push((lands, past_the_earth(height, dust).map(|part| part * light)));
        };
        const FINE: usize = 400;
        for i in 0..FINE {
            let thick = TOP / FINE as f64;
            add((i as f64 + 0.5) * thick, thick);
        }
        let wide = reach + 2.0 * picture - GROUND;
        const COARSE: usize = 240;
        for i in 0..COARSE {
            let thick = (wide - TOP) / COARSE as f64;
            add(TOP + (i as f64 + 0.5) * thick, thick);
        }
        // The picture of the Sun, so that all of it together is 1.
        const FINENESS: usize = 512;
        let disc: Vec<Rgb> = (0..=FINENESS)
            .map(|i| {
                let part = i as f64 / FINENESS as f64;
                let cos = libm::sqrt((1.0 - part * part).max(0.0));
                LIMB.map(|power| libm::pow(cos, power) * (power + 2.0) / (TAU * picture * picture))
            })
            .collect();
        let at = |away: f64| -> Rgb {
            let x = away / picture * FINENESS as f64;
            match (disc.get(x as usize), disc.get(x as usize + 1)) {
                (Some(a), Some(b)) => std::array::from_fn(|c| a[c] + (b[c] - a[c]) * x.fract()),
                _ => [0.0; 3],
            }
        };
        let light = |i: usize| -> Rgb {
            let here = reach * i as f64 / (SHADOW - 1) as f64;
            let mut sum = [0.0; 3];
            for (lands, light) in &rings {
                if (lands - here).abs() > picture {
                    continue;
                }
                const AROUND: usize = 96;
                // Only the part of the ring from where the picture reaches this place.
                let most = {
                    let cos = (lands * lands + here * here - picture * picture)
                        / (2.0 * lands * here).max(1e-9);
                    libm::acos(cos.clamp(-1.0, 1.0))
                };
                let mut mean = [0.0; 3];
                for k in 0..AROUND {
                    let angle = most * (k as f64 + 0.5) / AROUND as f64;
                    let away = lands * lands + here * here - 2.0 * lands * here * libm::cos(angle);
                    let part = at(libm::sqrt(away.max(0.0)));
                    for c in 0..3 {
                        mean[c] += part[c];
                    }
                }
                for c in 0..3 {
                    sum[c] += light[c] * mean[c] / AROUND as f64 * most / PI;
                }
            }
            // Deep red is more than a screen can show.
            sum.map(|part| part.max(0.0))
        };
        let mut table = vec![[0.0; 3]; SHADOW];
        std::thread::scope(|scope| {
            for (chunk, part) in table.chunks_mut(24).enumerate() {
                let light = &light;
                scope.spawn(move || {
                    for (k, place) in part.iter_mut().enumerate() {
                        *place = light(chunk * 24 + k);
                    }
                });
            }
        });
        Self {
            reach,
            light: table,
        }
    }

    /// How much sunlight there is at a distance from the middle of the shadow in km.
    pub fn at(&self, away: f64) -> Rgb {
        if away >= self.reach {
            return [1.0; 3];
        }
        look_up(&self.light, [SHADOW, 1], away / self.reach, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Straight up, the air lets through what its columns say.
    #[test]
    fn light_gets_through_the_air() {
        let tables = tables();
        let straight = tables.through(0.0, 1.0);
        for c in 0..3 {
            let depth = MOLECULES[c] * MOLECULES_HEIGHT
                + (HAZE + HAZE_SWALLOWS) * HAZE_HEIGHT
                + OZONE[c] * 15.0;
            let known = libm::exp(-depth);
            assert!(
                (straight[c] - known).abs() < 1e-3,
                "{} {known}",
                straight[c]
            );
        }
        // The setting Sun is red.
        let low = tables.through(0.0, 0.01);
        println!("overhead {straight:.3?}, at the horizon {low:.4?}");
        assert!(low[0] > 10.0 * low[1] / 3.0 && low[1] > 10.0 * low[2]);
        assert_eq!(tables.through(0.0, -0.1), [0.0; 3]);
    }

    /// With the Sun high, the sky is blue, and gives a tenth to a fifth of the light on the ground.
    #[test]
    fn the_sky_is_blue() {
        let tables = tables();
        let sun = DVec3::new(0.6, 0.0, 0.8);
        let sky = tables.sky_from_ground(DVec3::new(-0.5, 0.0, libm::sqrt(0.75)), sun);
        assert!(sky[2] > 2.0 * sky[0], "{sky:?}");
        let ground = look_up(&tables.sky, [SKY, 1], sun_column(0.8), 0.0);
        let direct = tables.through(0.0, 0.8)[1] * 0.8;
        let part = ground[1] / (ground[1] + direct);
        println!("the sky gives {part:.3} of the light on the ground");
        assert!((0.08..0.25).contains(&part));
    }

    /// The Sun on the horizon is lifted by 34 minutes of arc (Allen's Astrophysical Quantities).
    /// A ray that leaves the air again is bent twice that.
    #[test]
    fn air_bends_light() {
        let minutes = bent(0.0).to_degrees() * 60.0;
        println!("bent by {minutes:.1} minutes of arc");
        assert!((minutes / 68.0 - 1.0).abs() < 0.05);
    }

    #[test]
    fn the_shadow_is_red_and_as_large_as_it_should_be() {
        let (sun, moon) = (1.496e8, 3.844e5);
        let start = std::hint::black_box(Shadow::new(sun, moon, Dust::default()));
        // Outside of the shadow there is all of the light. At the edge of the half shadow it is
        // still all of it, at the edge of the full shadow almost nothing.
        let edge = RADII[BODY_SUN][0] * moon / sun;
        let (half, full) = (
            GROUND * (1.0 + moon / sun) + edge,
            GROUND * (1.0 + moon / sun) - edge,
        );
        assert!((start.at(half + 60.0)[1] - 1.0).abs() < 0.01);
        // Half way in, half of the Sun is covered.
        let middle = start.at(0.5 * (half + full));
        println!(
            "half way {middle:.3?}, middle {:?}",
            start.at(0.0).map(|part| format!("{part:.1e}"))
        );
        assert!((middle[1] - 0.5).abs() < 0.03, "{middle:?}");
        // The Moon gets darker by 10 to 14 magnitudes in the middle, and red.
        let [red, green, blue] = start.at(0.0);
        assert!((1e-6..1e-4).contains(&red), "{red}");
        assert!(red > 5.0 * green && green >= blue);
        // Dust makes it darker.
        let dusty = Shadow::new(sun, moon, Dust(0.15));
        assert!(dusty.at(0.0)[0] < 0.3 * red);

        // Where brightness changes most (on the scale of the eye) is the edge that people see and
        // time. It lies outside of the edge that the Earth without air would have, by 1/85 of the
        // Earth's radius (Danjon) or 87 km as measured from craters (Herald and Sinnott 2014).
        let mut steepest = (0.0, 0.0);
        for step in 0..600 {
            let at = full - 300.0 + f64::from(step);
            let light = |at: f64| libm::log(start.at(at)[1] + start.at(at)[0]);
            let slope = light(at + 15.0) - light(at - 15.0);
            if slope > steepest.0 {
                steepest = (slope, at);
            }
        }
        let larger = steepest.1 - full;
        println!("the shadow is {larger:.0} km larger than without air");
        assert!((40.0..140.0).contains(&larger), "{larger}");
    }
}
