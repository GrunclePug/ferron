//! The sky, worked out from what the air is made of.
//!
//! [`Air::new`] follows sunlight through the air once, for every height of the Sun, and keeps the result in
//! tables. [`Air::sky`] mixes them for a moment, which takes a small part of a millisecond, so a game can move
//! the Sun in every frame. How it works and how right it is stands in `docs/design.md`.

mod almanac;
mod clouds;
mod dome;
#[cfg(test)]
mod follow;
mod gases;
mod haze;
mod night;
mod orders;
mod waves;

use std::f32::consts::PI;
use std::num::NonZero;

use glam::Vec3;

pub use almanac::{Moment, Moon, Place};
pub use clouds::Clouds;
pub use haze::HazeKind;

use dome::{Beam, Dome, Spread};
use gases::{AIR, Columns, Contents, GROUND, Gases, HAZE, HIGH, OZONES, SUN};
use haze::Drops;
use night::Beyond;
use orders::{Detail, Orders};
use waves::{Nodes, WAVES, Waves, settle};

use crate::{Bands, Sky, Sun};

/// What the air is like.
#[derive(Clone, Debug, PartialEq)]
pub struct AirKind {
    /// What haze is made of.
    pub haze: HazeKind,
    /// How much haze there is, over the usual amount for its kind.
    pub haziness: f32,
    /// Ozone in Dobson units. There are 250 over the equator and up to 450 in the north in spring. It takes
    /// orange light, and makes the sky blue after sunset.
    pub ozone: f32,
    /// How much light the ground sends back, on average over many kilometres.
    pub ground: Bands,
    /// Heights of the eye above the sea in metres, growing, for which to make tables. Between them, the sky is
    /// mixed.
    pub heights: Vec<f32>,
    /// How many pixels the map of the sky has on each side. The map is folded along its middle lines, so an odd
    /// number is better: then the folds go through the middles of pixels, and don't show.
    pub side: u32,
    /// How many threads may work on the tables. All, if there is no number.
    pub threads: Option<NonZero<usize>>,
}

impl Default for AirKind {
    fn default() -> Self {
        Self {
            haze: HazeKind::Usual,
            haziness: 1.0,
            ozone: 300.0,
            // Grass and fields.
            ground: Bands::of_colour([0.11, 0.13, 0.06]),
            heights: vec![0.0],
            side: 65,
            threads: None,
        }
    }
}

/// Tables from which the sky of any moment can be made.
#[derive(Clone, Debug)]
pub struct Air {
    kind: AirKind,
    levels: Vec<Level>,
    /// How haze scatters light into a pixel, and into a direction.
    spread: Spread,
    sharp: Spread,
    beyond: Beyond,
    /// Bands of moonlight over those of sunlight, if both are as bright.
    moon: [f32; 4],
    /// Bands of light from stars and dust, and of the air's own glow, for 1 cd/m².
    faint: [f32; 4],
    own: [f32; 4],
    ground: Bands,
    slab: clouds::Slab,
    cloud_spread: Spread,
    /// Light of the Sun at heights where clouds are, in km.
    beams: Vec<(f32, Beam)>,
}

/// Everything for one height of the eye.
#[derive(Clone, Debug)]
struct Level {
    dome: Dome,
    beam: Beam,
    pixels: Vec<Pixel>,
    rows: Vec<(u32, f32)>,
}

/// A pixel of the map.
#[derive(Clone, Debug)]
struct Pixel {
    towards: Vec3,
    /// Its angle around, from the south over the east.
    around: f32,
    /// Its rows in the tables of the sky with their weights: where they begin in `Level::rows`, and how many.
    rows: (u32, u32),
    /// Directions within it, if one isn't enough to see small clouds.
    looks: Vec<Vec3>,
    /// The angle of its middle over the horizon in radians.
    over: f32,
    /// How deep molecules with ozone, and haze are in this direction, for each band.
    air: [f32; 4],
    haze: [f32; 4],
    /// The part of light from beyond the air that gets here.
    clear: [f32; 4],
    /// How much brighter the air's own glow is here than straight up, as it gets here.
    own: f32,
    /// How much light from here adds to the light on flat ground.
    falls: f32,
}

impl Air {
    /// Work out how light goes through some kind of air. This takes about a second of work, shared by the
    /// threads.
    pub fn new(kind: AirKind) -> Self {
        let nodes = Nodes::default();
        let threads = kind.threads.unwrap_or_else(|| Detail::default().threads);
        let haze = Drops::haze(kind.haze, &nodes);
        let contents = Contents {
            haze: haze.usual * f64::from(kind.haziness.max(0.0)),
            haze_height: kind.haze.height(),
            high: 0.018,
            ozone: f64::from(kind.ozone.max(0.0)),
            bends: true,
        };
        let gases = Gases::new(nodes, &contents, haze, Drops::high(&Nodes::default()));
        let columns = Columns::new(&gases, threads);
        let ground: Waves = gases.nodes.map(|at| {
            let shares = crate::bands::shares(at);
            (0..4)
                .map(|band| shares[band] * f64::from(kind.ground.0[band].clamp(0.0, 1.0)))
                .sum()
        });
        let detail = Detail {
            threads,
            ..Detail::default()
        };
        let orders = Orders::new(&gases, &columns, &ground, &detail);
        let heights: Vec<f32> = if kind.heights.is_empty() {
            vec![0.0]
        } else {
            kind.heights.clone()
        };
        let side = kind.side.max(1);
        let levels = heights
            .iter()
            .map(|metres| {
                let height = f64::from(metres.clamp(0.0, 90_000.0)) * 1e-3;
                let dome = Dome::new(&gases, &columns, &orders.all, &ground, height, threads);
                let (pixels, rows) = pixels(&gases, &columns, &dome, side);
                Level {
                    beam: Beam::new(&gases, &columns, height),
                    pixels,
                    rows,
                    dome,
                }
            })
            .collect();
        // Moonlight is redder than sunlight: its B-V is 0.92, and that of the Sun 0.65 (Allen 1973). Stars
        // are about as red as that together.
        let redder = gases.nodes.map(|at| 1.0 + (at - 555.0) * 0.0019);
        let of_one = |light: Waves| {
            let bands = gases.nodes.bands(&light);
            let all = Bands(bands).luminance();
            bands.map(|band| band / all)
        };
        let white = of_one([1.0; WAVES]);
        let red = of_one(redder);
        // The glow of the air is mostly a green line at 558 nm, some sodium, and red bands.
        let own = of_one(gases.nodes.map(|at| {
            let line = |to: f64| libm::exp(-libm::pow((at - to) / 14.0, 2.0));
            0.35 + 1.6 * line(558.0) + 0.7 * line(589.0) + if at > 610.0 { 0.9 } else { 0.0 }
        }));
        let slab = clouds::Slab::new();
        Self {
            sharp: Spread::new(&gases.haze.glow_550, 0.001),
            spread: Spread::new(&gases.haze.glow_550, 2.0 / f64::from(side)),
            levels,
            beyond: Beyond::new(),
            moon: std::array::from_fn(|i| red[i] / white[i]),
            faint: red,
            own,
            ground: kind.ground,
            cloud_spread: slab.spread(2.0 / f64::from(side)),
            slab,
            beams: [0.0, 1.0, 2.0, 4.0, 8.0, 14.0]
                .into_iter()
                .map(|height| (height as f32, Beam::new(&gases, &columns, height)))
                .collect(),
            kind,
        }
    }

    /// What it was made from.
    pub fn kind(&self) -> &AirKind {
        &self.kind
    }

    /// The Sun as one sees it from a height in metres: where, how bright, and how large. There is none when
    /// all of it is below the horizon.
    pub fn sun(&self, moment: &Moment, height: f32) -> Option<Sun> {
        let near = 1.0 / moment.sun_far.max(0.01);
        self.lamp(moment.sun, height, [near * near; 4], SUN as f32 * near)
    }

    /// The Moon as a lamp. All of its disc is as bright as its lit part is on average, because a [`Sun`] is an
    /// even disc.
    pub fn moon(&self, moment: &Moment, height: f32) -> Option<Sun> {
        let moon = moment.moon?;
        self.lamp(
            moon.towards,
            height,
            self.moon
                .map(|part| part * moonlight(&moon, moment.sun_far)),
            1737.4 / moon.far,
        )
    }

    fn lamp(&self, towards: Vec3, height: f32, scale: [f32; 4], radius: f32) -> Option<Sun> {
        let (i, share) = self.level(height);
        let over = libm::asinf(towards.y.clamp(-1.0, 1.0));
        let (mut light, mut seen) = self.levels[i].beam.at(over);
        if share > 0.0 {
            let (more, higher) = self.levels[i + 1].beam.at(over);
            for (light, more) in light.iter_mut().zip(more) {
                *light += (more - *light) * share;
            }
            seen += (higher - seen) * share;
        }
        let light = settle(std::array::from_fn(|i| light[i] * scale[i]));
        if light.luminance() <= 0.0 {
            return None;
        }
        let flat = Vec3::new(towards.x, 0.0, towards.z).normalize_or(Vec3::X);
        let (up, side) = libm::sincosf(seen);
        Some(Sun {
            towards: flat * side + Vec3::Y * up,
            light,
            radius,
        })
    }

    /// Light of the Sun at the nearest height in km for which it is known.
    fn beam_at(&self, height: f32) -> &Beam {
        let i = self
            .beams
            .partition_point(|(at, _)| *at < height)
            .min(self.beams.len() - 1);
        let nearer = i > 0 && height - self.beams[i - 1].0 < self.beams[i].0 - height;
        &self.beams[if nearer { i - 1 } else { i }].1
    }

    /// Between which two levels a height is.
    fn level(&self, height: f32) -> (usize, f32) {
        let height = f64::from(height) * 1e-3;
        let i = self
            .levels
            .partition_point(|level| level.dome.height <= height)
            .clamp(1, self.levels.len())
            - 1;
        match self.levels.get(i + 1) {
            Some(next) => {
                let from = self.levels[i].dome.height;
                (
                    i,
                    ((height - from) / (next.dome.height - from)).clamp(0.0, 1.0) as f32,
                )
            }
            None => (i, 0.0),
        }
    }

    /// The sky without clouds from a height in metres, with the Sun or the Moon, whichever is brighter.
    pub fn sky(&self, moment: &Moment, height: f32) -> Sky {
        self.sky_with(moment, height, None)
    }

    /// The same with clouds.
    pub fn sky_with(&self, moment: &Moment, height: f32, clouds: Option<&Clouds>) -> Sky {
        let (i, share) = self.level(height);
        let mut pixels = self.map(&self.levels[i], moment);
        if share > 0.0 {
            for (pixel, more) in pixels.iter_mut().zip(self.map(&self.levels[i + 1], moment)) {
                for (pixel, more) in pixel.iter_mut().zip(more) {
                    *pixel += (more - *pixel) * share;
                }
            }
        }
        let (sun, moon) = (self.sun(moment, height), self.moon(moment, height));
        let bright = |lamp: &Option<Sun>| lamp.map_or(0.0, |lamp| lamp.light.luminance());
        let by_moon = bright(&moon) > bright(&sun);
        let mut lamp = if by_moon { moon } else { sun };
        if let Some(clouds) = clouds {
            // Clouds are lit after the Sun has set for the eye.
            let near = 1.0 / moment.sun_far.max(0.01);
            let (source, scale) = match moment.moon {
                Some(moon) if by_moon => {
                    let light = moonlight(&moon, moment.sun_far);
                    (moon.towards, self.moon.map(|part| part * light))
                }
                _ => (moment.sun, [near * near; 4]),
            };
            self.cover(
                clouds,
                &self.levels[i],
                &mut pixels,
                &mut lamp,
                source,
                scale,
            );
        }
        Sky {
            pixels: pixels.into_iter().map(settle).collect(),
            side: self.kind.side.max(1),
            sun: lamp,
        }
    }

    /// Light of the clear sky from one direction in cd/m², without the size of the map's pixels and without the
    /// disc of the Sun. Below the horizon, it is that of the ground.
    pub fn light_from(&self, moment: &Moment, height: f32, towards: Vec3) -> Bands {
        let level = &self.levels[self.level(height).0];
        let dip = level.dome.dip;
        let (row, share) = dome::row_of(libm::asinf(towards.y.clamp(-1.0, 1.0)) + dip, dip);
        let rows = [(row as u32, 1.0 - share), (row as u32 + 1, share)];
        let mut found = [0.0; 4];
        for (source, scale) in self.sources(moment) {
            let mixed = level.dome.mix(libm::asinf(source.y.clamp(-1.0, 1.0)));
            let turn = libm::atan2f(towards.x, towards.z) - libm::atan2f(source.x, source.z);
            let parts = mixed.at(&rows, PI - (turn.abs() - PI).abs());
            let haze = self.sharp.at(towards.dot(source));
            for (band, found) in found.iter_mut().enumerate() {
                *found += (parts[band] + parts[band + 4] * haze) * scale[band];
            }
        }
        settle(found)
    }

    /// What lights the air: directions, and how bright each band is over that of the Sun at its mean distance.
    fn sources(&self, moment: &Moment) -> Vec<(Vec3, [f32; 4])> {
        let near = 1.0 / moment.sun_far.max(0.01);
        let mut sources = Vec::new();
        let sun = libm::asinf(moment.sun.y.clamp(-1.0, 1.0));
        if sun > -0.4 {
            sources.push((moment.sun, [near * near; 4]));
        }
        if let Some(moon) = moment.moon {
            // By day it adds a millionth.
            let over = libm::asinf(moon.towards.y.clamp(-1.0, 1.0));
            if over > -0.3 && sun < 0.05 {
                let light = moonlight(&moon, moment.sun_far);
                sources.push((moon.towards, self.moon.map(|part| part * light)));
            }
        }
        sources
    }

    /// Light from every pixel of the map.
    fn map(&self, level: &Level, moment: &Moment) -> Vec<[f32; 4]> {
        let mut found = vec![[0.0; 4]; level.pixels.len()];
        for (towards, scale) in self.sources(moment) {
            let mixed = level.dome.mix(libm::asinf(towards.y.clamp(-1.0, 1.0)));
            let around = libm::atan2f(towards.x, towards.z);
            for (found, pixel) in found.iter_mut().zip(&level.pixels) {
                let turn = PI - ((pixel.around - around).abs() - PI).abs();
                let (first, count) = pixel.rows;
                let parts = mixed.at(&level.rows[first as usize..][..count as usize], turn);
                let haze = self.spread.at(pixel.towards.dot(towards));
                for (band, found) in found.iter_mut().enumerate() {
                    *found += (parts[band] + parts[band + 4] * haze) * scale[band];
                }
            }
        }
        if moment.sun.y < -0.05 {
            self.add_faint(level, moment, &mut found);
        }
        found
    }

    /// Add the light that is there without Sun and Moon.
    fn add_faint(&self, level: &Level, moment: &Moment, pixels: &mut [[f32; 4]]) {
        let to_stars = moment.stars.transpose();
        let sun = to_stars * moment.sun;
        let mut on_ground = [0.0; 4];
        let mut light: Vec<[f32; 4]> = level
            .pixels
            .iter()
            .map(|pixel| {
                if pixel.falls <= 0.0 {
                    return [0.0; 4];
                }
                let [dust, stars] = self.beyond.at(to_stars * pixel.towards, sun);
                let own = night::OWN as f32 * pixel.own;
                std::array::from_fn(|band| {
                    let light = (dust + stars) * self.faint[band] + own * self.own[band];
                    on_ground[band] += light * pixel.falls;
                    light
                })
            })
            .collect();
        // Of what the air scatters out of the way, about half still comes down, from everywhere evenly.
        for (light, pixel) in light.iter_mut().zip(&level.pixels) {
            for band in 0..4 {
                let even = on_ground[band] / PI;
                if pixel.falls > 0.0 {
                    light[band] =
                        light[band] * pixel.clear[band] + 0.5 * even * (1.0 - pixel.clear[band]);
                } else {
                    light[band] = even * self.ground.0[band] * 0.9;
                }
            }
        }
        for (pixel, light) in pixels.iter_mut().zip(light) {
            for (pixel, light) in pixel.iter_mut().zip(light) {
                *pixel += light;
            }
        }
    }
}

/// How bright moonlight is above the air, over sunlight at its mean distance.
fn moonlight(moon: &Moon, sun_far: f32) -> f32 {
    // The Moon's magnitude at its mean distance (Allen 1973), and how much brighter it gets within 7° of full
    // (Krisciunas and Schaefer 1991).
    let phase = f64::from(moon.phase).to_degrees();
    let size = -12.73 + 0.026 * phase + 4e-9 * libm::pow(phase, 4.0);
    let full = if phase < 7.0 {
        1.35 - 0.05 * phase
    } else {
        1.0
    };
    let far = 384_400.0 / f64::from(moon.far.max(1000.0));
    // The Sun has a magnitude of -26.75.
    let part = libm::pow(10.0, -0.4 * (size + 26.75)) * full * far * far;
    part as f32 / (sun_far * sun_far)
}

/// The directions of the map for an eye at a height, and their rows in the tables.
fn pixels(
    gases: &Gases,
    columns: &Columns,
    dome: &Dome,
    side: u32,
) -> (Vec<Pixel>, Vec<(u32, f32)>) {
    let place = |i: u32, part: f32| (i as f32 + part) / side as f32;
    let over = |towards: Vec3| libm::asinf(towards.y.clamp(-1.0, 1.0)) + dome.dip;
    let wide = 4.0 * PI / (side * side) as f32;
    let mut rows = Vec::new();
    let pixels = (0..side)
        .flat_map(|y| (0..side).map(move |x| (x, y)))
        .map(|(x, y)| {
            let towards = Sky::direction(place(x, 0.5), place(y, 0.5));
            // The sky changes fast near the horizon, so pixels there are the mean of many directions.
            let near = over(towards).abs() < 6.0 / side as f32;
            let within = |count: u32| {
                let count = if near { count } else { 1 };
                let part = move |i: u32| (i as f32 + 0.5) / count as f32;
                (0..count * count).map(move |i| {
                    Sky::direction(place(x, part(i % count)), place(y, part(i / count)))
                })
            };
            let first = rows.len();
            for look in within(12) {
                let share = if near { 1.0 / 144.0 } else { 1.0 };
                let (row, on) = dome::row_of(over(look), dome.dip);
                for (row, weight) in [(row, (1.0 - on) * share), (row + 1, on * share)] {
                    let row = row as u32;
                    match rows[first..].iter_mut().find(|(there, _)| *there == row) {
                        Some((_, sum)) => *sum += weight,
                        None => rows.push((row, weight)),
                    }
                }
            }
            let over = over(towards);
            let sums = columns.sums(dome.height, f64::from(over.max(0.0)));
            let depth = |kinds: &[usize]| -> [f32; 4] {
                let left = waves::exp(&std::array::from_fn(|wave| {
                    -kinds
                        .iter()
                        .map(|kind| sums[*kind] * gases.takes_all[*kind][wave])
                        .sum::<f32>()
                }));
                let (after, before) = (gases.nodes.bands(&left), gases.nodes.bands(&[1.0; WAVES]));
                std::array::from_fn(|i| -libm::logf((after[i] / before[i]).clamp(1e-20, 1.0)))
            };
            let (air, haze) = (depth(&[AIR, OZONES]), depth(&[HAZE, HIGH]));
            // The layer that glows is 90 km up (van Rhijn 1921).
            let part = (GROUND + dome.height) / (GROUND + 90.0);
            let flat = 1.0 - towards.y * towards.y;
            Pixel {
                towards,
                around: libm::atan2f(towards.x, towards.z),
                rows: (first as u32, (rows.len() - first) as u32),
                looks: within(2).collect(),
                over,
                // Light that haze scatters goes nearly straight on.
                clear: std::array::from_fn(|i| libm::expf(-air[i] - 0.5 * haze[i])),
                air,
                haze,
                own: 1.0 / (1.0 - (part * part) as f32 * flat).max(1e-3).sqrt(),
                falls: if over > 0.0 {
                    towards.y.max(0.0) * wide
                } else {
                    0.0
                },
            }
        })
        .collect();
    (pixels, rows)
}

#[cfg(test)]
mod tests;
