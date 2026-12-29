//! The sky, worked out from what the air is made of.
//!
//! [`Air::new`] follows sunlight through the air once, for every height of the Sun, and keeps the result in
//! tables. [`Air::sky`] mixes them for a moment, which takes a small part of a millisecond, so a game can move
//! the Sun in every frame. How it works and how right it is stands in `docs/design.md`.

mod almanac;
mod aureole;
mod clouds;
mod dome;
mod face;
mod fine;
#[cfg(test)]
mod follow;
mod gases;
mod haze;
mod night;
mod orders;
mod stars;
mod waves;

use std::f32::consts::PI;
use std::num::NonZero;
use std::sync::Arc;

use glam::Vec3;

pub use almanac::{Moment, Moon, Place};
pub(crate) use aureole::Aureole;
pub use clouds::Clouds;
pub(crate) use clouds::Layer;
pub(crate) use dome::Spread;
pub(crate) use face::plains;
pub(crate) use fine::{Fine, Fixed, HeavenRow, Tables};
pub(crate) use haze::Drops;
pub use haze::HazeKind;
pub(crate) use night::{between, square};
pub(crate) use orders::gauss;
pub use stars::Star;

use dome::{Beam, Dome};
use face::Face;
use fine::{Lit, Night, Veil};
use gases::{AIR, Columns, Contents, GROUND, Gases, HAZE, HIGH, OZONES, SUN};
use night::Beyond;
use orders::{Detail, Orders};
use waves::{Nodes, WAVES, Waves, settle};

use crate::cloudscape::Bends;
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
    /// How haze and the drops of clouds scatter light into a pixel of the map.
    spread: Spread,
    cloud_spread: Spread,
    /// Bands of moonlight over those of sunlight, if both are as bright.
    moon: [f32; 4],
    /// How much darker the Sun is to its rim: see [`Face`].
    rim: [f32; 4],
    /// Everything that the sky at full detail needs, too.
    fixed: Arc<Fixed>,
    /// Light of the Sun at heights where clouds are, in km.
    beams: Vec<(f32, Beam)>,
}

/// Everything for one height of the eye.
#[derive(Clone, Debug)]
pub(crate) struct Level {
    dome: Dome,
    beam: Beam,
    /// The air in front of stars and clouds.
    veil: Veil,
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
        let levels: Vec<Level> = heights
            .iter()
            .map(|metres| {
                let height = f64::from(metres.clamp(0.0, 90_000.0)) * 1e-3;
                let dome = Dome::new(&gases, &columns, &orders.all, &ground, height, threads);
                let depths = |over: f32| depths(&gases, &columns, height, over);
                // The layer that glows is 90 km up (van Rhijn 1921).
                let part = (GROUND + height) / (GROUND + 90.0);
                let veil = Veil::new(dome.dip, (part * part) as f32, depths);
                let (pixels, rows) = pixels(&dome, side, depths);
                Level {
                    beam: Beam::new(&gases, &columns, height),
                    veil,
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
        // The cosine to the rim to the power of this (Hestroffer and Magnan 1998), with wavelengths in µm.
        let all = gases.nodes.bands(&[1.0; WAVES]);
        let rim = gases
            .nodes
            .bands(&gases.nodes.map(|at| 0.292 / (at * 1e-3) - 0.023));
        Self {
            spread: Spread::new(&gases.haze.glow_550, 2.0 / f64::from(side)),
            cloud_spread: slab.spread(2.0 / f64::from(side)),
            moon: std::array::from_fn(|i| red[i] / white[i]),
            rim: std::array::from_fn(|i| rim[i] / all[i]),
            fixed: Arc::new(Fixed {
                haze: Spread::new(&gases.haze.glow_550, 0.001),
                bends: Bends::new(&slab.drops, &slab.spread(0.001)),
                drops: slab.spread(0.001),
                slab,
                beyond: Beyond::new(&Star::brightest()),
                veils: levels.iter().map(|level| level.veil.clone()).collect(),
                faint: red,
                own,
                ground: kind.ground,
            }),
            levels,
            beams: [0.0, 1.0, 2.0, 4.0, 8.0, 14.0]
                .into_iter()
                .map(|height| (height as f32, Beam::new(&gases, &columns, height)))
                .collect(),
            kind,
        }
    }

    #[cfg(test)]
    pub(crate) fn fixed(&self) -> &Fixed {
        &self.fixed
    }

    /// What it was made from.
    pub fn kind(&self) -> &AirKind {
        &self.kind
    }

    /// The same air with other stars above it, instead of [`Star::brightest`]. Stars that aren't among them are a
    /// part of the faint glow of the night, so all together stay as bright.
    pub fn with_stars(mut self, stars: &[Star]) -> Self {
        let old = &self.fixed;
        self.fixed = Arc::new(Fixed {
            haze: old.haze.clone(),
            drops: old.drops.clone(),
            bends: old.bends.clone(),
            slab: old.slab.clone(),
            beyond: Beyond::new(stars),
            veils: old.veils.clone(),
            ..*old.as_ref()
        });
        self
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
        let mut levels = vec![(i, 1.0 - share)];
        if share > 0.0 {
            levels.push((i + 1, share));
        }
        let (mut lit, mut night) = (vec![], vec![]);
        let mut pixels = vec![[0.0; 4]; self.levels[i].pixels.len()];
        for (i, share) in levels {
            let level = &self.levels[i];
            for (source, scale) in self.sources(moment) {
                let lamp = Lit {
                    source,
                    dip: level.dome.dip,
                    scale: scale.map(|scale| scale * share),
                    mixed: level.dome.mix(libm::asinf(source.y.clamp(-1.0, 1.0))),
                    is_lamp: false,
                };
                self.add_lit(level, &lamp, &mut pixels);
                lit.push(lamp);
            }
            if moment.sun.y < -0.05 {
                let even = self.add_faint(level, moment, share, &mut pixels);
                night.push(Night {
                    even,
                    share,
                    dip: level.veil.dip,
                    bend: level.veil.bend,
                    veil: i as u32,
                });
            }
        }
        let (sun, moon) = (self.sun(moment, height), self.moon(moment, height));
        let bright = |lamp: &Option<Sun>| lamp.map_or(0.0, |lamp| lamp.light.luminance());
        let by_moon = bright(&moon) > bright(&sun);
        let moon = moon.zip(moment.moon).map(|(seen, moon)| {
            let shape = self.shape(moon.towards, height);
            (seen, Face::moon(&moon, moment, &seen, shape))
        });
        let mut lamp = sun.map(|sun| (sun, Face::sun(self.rim, self.shape(moment.sun, height))));
        let mut other = moon;
        if by_moon {
            // There may be some light left of the Sun, but less than that of the Moon.
            lamp = other.take();
        }
        let layer = clouds.and_then(|clouds| {
            // Clouds are lit after the Sun has set for the eye.
            let near = 1.0 / moment.sun_far.max(0.01);
            let (source, scale) = match moment.moon {
                Some(moon) if by_moon => {
                    let light = moonlight(&moon, moment.sun_far);
                    (moon.towards, self.moon.map(|part| part * light))
                }
                _ => (moment.sun, [near * near; 4]),
            };
            Layer::new(self, clouds, &self.levels[i], &pixels, source, scale)
        });
        if let Some(layer) = &layer {
            lamp = lamp.and_then(|(sun, face)| {
                // Those with a depth leave another part at each place, which the graphics card knows.
                let flat = layer.clouds.tall <= 0.0;
                let left = if flat { layer.leaves(sun.towards) } else { 1.0 };
                let light = sun.light * left;
                (left >= 1e-5).then_some((Sun { light, ..sun }, face))
            });
        }
        // The light right around the lamp counts as light of the lamp, so the map doesn't have it.
        let shining = if by_moon {
            moment.moon.map_or(Vec3::Y, |moon| moon.towards)
        } else {
            moment.sun
        };
        let over = libm::asinf(shining.y.clamp(-1.0, 1.0)) + self.levels[i].veil.dip;
        let reach = lamp.and_then(|_| aureole::reach(over));
        if let Some(reach) = reach {
            for lit in lit.iter_mut().filter(|lit| lit.source == shining) {
                lit.is_lamp = true;
                self.dim(&self.levels[i], lit, reach, &mut pixels);
            }
        }
        if let Some(layer) = &layer {
            self.cover(layer, &self.levels[i], reach, &mut pixels);
        }
        let fine = Fine {
            fixed: self.fixed.clone(),
            lit,
            veil: i,
            night,
            to_stars: moment.stars.transpose(),
            sun_there: moment.stars.transpose() * moment.sun,
            lamp: lamp.map_or_else(Face::default, |(_, face)| face),
            other,
            layer,
        };
        Sky {
            pixels: pixels.into_iter().map(settle).collect(),
            side: self.kind.side.max(1),
            sun: lamp.map(|(sun, _)| sun),
            aureole: (lamp.zip(reach)).and_then(|((sun, _), reach)| {
                Aureole::new(sun.towards, reach, |towards| fine.glare(towards, reach))
            }),
            fine: Some(fine),
        }
    }

    /// How the air changes the disc of a lamp.
    fn shape(&self, towards: Vec3, height: f32) -> face::Shape {
        let (i, share) = self.level(height);
        let over = libm::asinf(towards.y.clamp(-1.0, 1.0));
        let shape = self.levels[i].beam.shape(over);
        if share > 0.0 {
            shape.mix(self.levels[i + 1].beam.shape(over), share)
        } else {
            shape
        }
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

    /// Add light of the air by one lamp to every pixel of the map.
    fn add_lit(&self, level: &Level, lit: &Lit, pixels: &mut [[f32; 4]]) {
        let around = libm::atan2f(lit.source.x, lit.source.z);
        for (light, pixel) in pixels.iter_mut().zip(&level.pixels) {
            let turn = PI - ((pixel.around - around).abs() - PI).abs();
            let (first, count) = pixel.rows;
            let rows = &level.rows[first as usize..][..count as usize];
            let parts = lit.mixed.at(rows, turn);
            let haze = self.spread.at(pixel.towards.dot(lit.source));
            for (band, light) in light.iter_mut().enumerate() {
                *light += (parts[band] + parts[band + 4] * haze) * lit.scale[band];
            }
        }
    }

    /// Take the light of haze from the map that counts as light of the lamp.
    fn dim(&self, level: &Level, lit: &Lit, reach: f32, pixels: &mut [[f32; 4]]) {
        let glow = &self.fixed.haze;
        let edge = glow.at(libm::cosf(reach));
        let around = libm::atan2f(lit.source.x, lit.source.z);
        for (i, (light, pixel)) in pixels.iter_mut().zip(&level.pixels).enumerate() {
            if pixel.towards.dot(lit.source) < NEAR {
                continue;
            }
            const N: usize = 10;
            let mut more = 0.0;
            for look in self.looks(i, N) {
                more += (glow.at(look.dot(lit.source)) - edge).max(0.0) / (N * N) as f32;
            }
            let turn = PI - ((pixel.around - around).abs() - PI).abs();
            let (first, count) = pixel.rows;
            let rows = &level.rows[first as usize..][..count as usize];
            let parts = lit.mixed.at(rows, turn);
            for (band, light) in light.iter_mut().enumerate() {
                *light -= parts[band + 4] * more * lit.scale[band];
            }
        }
    }

    /// Directions that are spread evenly over a pixel of the map.
    fn looks(&self, pixel: usize, near: usize) -> impl Iterator<Item = Vec3> {
        let side = self.kind.side.max(1) as usize;
        let place = move |i: usize, part: usize| {
            (i as f32 + (part as f32 + 0.5) / near as f32) / side as f32
        };
        (0..near * near).map(move |part| {
            Sky::direction(
                place(pixel % side, part % near),
                place(pixel / side, part / near),
            )
        })
    }

    /// Add the light that is there without Sun and Moon. Returns how much of it comes from everywhere evenly.
    fn add_faint(
        &self,
        level: &Level,
        moment: &Moment,
        share: f32,
        pixels: &mut [[f32; 4]],
    ) -> [f32; 4] {
        let fixed = &self.fixed;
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
                let (dust, [_, stars]) = fixed.beyond.at(to_stars * pixel.towards, sun);
                let own = night::OWN as f32 * pixel.own;
                std::array::from_fn(|band| {
                    let light = (dust + stars) * fixed.faint[band] + own * fixed.own[band];
                    on_ground[band] += light * pixel.falls;
                    light
                })
            })
            .collect();
        // Of what the air scatters out of the way, about half still comes down, from everywhere evenly.
        let even = on_ground.map(|light| light / PI);
        for (light, pixel) in light.iter_mut().zip(&level.pixels) {
            for band in 0..4 {
                if pixel.falls > 0.0 {
                    let clear = pixel.clear[band];
                    light[band] = light[band] * clear + 0.5 * even[band] * (1.0 - clear);
                } else {
                    light[band] = even[band] * fixed.ground.0[band] * 0.9;
                }
            }
        }
        for (pixel, light) in pixels.iter_mut().zip(light) {
            for (pixel, light) in pixel.iter_mut().zip(light) {
                *pixel += light * share;
            }
        }
        even
    }

    /// Put clouds in front of the map. Within `reach`, they are as bright as at its edge.
    fn cover(&self, layer: &Layer, level: &Level, reach: Option<f32>, pixels: &mut [[f32; 4]]) {
        let side = self.kind.side as usize;
        let edge = reach.map_or(1.0, libm::cosf);
        for (i, (light, pixel)) in pixels.iter_mut().zip(&level.pixels).enumerate() {
            if pixel.over <= 0.0 {
                *light = layer.on_ground(*light);
                continue;
            }
            // One look is enough, because it is as wide as the pixel. But a thin place in the clouds next to the Sun
            // can be brighter than the whole rest of the sky, so pixels there get this many on each side. With twice as
            // many, the light of the whole sky changes by 0.15%.
            let near = match pixel.towards.dot(layer.source) {
                0.998.. if reach.is_none() => 10,
                NEAR.. => 4,
                _ => 1,
            };
            let share = 1.0 / (near * near) as f32;
            let (mut cloud, mut left) = ([0.0; 4], 0.0);
            let mut add = |look: Vec3, spread: &Spread| {
                let glow = spread.at(look.dot(layer.source).min(edge));
                let wide = 3.5 / (side * near) as f32;
                let (found, passes) = layer.look(&self.fixed.slab, look, wide, glow);
                for (cloud, found) in cloud.iter_mut().zip(found) {
                    *cloud += found * share;
                }
                left += passes * share;
            };
            if near > 1 {
                self.looks(i, near)
                    .for_each(|look| add(look, &self.fixed.drops));
            } else {
                add(pixel.towards, &self.cloud_spread);
            }
            *light = layer.behind_air(*light, [pixel.air, pixel.haze], cloud, left);
        }
    }
}

/// The cosine of how far from the Sun pixels of the map need more than one look: 8°.
const NEAR: f32 = 0.99;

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

/// How deep molecules with ozone, and haze are for each band, in a direction at an angle over the horizon.
fn depths(gases: &Gases, columns: &Columns, height: f64, over: f32) -> [[f32; 4]; 2] {
    let sums = columns.sums(height, f64::from(over.max(0.0)));
    [&[AIR, OZONES], &[HAZE, HIGH]].map(|kinds| {
        let left = waves::exp(&std::array::from_fn(|wave| {
            -kinds
                .iter()
                .map(|kind| sums[*kind] * gases.takes_all[*kind][wave])
                .sum::<f32>()
        }));
        let (after, before) = (gases.nodes.bands(&left), gases.nodes.bands(&[1.0; WAVES]));
        std::array::from_fn(|i| -libm::logf((after[i] / before[i]).clamp(1e-20, 1.0)))
    })
}

/// The directions of the map for an eye at a height, and their rows in the tables.
fn pixels(
    dome: &Dome,
    side: u32,
    depths: impl Fn(f32) -> [[f32; 4]; 2],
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
            let count = if near { 12 } else { 1 };
            let share = 1.0 / (count * count) as f32;
            let first = rows.len();
            for i in 0..count * count {
                let part = |i: u32| (i as f32 + 0.5) / count as f32;
                let look = Sky::direction(place(x, part(i % count)), place(y, part(i / count)));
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
            let [air, haze] = depths(over);
            // The layer that glows is 90 km up (van Rhijn 1921).
            let part = (GROUND + dome.height) / (GROUND + 90.0);
            let flat = 1.0 - towards.y * towards.y;
            Pixel {
                towards,
                around: libm::atan2f(towards.x, towards.z),
                rows: (first as u32, (rows.len() - first) as u32),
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
mod look_tests;
#[cfg(test)]
mod tests;
