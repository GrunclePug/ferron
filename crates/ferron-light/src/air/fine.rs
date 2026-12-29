//! The sky of one moment for rays from the eye, in every direction by itself. `sky.wgsl` does the same on the
//! graphics card with the same tables.

use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec2, Vec3};

use super::aureole::Aureole;
use super::clouds::{Layer, LayerRow, Slab};
use super::dome::{Mixed, Spread, row_of};
use super::face::{self, Face};
use super::night::{self, Beyond};
use super::stars::REACH;
use super::waves::settle;
use crate::cloudscape::Bends;
use crate::mist::Span;
use crate::{Bands, Sun};

type Four = [f32; 4];

/// How deep the air is in a direction: molecules with ozone, and haze.
type Depths = [Four; 2];

/// What the air takes from light in each direction, for an eye at one height.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Veil {
    /// By how much the horizon is below the flat one, in radians.
    pub dip: f32,
    /// For the air's own glow: the square of how much closer to the middle of the Earth the eye is than the glow.
    pub bend: f32,
    table: Vec<Depths>,
}

impl Veil {
    pub const ROWS: usize = 64;

    pub fn new(dip: f32, bend: f32, depths: impl Fn(f32) -> Depths) -> Self {
        Self {
            dip,
            bend,
            table: (0..Self::ROWS)
                .map(|i| {
                    let part = i as f32 / (Self::ROWS - 1) as f32;
                    depths((FRAC_PI_2 + dip) * part * part)
                })
                .collect(),
        }
    }

    fn at(&self, over: f32) -> Depths {
        let part = (over / (FRAC_PI_2 + self.dip)).clamp(0.0, 1.0);
        let at = (part.sqrt() * (Self::ROWS - 1) as f32).min(Self::ROWS as f32 - 1.001);
        let (i, share) = (at as usize, at.fract());
        let (a, b) = (self.table[i], self.table[i + 1]);
        std::array::from_fn(|kind| {
            std::array::from_fn(|band| a[kind][band] + (b[kind][band] - a[kind][band]) * share)
        })
    }

    /// How much brighter the air's own glow is in a direction than straight up.
    fn own(&self, up: f32) -> f32 {
        1.0 / (1.0 - self.bend * (1.0 - up * up)).max(1e-3).sqrt()
    }
}

/// Everything that stays the same from moment to moment.
#[derive(Debug, PartialEq)]
pub(crate) struct Fixed {
    pub haze: Spread,
    pub drops: Spread,
    /// The same for clouds with a depth.
    pub bends: Bends,
    pub slab: Slab,
    pub beyond: Beyond,
    pub veils: Vec<Veil>,
    /// Bands of light from stars and dust, and of the air's own glow, for 1 cd/m².
    pub faint: Four,
    pub own: Four,
    pub ground: Bands,
}

/// Where each table begins in the rows of the graphics card.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct Tables {
    haze: u32,
    drops: u32,
    slab: u32,
    dust: u32,
    stars: u32,
    cells: u32,
    points: u32,
    veils: u32,
}

/// Four numbers in a row.
fn packed(numbers: impl IntoIterator<Item = f32>) -> Vec<Four> {
    let numbers: Vec<f32> = numbers.into_iter().collect();
    numbers
        .chunks(4)
        .map(|some| std::array::from_fn(|i| some.get(i).copied().unwrap_or(0.0)))
        .collect()
}

impl Fixed {
    /// All rows that stay the same, which come first.
    pub fn tables(&self) -> (Tables, Vec<Four>) {
        let mut rows = Vec::new();
        let mut put = |more: Vec<Four>| {
            let first = rows.len() as u32;
            rows.extend(more);
            first
        };
        let points = &self.beyond.points;
        let tables = Tables {
            haze: put(packed(self.haze.table.iter().copied())),
            drops: put(packed(self.drops.table.iter().copied())),
            slab: put(packed(self.slab.numbers())),
            dust: put(packed(self.beyond.dust.iter().flatten().copied())),
            stars: put(packed(self.beyond.stars.iter().flatten().copied())),
            cells: put(packed(
                points.cells.iter().flatten().map(|n| f32::from_bits(*n)),
            )),
            points: put(points
                .stars
                .iter()
                .flat_map(|(towards, light)| [towards.extend(0.0).to_array(), light.0])
                .collect()),
            veils: put(self
                .veils
                .iter()
                .flat_map(|veil| veil.table.iter().flatten().copied())
                .collect()),
        };
        (tables, rows)
    }
}

/// The light of the air by one lamp, seen from one height.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Lit {
    pub source: Vec3,
    pub dip: f32,
    pub scale: Four,
    pub mixed: Mixed,
    /// Whether the light right around it counts as light of the lamp in the sky.
    pub is_lamp: bool,
}

/// The faint light of a night for one height.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct Night {
    /// Light that comes from everywhere evenly.
    pub even: Four,
    /// How much of this height there is.
    pub share: f32,
    pub dip: f32,
    pub bend: f32,
    /// Which [`Veil`] is in front.
    pub veil: u32,
}

/// The sky at a moment.
#[derive(Clone, Debug)]
pub(crate) struct Fine {
    pub fixed: Arc<Fixed>,
    pub lit: Vec<Lit>,
    /// Which [`Veil`] is in front of stars and clouds.
    pub veil: usize,
    pub night: Vec<Night>,
    /// Turns directions of the world into those among the stars.
    pub to_stars: Mat3,
    /// The Sun among the stars.
    pub sun_there: Vec3,
    /// How the lamp in the sky looks.
    pub lamp: Face,
    /// The Moon, if it isn't the lamp.
    pub other: Option<(Sun, Face)>,
    pub layer: Option<Layer>,
}

impl PartialEq for Fine {
    fn eq(&self, other: &Self) -> bool {
        (Arc::ptr_eq(&self.fixed, &other.fixed) || self.fixed == other.fixed)
            && self.lit == other.lit
            && self.veil == other.veil
            && self.night == other.night
            && (self.to_stars, self.sun_there) == (other.to_stars, other.sun_there)
            && (self.lamp, self.other) == (other.lamp, other.other)
            && self.layer == other.layer
    }
}

/// `Dome` in `sky.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct DomeRow {
    source: Vec3,
    dip: f32,
    scale: Four,
    first: u32,
    /// 1 if the light right around it is an [`Aureole`].
    is_lamp: u32,
    pad: [u32; 2],
}

/// `Disc` in `sky.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct DiscRow {
    light: Bands,
    towards: Vec3,
    /// 0 if there is none.
    radius: f32,
    face: Face,
}

/// `Heavens` in `sky.wgsl` without its rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct HeavenRow {
    tables: Tables,
    /// Where the map begins.
    pub map: u32,
    /// How many [`DomeRow`] there are.
    domes: u32,
    nights: u32,
    /// Whether there is more than the map.
    fine: u32,
    /// Where the light of far haze begins, and its heights.
    pub mist: u32,
    /// How far the [`Aureole`] goes, or 0 if there is none, and its part of the light of the lamp.
    reach: f32,
    glare: f32,
    pad: u32,
    pub mist_span: Span,
    domes_at: [DomeRow; HeavenRow::DOMES],
    nights_at: [Night; 2],
    faint: Four,
    own: Four,
    ground: Bands,
    to_stars: [Four; 3],
    sun_there: Vec3,
    veil: u32,
    lamp: Face,
    other: DiscRow,
    aureole: Bands,
    rings: [Four; 4],
    layer: LayerRow,
}

impl HeavenRow {
    /// The Sun and the Moon, each from two heights.
    pub const DOMES: usize = 4;
}

impl Fine {
    /// What the shader has to know, and the rows that change with the moment. They begin at the row `first`, after those
    /// of `tables`. The aureole comes with the light of the lamp.
    pub fn rows(
        &self,
        tables: Tables,
        first: usize,
        aureole: Option<(Aureole, Bands)>,
    ) -> (HeavenRow, Vec<Four>) {
        let mut rows = Vec::new();
        let mut domes_at = [DomeRow::default(); HeavenRow::DOMES];
        for (dome, lit) in domes_at.iter_mut().zip(&self.lit) {
            *dome = DomeRow {
                source: lit.source,
                dip: lit.dip,
                scale: lit.scale,
                first: (first + rows.len()) as u32,
                is_lamp: u32::from(lit.is_lamp),
                pad: [0; 2],
            };
            rows.extend(bytemuck::cast_slice(lit.mixed.table.as_slice()));
        }
        let mut nights_at = [Night::default(); 2];
        for (row, night) in nights_at.iter_mut().zip(&self.night) {
            *row = *night;
        }
        let layer = self.layer.as_ref().map_or_else(LayerRow::default, |layer| {
            let row = layer.row((first + rows.len()) as u32, self.fixed.slab.peak());
            rows.extend(layer.beams());
            row
        });
        let row = HeavenRow {
            tables,
            map: 0,
            domes: self.lit.len().min(HeavenRow::DOMES) as u32,
            nights: self.night.len().min(2) as u32,
            fine: 1,
            mist: 0,
            reach: aureole.map_or(0.0, |(aureole, _)| aureole.reach),
            glare: aureole.map_or(0.0, |(aureole, lamp)| aureole.share(lamp)),
            pad: 0,
            mist_span: Span::default(),
            domes_at,
            nights_at,
            faint: self.fixed.faint,
            own: self.fixed.own.map(|own| own * night::OWN as f32),
            ground: self.fixed.ground,
            to_stars: [0, 1, 2].map(|i| self.to_stars.row(i).extend(0.0).to_array()),
            sun_there: self.sun_there,
            veil: self.veil as u32,
            lamp: self.lamp,
            other: self
                .other
                .map_or_else(DiscRow::default, |(moon, face)| DiscRow {
                    light: moon.light,
                    towards: moon.towards,
                    radius: moon.radius,
                    face,
                }),
            aureole: aureole.map_or(Bands::NONE, |(aureole, _)| aureole.light),
            rings: aureole.map_or_else(Default::default, |(aureole, _)| {
                bytemuck::cast(aureole.rings)
            }),
            layer,
        };
        (row, rows)
    }

    /// What it is like on the way to another one, unless they have different parts.
    pub fn mix(&self, other: &Self, share: f32) -> Option<Self> {
        let alike = Arc::ptr_eq(&self.fixed, &other.fixed)
            && self.veil == other.veil
            && self.lit.len() == other.lit.len()
            && self.night.len() == other.night.len()
            && self.other.is_some() == other.other.is_some();
        if !alike {
            return None;
        }
        let mix = |a: f32, b: f32| a + (b - a) * share;
        let four = |a: Four, b: Four| std::array::from_fn(|i| mix(a[i], b[i]));
        let layer = match (&self.layer, &other.layer) {
            (None, None) => None,
            (Some(a), Some(b)) => Some(a.mix(b, share)?),
            _ => return None,
        };
        let lit = self.lit.iter().zip(&other.lit).map(|(a, b)| Lit {
            source: a.source.lerp(b.source, share),
            dip: mix(a.dip, b.dip),
            scale: four(a.scale, b.scale),
            mixed: Mixed {
                table: (a.mixed.table.iter().zip(&b.mixed.table))
                    .map(|(a, b)| std::array::from_fn(|i| mix(a[i], b[i])))
                    .collect(),
            },
            is_lamp: a.is_lamp && b.is_lamp,
        });
        let night = self.night.iter().zip(&other.night).map(|(a, b)| {
            (a.veil == b.veil).then(|| Night {
                even: four(a.even, b.even),
                share: mix(a.share, b.share),
                dip: mix(a.dip, b.dip),
                bend: mix(a.bend, b.bend),
                veil: a.veil,
            })
        });
        let moon = (self.other.zip(other.other)).map(|((a, face), (b, to))| {
            let light = Bands(four(a.light.0, b.light.0));
            let towards = a.towards.lerp(b.towards, share);
            Some((
                Sun {
                    light,
                    towards,
                    ..a
                },
                face.mix(&to, share)?,
            ))
        });
        Some(Self {
            fixed: self.fixed.clone(),
            lit: lit.collect(),
            veil: self.veil,
            night: night.collect::<Option<_>>()?,
            to_stars: self.to_stars + (other.to_stars - self.to_stars) * share,
            sun_there: self.sun_there.lerp(other.sun_there, share),
            lamp: self.lamp.mix(&other.lamp, share)?,
            other: match moon {
                Some(moon) => Some(moon?),
                None => None,
            },
            layer,
        })
    }

    /// Light of the clear sky without stars and discs. The light of haze right around the lamp is no brighter than at
    /// the cosine `edge`.
    fn clear(&self, towards: Vec3, wide: f32, edge: f32) -> Four {
        let mut found = [0.0; 4];
        let up = libm::asinf(towards.y.clamp(-1.0, 1.0));
        for lit in &self.lit {
            let (row, share) = row_of(up + lit.dip, lit.dip);
            let rows = [(row as u32, 1.0 - share), (row as u32 + 1, share)];
            let turn =
                libm::atan2f(towards.x, towards.z) - libm::atan2f(lit.source.x, lit.source.z);
            let parts = lit.mixed.at(&rows, PI - (turn.abs() - PI).abs());
            let edge = if lit.is_lamp { edge } else { 1.0 };
            let haze = self.fixed.haze.at(towards.dot(lit.source).min(edge));
            for (band, found) in found.iter_mut().enumerate() {
                *found += (parts[band] + parts[band + 4] * haze) * lit.scale[band];
            }
        }
        for night in &self.night {
            let light = self.faint(night, towards, up, usize::from(0.75 * wide > REACH));
            for band in 0..4 {
                found[band] += light[band] * night.share;
            }
        }
        found
    }

    /// The light that is there without Sun and Moon: `which` says whether it is that of all stars.
    fn faint(&self, night: &Night, towards: Vec3, up: f32, which: usize) -> Four {
        let fixed = &self.fixed;
        if up + night.dip <= 0.0 {
            return std::array::from_fn(|band| night.even[band] * fixed.ground.0[band] * 0.9);
        }
        let veil = &fixed.veils[night.veil as usize];
        let [air, haze] = veil.at(up + night.dip);
        let (dust, stars) = fixed.beyond.at(self.to_stars * towards, self.sun_there);
        let own = night::OWN as f32 * veil.own(towards.y);
        std::array::from_fn(|band| {
            let light = (dust + stars[which]) * fixed.faint[band] + own * fixed.own[band];
            let clear = libm::expf(-air[band] - 0.5 * haze[band]);
            light * clear + 0.5 * night.even[band] * (1.0 - clear)
        })
    }

    /// How much brighter it is in a direction near the lamp than if light went on from haze and drops as at the angle
    /// `reach`, in cd/m².
    pub fn glare(&self, towards: Vec3, reach: f32) -> Bands {
        // Directions of [`Aureole::new`] are so far apart.
        const WIDE: f32 = 0.012;
        let edge = libm::cosf(reach);
        let up = libm::asinf(towards.y.clamp(-1.0, 1.0));
        let veil = &self.fixed.veils[self.veil];
        let over = up + veil.dip;
        let depths = veil.at(over);
        let [whole, dimmed] = [1.0, edge].map(|edge| {
            let clear = self.clear(towards, WIDE, edge);
            // The graphics card knows how bright clouds with a depth are.
            let Some(layer) = self.layer.as_ref().filter(|it| it.clouds.tall <= 0.0) else {
                return clear;
            };
            let glow = self.fixed.drops.at(towards.dot(layer.source).min(edge));
            let slab = &self.fixed.slab;
            (layer.cover(slab, clear, depths, over, towards, WIDE, glow)).0
        });
        Bands(std::array::from_fn(|band| {
            (whole[band] - dimmed[band]).max(0.0)
        }))
    }

    /// Light from a direction in cd/m², but for the disc of the lamp. `wide` is how wide the ray is in radians:
    /// what is smaller than that is a mean.
    pub fn light(&self, towards: Vec3, wide: f32) -> Bands {
        let mut found = self.clear(towards, wide, 1.0);
        let up = libm::asinf(towards.y.clamp(-1.0, 1.0));
        let veil = &self.fixed.veils[self.veil];
        let over = up + veil.dip;
        let depths = veil.at(over);
        // What the clouds leave of light from beyond them.
        let mut left = 1.0;
        if let Some(layer) = &self.layer {
            let glow = self.fixed.drops.at(towards.dot(layer.source));
            (found, left) = layer.cover(&self.fixed.slab, found, depths, over, towards, wide, glow);
        }
        if over > 0.0 {
            let mut beyond = Bands::NONE;
            let mut hidden = false;
            if let Some((moon, face)) = &self.other {
                let to = face::disc(moon.towards).transpose() * towards;
                let at = Vec2::new(to.x, to.y) / libm::sinf(moon.radius);
                hidden = at.length_squared() < 1.0 && to.z < 0.0;
                if hidden {
                    let share = 2.0 * PI * (1.0 - libm::cosf(moon.radius));
                    beyond += moon.light * Bands(face.at(at, &face::plains())) * (1.0 / share);
                }
            }
            if !self.night.is_empty() && !hidden && 0.75 * wide <= REACH {
                let [air, haze] = depths;
                let clear = Bands(std::array::from_fn(|i| libm::expf(-air[i] - haze[i])));
                let radius = (0.75 * wide).max(1e-5);
                beyond += self.fixed.beyond.points.at(self.to_stars * towards, radius) * clear;
            }
            for band in 0..4 {
                found[band] += beyond.0[band] * left;
            }
        }
        settle(found)
    }
}
