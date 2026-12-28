//! What surfaces do with light.

use bytemuck::{Pod, Zeroable};

use crate::{Bands, PictureId};

pub(crate) mod tables;

/// What a thing is made of. It follows the parts of [OpenPBR](https://academysoftwarefoundation.github.io/OpenPBR/)
/// that surfaces in games have, and pictures as in glTF fit on it.
///
/// ```
/// use ferron_light::{Bands, Matter};
/// let plaster = Matter::matte(Bands::of_srgb([225, 220, 210]));
/// let varnish = Matter { rough: 0.2, ..Matter::matte(Bands::of_srgb([96, 56, 30])) };
/// let glass = Matter::glass();
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matter {
    /// How much of the light a matte surface throws back, what a metal reflects when one looks
    /// straight at it, or what glass lets through at its surface.
    pub colour: Bands,
    /// From 0 for a mirror to 1 for a surface without any shine.
    pub rough: f32,
    /// 1 for metals, 0 for everything else.
    pub metal: f32,
    /// How much a metal reflects at a grazing angle of 82°, compared with a simple formula.
    pub edge: Bands,
    /// How much the surface bends light: 1.5 for glass, paint, plastic and stone, 1.33 for water. At 1
    /// it has no shine.
    pub bend: f32,
    /// How rough a matte surface is, from 0 for paper to 1 for clay or the Moon. It is brighter at its
    /// edges then.
    pub grain: f32,
    /// How far light goes under the surface before it meets something, in metres: 0 for a matte surface, and a few
    /// tenths of a millimetre to a few millimetres for skin, wax, marble and milk ([`Matter::soft`]). It comes out
    /// again nearby, with the same colour as from a matte surface. The thing has to be closed, as large as in reality,
    /// and not [`Matter::thin`].
    pub under: Bands,
    /// Part of the light that goes through instead of being matte: 1 for glass and water.
    pub clear: f32,
    /// How well glass keeps colours together (the Abbe number): 64 for window glass, 55 for water, 25
    /// for flint. 0 for all colours in one line.
    pub abbe: f32,
    /// How much light clear matter takes per metre.
    pub deep: Bands,
    /// Whether the thing is a sheet, such as a window pane or a leaf, whose back is the same surface.
    /// Light goes straight on through clear sheets.
    pub thin: bool,
    /// Part of the light that comes out matte on the other side of a thin sheet, such as paper, cloth
    /// or a leaf. Together with the colour it can't be more than all light: then both count less.
    pub through: Bands,
    /// The light it gives off on its front: the luminance in cd/m². See [`Matter::lamp`].
    pub glow: Bands,
    /// How narrow that light is: 0 for a surface that shines everywhere, and the power of the cosine of
    /// the angle for a beam. A spotlight has 30, a torch 200.
    pub beam: f32,
    /// Where a picture says less than this for how solid it is, there is nothing. 0 for solid things.
    pub cut: f32,
    /// Short fibres that stand on the surface, as on velvet, peaches and dust: how much of the light they send back in
    /// each band where they hide everything else. They are brightest at the edges of things.
    pub fuzz: Bands,
    /// How much these fibres stand in all directions, from 0.1 for a thin glow at the edges to 1 for dust.
    pub fuzz_rough: f32,
    /// How far lines from brushing draw out the shine across them, from 0 for an even surface to 1.
    pub brushed: f32,
    /// Where the shine is drawn out to: an angle in radians from the direction in which pictures go to the right,
    /// towards their top. The lines themselves go across it.
    pub brush_turn: f32,
    /// How much of the surface is under varnish: a clear, smooth coat with a shine of its own that bends light like
    /// glass. Bumps don't go through to it.
    pub varnish: f32,
    /// How rough the varnish is. Below 0.05 it looks like 0.05, which is as good as smooth.
    pub varnish_rough: f32,
    /// A film so thin that it has colours, such as soap, oil on water, or the skin of hot steel.
    pub film: Option<Film>,
    /// For what is only partly there, such as a veil or the edge of a feather: how much of it, times what the picture
    /// says. Light goes straight on through the rest. Each ray meets it or not by chance, so it is a little noisy.
    pub sheer: Option<f32>,
    /// Pictures of all this.
    pub pictures: Pictures,
}

/// A thin film on a surface. Light from its front and its back together is stronger at some wavelengths and weaker at
/// others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Film {
    /// Nanometres. Colours are strongest from 100 to 1,000, and gone above 3,000.
    pub thick: f32,
    /// How much it bends light: 1.33 for soap, 1.5 for oil, 2.4 for the skin of titanium.
    pub bend: f32,
}

/// Pictures on a surface. Their numbers are multiplied with those of the [`Matter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pictures {
    /// Colour. Its last channel says how solid the surface is.
    pub colour: Option<PictureId>,
    /// How rough it is in green, and how much of it is metal in blue. The last channel says how thick its film is, as a
    /// part of [`Film::thick`].
    pub surface: Option<PictureId>,
    /// Small bumps: the normal in red, green and blue, with green up.
    pub bumps: Option<PictureId>,
    /// Which way it is brushed: the direction in which the shine is drawn out in red (to the right) and green (up),
    /// where a half is none, and how much in blue. [`Matter::brush_turn`] turns it further.
    pub brush: Option<PictureId>,
    /// Light that it gives off.
    pub glow: Option<PictureId>,
}

impl Default for Matter {
    fn default() -> Self {
        Self {
            colour: Bands([0.5; 4]),
            rough: 1.0,
            metal: 0.0,
            edge: Bands::ALL,
            bend: 1.5,
            grain: 0.0,
            under: Bands::NONE,
            clear: 0.0,
            abbe: 0.0,
            deep: Bands::NONE,
            thin: false,
            through: Bands::NONE,
            glow: Bands::NONE,
            beam: 0.0,
            cut: 0.0,
            sheer: None,
            fuzz: Bands::NONE,
            fuzz_rough: 0.5,
            brushed: 0.0,
            brush_turn: 0.0,
            varnish: 0.0,
            varnish_rough: 0.05,
            film: None,
            pictures: Pictures::default(),
        }
    }
}

impl Matter {
    /// A surface like paper or plaster, without any shine.
    pub fn matte(colour: Bands) -> Self {
        Self {
            colour,
            bend: 1.0,
            ..Self::default()
        }
    }

    /// Paint, plastic or stone: matte, with some shine on it.
    pub fn glossy(colour: Bands, rough: f32) -> Self {
        Self {
            colour,
            rough,
            ..Self::default()
        }
    }

    /// Bare metal.
    pub fn metal(metal: Metal, rough: f32) -> Self {
        let [colour, edge] = metal.colours();
        Self {
            colour,
            edge,
            rough,
            metal: 1.0,
            ..Self::default()
        }
    }

    /// Something into which light goes a bit, with a shine on it.
    pub fn soft(soft: Soft, rough: f32) -> Self {
        let (colour, under) = soft.numbers();
        Self {
            under,
            ..Self::glossy(colour, rough)
        }
    }

    /// Cloth with short fibres that stand on it, such as velvet.
    pub fn velvet(colour: Bands, fuzz: Bands) -> Self {
        Self {
            fuzz,
            ..Self::matte(colour)
        }
    }

    /// A soap film with this many nanometres, as on a bubble.
    pub fn soap(nanometres: f32) -> Self {
        Self {
            colour: Bands::ALL,
            rough: 0.0,
            bend: 1.0,
            clear: 1.0,
            thin: true,
            film: Some(Film {
                thick: nanometres,
                bend: 1.33,
            }),
            ..Self::default()
        }
    }

    /// Clear window glass. For a pane that is only a sheet, set `thin`.
    pub fn glass() -> Self {
        Self {
            colour: Bands::ALL,
            rough: 0.0,
            bend: 1.517,
            abbe: 64.2,
            clear: 1.0,
            ..Self::default()
        }
    }

    /// Clean water, which takes some red light: a metre of it lets 74% through.
    pub fn water() -> Self {
        Self {
            colour: Bands::ALL,
            rough: 0.0,
            bend: 1.333,
            abbe: 55.7,
            clear: 1.0,
            deep: Bands([0.012, 0.045, 0.24, 0.3]),
            ..Self::default()
        }
    }

    /// Something that shines and reflects nothing, with a luminance in cd/m². `light` is its colour,
    /// such as [`Bands::of_heat`]. A screen has 300 cd/m², a cloudy sky 5,000, a light bulb of frosted
    /// glass 30,000 and the wire in a clear one 10 million.
    pub fn glowing(light: Bands, luminance: f32) -> Self {
        Self {
            colour: Bands::NONE,
            bend: 1.0,
            glow: light * luminance,
            ..Self::default()
        }
    }

    /// Something black that is so hot that it shines, such as embers with 1,000 to 1,300 K, or steel for a smith
    /// with 1,500 K.
    pub fn hot(kelvins: f32) -> Self {
        let bright = crate::smoke::luminance(f64::from(kelvins));
        Self::glowing(Bands::of_heat(f64::from(kelvins)), bright as f32)
    }

    /// The same for a lamp with an `area` in square metres that sends out so many lumens. A candle has
    /// 12 lm, and a light bulb of 9 W has 800. A flat lamp close to a wall should be a sheet that shines to one side:
    /// light from its back would get into the wall around it.
    pub fn lamp(light: Bands, lumens: f32, area: f32) -> Self {
        Self::glowing(light, lumens / (std::f32::consts::PI * area))
    }

    /// The same for a lamp that shines in a beam: see [`Matter::beam`].
    pub fn beaming(light: Bands, lumens: f32, area: f32, beam: f32) -> Self {
        Self {
            beam,
            ..Self::glowing(
                light,
                lumens * (beam + 2.0) / (std::f32::consts::TAU * area),
            )
        }
    }

    /// Lumens from each square metre of it in the four bands.
    pub(crate) fn power(&self) -> Bands {
        self.glow * (std::f32::consts::TAU / (self.beam + 2.0))
    }
}

/// Metals whose colours are known from measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metal {
    /// Silver, for good mirrors.
    Silver,
    /// Aluminium, for ordinary ones.
    Aluminium,
    /// Gold.
    Gold,
    /// Copper.
    Copper,
}

impl Metal {
    /// Every kind.
    pub const ALL: [Self; 4] = [Self::Silver, Self::Aluminium, Self::Gold, Self::Copper];

    /// What it reflects when one looks straight at it, and at 82° compared with the simple formula. The
    /// test `metals_reflect_what_was_measured` has the measurements.
    fn colours(self) -> [Bands; 2] {
        match self {
            Self::Silver => [
                Bands([0.978, 0.983, 0.986, 0.989]),
                Bands([0.999, 0.995, 0.994, 0.993]),
            ],
            Self::Aluminium => [
                Bands([0.922, 0.917, 0.913, 0.907]),
                Bands([0.930, 0.908, 0.892, 0.875]),
            ],
            Self::Gold => [
                Bands([0.407, 0.643, 0.869, 0.944]),
                Bands([0.980, 1.009, 0.985, 0.983]),
            ],
            Self::Copper => [
                Bands([0.536, 0.600, 0.738, 0.916]),
                Bands([0.947, 0.943, 0.964, 0.975]),
            ],
        }
    }
}

/// Things under whose surface light goes a bit, as it was measured (Jensen and others 2001).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Soft {
    /// Light skin, the same everywhere. Real skin has layers, and blood in some places.
    Skin,
    /// White marble.
    Marble,
    /// Whole milk.
    Milk,
}

impl Soft {
    /// Every kind.
    pub const ALL: [Self; 3] = [Self::Skin, Self::Marble, Self::Milk];

    /// The colour of a flat surface, and how far light goes in metres.
    fn numbers(self) -> (Bands, Bands) {
        let millimetres = |bands: [f32; 4]| Bands(bands.map(|v| v / 1000.0));
        match self {
            Self::Skin => (
                Bands::of_colour([0.44, 0.22, 0.13]),
                millimetres([0.734, 0.80, 1.14, 1.20]),
            ),
            Self::Marble => (
                Bands::of_colour([0.83, 0.79, 0.75]),
                millimetres([0.342, 0.354, 0.421, 0.435]),
            ),
            Self::Milk => (
                Bands::of_colour([0.91, 0.88, 0.76]),
                millimetres([0.272, 0.284, 0.353, 0.368]),
            ),
        }
    }
}

/// Haze and kinds of surfaces that few worlds have. Shaders for a world without them are made without them, too,
/// because even the way around them takes time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Special {
    films: bool,
    velvet: bool,
    brushed: bool,
    varnish: bool,
    under: bool,
    pub haze: bool,
    pub smoke: bool,
    pub fire: bool,
}

impl Special {
    /// With the kinds of one more material.
    pub fn and(self, matter: &Matter) -> Self {
        Self {
            films: self.films || matter.film.is_some(),
            velvet: self.velvet || matter.fuzz != Bands::NONE,
            brushed: self.brushed || matter.brushed > 0.0,
            varnish: self.varnish || matter.varnish > 0.0,
            under: self.under || matter.under != Bands::NONE,
            haze: self.haze,
            smoke: self.smoke,
            fire: self.fire,
        }
    }

    /// WGSL that says which kinds there are.
    pub fn source(self) -> String {
        [
            ("HAS_FILMS", self.films),
            ("HAS_VELVET", self.velvet),
            ("HAS_BRUSHED", self.brushed),
            ("HAS_VARNISH", self.varnish),
            ("HAS_UNDER", self.under),
            ("HAS_HAZE", self.haze),
            ("HAS_SMOKE", self.smoke),
            ("HAS_FIRE", self.fire),
        ]
        .map(|(name, there)| format!("const {name} = {there};\n"))
        .concat()
    }
}

/// `Matter` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MatterRow {
    pub colour: Bands,
    pub edge: Bands,
    pub deep: Bands,
    pub through: Bands,
    pub glow: Bands,
    pub fuzz: Bands,
    pub under: Bands,
    pub rough: f32,
    pub metal: f32,
    pub bend: f32,
    /// How the bend changes: times one over the square of the wavelength in micrometres.
    pub spread: f32,
    pub grain: f32,
    pub clear: f32,
    pub beam: f32,
    /// Below 0, this is minus [`Matter::sheer`].
    pub cut: f32,
    pub colours: u32,
    pub surface: u32,
    pub bumps: u32,
    pub glows: u32,
    /// 1 for thin sheets.
    pub thin: u32,
    pub fuzz_rough: f32,
    pub brushed: f32,
    pub brush_turn: f32,
    pub varnish: f32,
    pub varnish_rough: f32,
    /// Nanometres, or 0.
    pub film: f32,
    pub film_bend: f32,
    pub brush: u32,
    pub solid: u32,
    pub spreads: u32,
    pub films: u32,
}

const _: () = assert!(size_of::<MatterRow>() == 208);

/// Where the pictures of a material are, or `u32::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MatterPictures {
    pub colour: u32,
    /// How rough it is and how much metal, or only the first.
    pub surface: u32,
    pub bumps: u32,
    /// How much rougher the bumps make it from afar.
    pub spread: u32,
    pub glow: u32,
    pub brush: u32,
    pub solid: u32,
    pub film: u32,
}

impl MatterPictures {
    pub const NONE: Self = Self {
        colour: u32::MAX,
        surface: u32::MAX,
        bumps: u32::MAX,
        spread: u32::MAX,
        glow: u32::MAX,
        brush: u32::MAX,
        solid: u32::MAX,
        film: u32::MAX,
    };
}

/// Varnish that is smoother looks the same, but lamps would find it too seldom.
const SMOOTHEST_VARNISH: f32 = 0.05;

/// A number from 0 to 1.
fn part(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

impl MatterRow {
    pub fn new(matter: &Matter, pictures: MatterPictures) -> Self {
        // Cauchy's formula through the wavelengths of the Abbe number, 486, 588 and 656 nm.
        let spread = if matter.abbe > 0.0 && matter.clear > 0.0 && !matter.thin {
            let part = |micrometres: f32| 1.0 / (micrometres * micrometres);
            (matter.bend - 1.0) / (matter.abbe * (part(0.4861) - part(0.6563)))
        } else {
            0.0
        };
        let through = if matter.thin {
            matter.through
        } else {
            Bands::NONE
        };
        // If a surface made light, it would get brighter forever.
        let fits: [f32; 4] =
            std::array::from_fn(|i| 1.0 / (matter.colour.0[i] + through.0[i]).max(1.0));
        Self {
            colour: matter.colour * Bands(fits),
            edge: matter.edge,
            deep: matter.deep,
            through: through * Bands(fits),
            glow: matter.glow,
            fuzz: Bands(matter.fuzz.0.map(part)),
            under: Bands(matter.under.0.map(|v| v.max(0.0))),
            rough: matter.rough.clamp(0.0, 1.0),
            metal: matter.metal.clamp(0.0, 1.0),
            bend: matter.bend.max(1.0),
            spread,
            grain: matter.grain.clamp(0.0, 1.0),
            clear: matter.clear.clamp(0.0, 1.0),
            beam: matter.beam.max(0.0),
            cut: match matter.sheer {
                Some(much) => -much.clamp(1e-6, 1.0),
                None => matter.cut.max(0.0),
            },
            colours: pictures.colour,
            surface: pictures.surface,
            bumps: pictures.bumps,
            glows: pictures.glow,
            thin: u32::from(matter.thin),
            fuzz_rough: matter.fuzz_rough.clamp(0.1, 1.0),
            brushed: part(matter.brushed),
            brush_turn: matter.brush_turn,
            varnish: part(matter.varnish),
            varnish_rough: matter.varnish_rough.clamp(SMOOTHEST_VARNISH, 1.0),
            film: matter.film.map_or(0.0, |film| film.thick.max(0.0)),
            film_bend: matter.film.map_or(1.0, |film| film.bend.max(1.0)),
            brush: pictures.brush,
            solid: pictures.solid,
            spreads: pictures.spread,
            films: pictures.film,
        }
    }
}

#[cfg(test)]
mod tests;
