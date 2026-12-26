//! What is in a scene, and the camera that looks at it.

use glam::{DQuat, DVec3, Mat4, Quat, Vec3};

use super::level::MOST_NODES;
use super::optics::{Ice, Mist, Optic};
use super::shape::Shape;
use super::spectrum::{Glass, Metal, Spectrum};

/// Colour as linear Rec. 709.
pub type Rgb = [f32; 3];

/// Something in the scene.
#[derive(Debug, Clone, PartialEq)]
pub struct Thing {
    /// Its shape around its own centre.
    pub shape: Shape,
    /// What it is made of.
    pub matter: Matter,
    /// Where its centre is, in metres.
    pub place: Vec3,
    /// How it is turned.
    pub turn: Quat,
}

/// What a thing is made of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Matter {
    /// Scatters light evenly, like paper or plaster (Lambert).
    Matte {
        /// Reflected part.
        colour: Rgb,
        /// Size of the squares and the colour of every other one.
        squares: Option<(f32, Rgb)>,
    },
    /// The same with colours from [`super::LevelBuffers::colours`]. Only a [`Shape::Level`] can be
    /// this.
    Painted,
    /// Metal with its measured index of refraction. A roughness of 0 is polished, 1 is dull.
    Metal {
        /// Which one.
        metal: Metal,
        /// From 0 to 1.
        roughness: f32,
    },
    /// Reflects the same part of the light at every angle, as no real mirror does.
    Mirror {
        /// Reflected part.
        colour: Rgb,
        /// From 0 to 1.
        roughness: f32,
    },
    /// Glass, water or a gem.
    Glass {
        /// Which one.
        glass: Glass,
        /// What white light looks like after `depth`.
        tint: Rgb,
        /// In metres.
        depth: f32,
        /// Fine dust inside that makes beams visible.
        haze: Haze,
    },
    /// Glass with colours from [`super::LevelBuffers::colours`], at all nodes inside. Only a
    /// [`Shape::Level`] can be this.
    Stained {
        /// Which one.
        glass: Glass,
        /// White light has the colours after this many metres. Red, green and blue fade each by
        /// itself, as if there were no other colours in the light.
        depth: f32,
    },
    /// Haze without a surface, such as a cloud.
    Cloud(Haze),
    /// Smoke and glowing gas on a grid. Only a [`Shape::block`] can be this, and only one thing in
    /// a scene.
    Gas(Gas),
    /// Sends light. Only balls, sheets and discs can.
    Lamp(Lamp),
    /// Something whose effect comes from light being a wave.
    Optic(Optic),
}

/// Smoke that takes away and scatters light, and that glows when it is hot. What is in each cell
/// comes from [`super::Tracer::set_gas`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gas {
    /// Number of cells along x, y and z. They fill the block.
    pub cells: [u32; 3],
    /// Part of the light that is taken away for each metre through one unit of smoke.
    pub thickness: f32,
    /// How much of that is scattered. The smoke absorbs the rest, and glows by as much.
    pub white: f32,
    /// How bright a black body at 1800 K is, about the temperature of a candle, in the units of
    /// [`Lamp::radiance`]. Hotter and colder gas follows from Planck's law.
    pub brightness: f32,
    /// The cells say how much smoke there is for each kilogram of air instead of each cubic metre,
    /// where 1 is the same for the usual air. Hot air is thin, so there is less smoke in it.
    pub by_mass: bool,
}

/// Fine dust or drops that scatter light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Haze {
    /// Part of the light that is scattered for each metre.
    pub scatter: f32,
    /// Where it goes.
    pub toward: Toward,
}

/// Where haze sends light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Toward {
    /// Mostly ahead for values up to 1, mostly back for values down to -1, evenly for 0: the
    /// formula of Henyey and Greenstein.
    Ahead(f32),
    /// Like large drops of water, which make a rainbow. Light goes in rays.
    Drops,
    /// Like drops of water that are so small that light is a wave for them, by Mie's theory. The light
    /// gets polarised, so passes take longer.
    Small(Mist),
    /// Like crystals of ice, which make halos around the Sun. Light from elsewhere follows a smooth curve.
    Ice(Ice),
}

impl Haze {
    /// Nothing that scatters.
    pub const NONE: Self = Self {
        scatter: 0.0,
        toward: Toward::Ahead(0.0),
    };
}

/// Light that a thing sends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lamp {
    /// Its colours.
    pub colours: Colours,
    /// Radiance, on the scale that [`Scene`] uses throughout: a matte white surface facing a
    /// sky with a radiance of 1 has a radiance of 1 too.
    pub radiance: f32,
    /// Largest angle to the surface at which light leaves, in degrees. A lamp that sends light
    /// everywhere has 90.
    pub spread: f32,
}

/// The spectrum of a lamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Colours {
    /// A glowing body at a temperature in kelvin.
    Glow(f32),
    /// Close to one wavelength, in nanometres.
    Line(f32),
    /// Equally strong at all wavelengths.
    Even,
}

/// Width of [`Colours::Line`] in nanometres. A laser is much narrower. This is what the
/// eight or so passes that make up a first picture can still find.
pub const LINE_WIDTH: f64 = 12.0;

impl Colours {
    /// The spectrum with a brightness of one.
    pub fn spectrum(self) -> Spectrum {
        match self {
            Self::Glow(kelvin) => Spectrum::glow(f64::from(kelvin)),
            Self::Line(nanometres) => Spectrum::line(f64::from(nanometres), LINE_WIDTH),
            Self::Even => Spectrum([1.0; super::spectrum::SAMPLES]),
        }
    }
}

/// A distant lamp, such as the Sun.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sun {
    /// Direction to it.
    pub toward: Vec3,
    /// Its colours.
    pub colours: Colours,
    /// Light that arrives on a surface that faces it.
    pub strength: f32,
    /// Radius of its disc in the sky, in degrees. The real one has 0.2666.
    pub radius: f32,
}

/// What is behind everything.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sky {
    /// The same light from everywhere, with this radiance. `Even(0.0)` is dark.
    Even(f32),
    /// A clear sky from the horizon up, and nothing below.
    Day {
        /// Radiance at the horizon.
        low: Rgb,
        /// Radiance straight up.
        high: Rgb,
    },
    /// The same with the polarisation of a real sky: strongest at right angles to the Sun, whose
    /// direction this takes from [`Scene::sun`], and across the plane through the Sun (Rayleigh). The
    /// brightness is still that of the two colours.
    Clear {
        /// Radiance at the horizon.
        low: Rgb,
        /// Radiance straight up.
        high: Rgb,
        /// Part of the light that is polarised where that is strongest: about 0.75 on a clear day.
        most: f32,
    },
    /// Night with made-up stars.
    Stars(f32),
}

/// A mass that bends space. It is drawn only if a thing is at its place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mass {
    /// Where it is.
    pub place: Vec3,
    /// Its Schwarzschild radius in metres.
    pub radius: f32,
}

/// Things and light. Where two solids overlap, the one that comes first in the list counts.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// Everything in it.
    pub things: Vec<Thing>,
    /// A distant lamp.
    pub sun: Option<Sun>,
    /// What is behind everything.
    pub sky: Sky,
    /// Haze outside of all things.
    pub air: Haze,
    /// A mass that bends space. Paths can't aim at a lamp then, because nothing is straight, so
    /// lamps must be large enough to meet by chance. Air must be clear.
    pub mass: Option<Mass>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            things: Vec::new(),
            sun: None,
            sky: Sky::Even(0.0),
            air: Haze::NONE,
            mass: None,
        }
    }
}

/// Why a scene can't be drawn.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SceneError {
    /// More things than fit.
    #[error("a scene can have {MOST_THINGS} things, not {0}")]
    TooManyThings(usize),
    /// More things that light goes through than fit.
    #[error("light can go through {MOST_CLEAR} things of a scene, not {0}")]
    TooManyClear(usize),
    /// More lamps than fit.
    #[error("a scene can have {MOST_LAMPS} lamps, not {0}")]
    TooManyLamps(usize),
    /// A lamp with a shape that can't be one.
    #[error("thing {0} is a lamp, so it must be a ball, a sheet or a disc")]
    LampShape(usize),
    /// Glass without an inside.
    #[error("thing {0} is flat, so nothing can be inside it")]
    FlatGlass(usize),
    /// Gas in something that isn't a block.
    #[error("thing {0} is gas on a grid, so it must be a block")]
    GasShape(usize),
    /// Gas without cells, or in more than one thing.
    #[error("one thing in a scene can be gas on a grid, with 1 to 256 cells along each side")]
    GasCells,
    /// Colours from a grid on something without one.
    #[error("thing {0} has its colours on a grid, so its surface must be on one too")]
    PaintedShape(usize),
    /// A grid that is too small or too large.
    #[error("the grid of thing {0} must have 2 to {MOST_NODES} nodes along each side")]
    LevelNodes(usize),
    /// The outlines of all shapes together are too long.
    #[error("the shapes of a scene can have {most} rows in total, not {0}", most = super::tracer::MOST_ROWS)]
    TooManyRows(usize),
    /// An optic with a shape that it can't have.
    #[error("thing {0} can't be made of this and have such a shape")]
    OpticShape(usize),
    /// Haze around a mass.
    #[error("a scene with a mass can't have haze in the air")]
    HazeAroundMass,
    /// Gas that glows, for a film that knows the time.
    #[error("gas glows all the time, so its light can't be shown as a flash")]
    GlowNeverFlashes,
}

/// Most things in a scene.
pub const MOST_THINGS: usize = 48;
/// Most things of a scene that light goes through.
pub const MOST_CLEAR: usize = 32;
/// Most lamps, with the Sun.
pub const MOST_LAMPS: usize = 16;

/// Where a ray meets a thing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Met {
    /// Which thing.
    pub thing: usize,
    /// Distance along the ray.
    pub at: f64,
    /// Out of a solid, or to the front of a flat thing.
    pub normal: DVec3,
}

impl Thing {
    /// A thing that isn't turned.
    pub fn new(shape: Shape, matter: Matter, place: Vec3) -> Self {
        Self {
            shape,
            matter,
            place,
            turn: Quat::IDENTITY,
        }
    }

    /// The same thing, turned.
    pub fn turned(self, turn: Quat) -> Self {
        Self { turn, ..self }
    }

    /// Whether light goes through it.
    pub fn is_clear(&self) -> bool {
        match self.matter {
            Matter::Optic(optic) => optic.is_clear(self.shape.is_solid()),
            _ => matches!(
                self.matter,
                Matter::Glass { .. } | Matter::Stained { .. } | Matter::Cloud(_) | Matter::Gas(_)
            ),
        }
    }

    fn inward(&self, place: DVec3) -> DVec3 {
        turn_of(self).inverse() * (place - self.place.as_dvec3())
    }

    /// Whether a place is inside it.
    pub fn contains(&self, place: DVec3) -> bool {
        self.shape.contains(self.inward(place))
    }

    /// Where a ray crosses its surface: out of it if it starts `inside`, else into it.
    pub fn cross(&self, from: DVec3, along: DVec3, inside: bool) -> Option<(f64, DVec3)> {
        let turn = turn_of(self);
        let hit = self
            .shape
            .cross(self.inward(from), turn.inverse() * along, inside)?;
        Some((hit.at, turn * hit.normal))
    }
}

/// A unit quaternion in `f64`, whatever rounding did in `f32`.
fn turn_of(thing: &Thing) -> DQuat {
    thing.turn.as_dquat().normalize()
}

impl Scene {
    /// Check that a scene can be drawn.
    ///
    /// # Errors
    ///
    /// See [`SceneError`].
    pub fn check(&self) -> Result<(), SceneError> {
        if self.things.len() > MOST_THINGS {
            return Err(SceneError::TooManyThings(self.things.len()));
        }
        let clear = self.things.iter().filter(|thing| thing.is_clear()).count();
        if clear > MOST_CLEAR {
            return Err(SceneError::TooManyClear(clear));
        }
        let mut lamps = usize::from(self.sun.is_some());
        let mut gases = 0;
        for (index, thing) in self.things.iter().enumerate() {
            if let Matter::Lamp(_) = thing.matter {
                lamps += 1;
                if !matches!(
                    thing.shape,
                    Shape::Ball(_) | Shape::Sheet(_) | Shape::Disc(..)
                ) {
                    return Err(SceneError::LampShape(index));
                }
            }
            if let Matter::Gas(gas) = thing.matter {
                gases += 1;
                if thing.shape.half_block().is_none() {
                    return Err(SceneError::GasShape(index));
                }
                if gases > 1 || gas.cells.iter().any(|count| !(1..=256).contains(count)) {
                    return Err(SceneError::GasCells);
                }
            }
            if let Shape::Level(level) = &thing.shape {
                if !(level.nodes.iter()).all(|nodes| (2..=MOST_NODES).contains(nodes)) {
                    return Err(SceneError::LevelNodes(index));
                }
            } else if matches!(thing.matter, Matter::Painted | Matter::Stained { .. }) {
                return Err(SceneError::PaintedShape(index));
            }
            if let Matter::Optic(optic) = &thing.matter
                && !optic.fits(&thing.shape)
            {
                return Err(SceneError::OpticShape(index));
            }
            if thing.is_clear() && !thing.shape.is_solid() {
                return Err(SceneError::FlatGlass(index));
            }
        }
        if lamps > MOST_LAMPS {
            return Err(SceneError::TooManyLamps(lamps));
        }
        if self.mass.is_some() && self.air.scatter > 0.0 {
            return Err(SceneError::HazeAroundMass);
        }
        Ok(())
    }

    /// The first thing that a straight ray from outside of all solids meets. Clouds and gas don't
    /// count.
    pub fn pick(&self, from: DVec3, along: DVec3) -> Option<Met> {
        let mut best: Option<Met> = None;
        for (index, thing) in self.things.iter().enumerate() {
            if matches!(thing.matter, Matter::Cloud(_) | Matter::Gas(_)) {
                continue;
            }
            let inside = thing.is_clear() && thing.contains(from);
            if let Some((at, normal)) = thing.cross(from, along, inside)
                && best.is_none_or(|best| at < best.at)
            {
                best = Some(Met {
                    thing: index,
                    at,
                    normal,
                });
            }
        }
        best
    }

    /// Middle and radius of a ball that holds all things.
    pub fn bounds(&self) -> (Vec3, f32) {
        let mut low = Vec3::splat(f32::INFINITY);
        let mut high = Vec3::splat(f32::NEG_INFINITY);
        for thing in &self.things {
            let reach = thing.shape.reach();
            low = low.min(thing.place - reach);
            high = high.max(thing.place + reach);
        }
        if self.things.is_empty() {
            return (Vec3::ZERO, 1.0);
        }
        let middle = 0.5 * (low + high);
        let radius = self
            .things
            .iter()
            .map(|thing| thing.place.distance(middle) + thing.shape.reach())
            .fold(0.0, f32::max);
        (middle, radius)
    }
}

/// A camera without a lens, so everything is sharp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eye {
    /// Where it is.
    pub place: Vec3,
    /// Direction it looks in.
    pub ahead: Vec3,
    /// Direction that is up in the picture.
    pub up: Vec3,
    /// Angle from the lower to the upper edge of the picture, in radians.
    pub height: f32,
}

impl Eye {
    /// A camera at a place that looks at another one, with the sky up.
    pub fn looking(place: Vec3, target: Vec3, height: f32) -> Self {
        Self {
            place,
            ahead: (target - place).normalize(),
            up: Vec3::Y,
            height,
        }
    }

    /// The camera of a view matrix from the world to the space of the eye, which looks along
    /// `-z`.
    pub fn from_view(view: Mat4, height: f32) -> Self {
        let back = view.inverse();
        Self {
            place: back.transform_point3(Vec3::ZERO),
            ahead: back.transform_vector3(Vec3::NEG_Z).normalize(),
            up: back.transform_vector3(Vec3::Y).normalize(),
            height,
        }
    }

    /// To the right edge and to the upper edge of a picture, one unit ahead.
    pub fn edges(&self, aspect: f32) -> [Vec3; 2] {
        let ahead = self.ahead.normalize();
        let right = ahead.cross(self.up).normalize();
        let up = right.cross(ahead);
        let tall = libm::tanf(0.5 * self.height);
        [right * tall * aspect, up * tall]
    }

    /// Direction of a point of the picture, from (-1, -1) at the lower left to (1, 1).
    pub fn direction(&self, at: glam::Vec2, aspect: f32) -> DVec3 {
        let [right, up] = self.edges(aspect);
        (self.ahead.normalize() + right * at.x + up * at.y)
            .as_dvec3()
            .normalize()
    }
}
