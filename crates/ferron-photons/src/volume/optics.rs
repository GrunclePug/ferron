//! What light does because it is a wave: polarisation, and optics that change or need it.
//!
//! [`Optic`] is what a [`Thing`](super::scene::Thing) can be made of. A scene with one, or a
//! [`Filter`] in front of the camera, gets other shaders, in which each path carries the polarisation
//! of its light. Other scenes don't pay for that.

#[cfg(test)]
mod check;
pub mod complex;
pub mod crystal;
pub mod film;
pub mod grating;
pub mod ice;
pub mod mie;
pub(super) mod mirror;
pub mod opening;
pub mod polar;
pub mod soap;
pub mod speckle;
pub mod stress;

use glam::Vec3;

pub use crystal::{Block, Crystal};
pub use film::{Film, FilmMap, Index, Layer};
pub use grating::{Grating, Grooves};
pub use ice::{Crystals, Ice};
pub use mie::Mist;
pub(super) use mirror::{Mirror, MirrorFill};
pub use opening::Opening;
pub(super) use opening::{Pass as OpeningPass, Spread};
pub use soap::{Bubble, Soap};
pub(super) use speckle::{PLACES, Speckle};
pub use stress::{Load, StressMap, Stressed};

use super::shape::Shape;
use super::spectrum::{Glass, Metal, SAMPLES, Spectrum};

/// Something whose effect comes from light being a wave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optic {
    /// A sheet that lets light through whose field lies along the `x` of the thing. It has to be a
    /// flat thing.
    Polariser(Polariser),
    /// A thin plate of a crystal between flat faces. It has to be a flat thing.
    Plate(Plate),
    /// A thin film with the same medium on both sides, such as a skin of soap water in air. It can be
    /// a flat thing, or a ball that is filled with air.
    Skin(Film),
    /// Glass or metal with a thin film on it.
    Coated(Base, Film),
    /// Clear plastic or glass with a load on it.
    Stressed(Stressed),
    /// A block of a crystal that splits light in two. The thing has to be a solid.
    Crystal(Block),
    /// Metal with fine grooves, such as a disc with music. It has to be a flat thing.
    Grating(Grating),
}

/// What is below a film.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Base {
    /// Clear glass, or water. The thing has to be a solid.
    Glass(Glass),
    /// Metal.
    Metal {
        /// Which one.
        metal: Metal,
        /// From 0 to 1. It counts for all sides of the film alike.
        roughness: f32,
    },
    /// Something dark, such as the shell of a beetle, with the real and the imaginary part of its index.
    Dark {
        /// Both parts.
        index: [f32; 2],
        /// From 0 to 1.
        roughness: f32,
    },
}

/// Polarising film.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Polariser {
    /// Part of the light that gets through if its field lies along `x`.
    pub along: f32,
    /// The same if it lies along `y`.
    pub across: f32,
    /// Index of refraction of the plastic or glass around it, whose faces reflect a part of the light.
    pub index: f32,
}

impl Polariser {
    /// One that stops all light in one direction and none in the other, without faces.
    pub const PERFECT: Self = Self {
        along: 1.0,
        across: 0.0,
        index: 1.0,
    };
    /// About like the film on a screen: it takes away a part of all light, and lets a little of the
    /// wrong light through.
    pub const FILM: Self = Self {
        along: 0.86,
        across: 0.0002,
        index: 1.5,
    };
}

/// A plate of a crystal that is so thin that both waves in it leave it together, so that one only
/// falls behind the other. A wave plate, for example.
///
/// Light that is reflected inside of it several times counts, but without its phase.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plate {
    /// What it is made of.
    pub crystal: Crystal,
    /// How thick it is, in metres.
    pub thickness: f32,
    /// Direction of the axis of the crystal, in the frame of the thing, whose `z` is across the plate.
    pub axis: Vec3,
}

impl Plate {
    /// The thinnest plate, with its axis along `x`, in which one wave falls behind the other by a part
    /// of this wavelength in nanometres.
    pub fn wave(crystal: Crystal, part: f32, nanometres: f32) -> Self {
        let spread = crystal.spread(f64::from(nanometres)).abs();
        Self {
            crystal,
            thickness: (f64::from(part * nanometres) * 1e-9 / spread) as f32,
            axis: Vec3::X,
        }
    }
}

/// A filter right in front of the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Filter {
    /// Direction of the field that gets through, in radians from the right edge of the picture towards
    /// the upper one.
    pub angle: f32,
    /// Which light it lets through.
    pub kind: FilterKind,
}

/// Which light a [`Filter`] lets through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterKind {
    /// Light whose field lies in one direction.
    #[default]
    Line,
    /// Light whose field turns like a right hand around its way.
    RightHand,
    /// Light whose field turns the other way.
    LeftHand,
}

/// What the shaders have to know for a scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Needs {
    /// Paths carry their polarisation. All others need this too.
    pub(super) polar: bool,
    pub(super) films: bool,
    pub(super) stress: bool,
    pub(super) crystals: bool,
    pub(super) gratings: bool,
    pub(super) clouds: bool,
    pub(super) ice: bool,
    /// The camera has an [`Opening`]. Nothing else needs to know that.
    pub(super) opening: bool,
}

impl Needs {
    /// What both need together.
    pub(super) fn and(self, other: Self) -> Self {
        Self {
            polar: self.polar || other.polar,
            films: self.films || other.films,
            stress: self.stress || other.stress,
            crystals: self.crystals || other.crystals,
            gratings: self.gratings || other.gratings,
            clouds: self.clouds || other.clouds,
            ice: self.ice || other.ice,
            opening: self.opening || other.opening,
        }
    }

    /// The first lines of the shaders. `rows` is where [`rows`] are in the tables.
    pub(super) fn first_lines(self, rows: usize) -> String {
        let flags = [
            ("OPTICS", self.polar),
            ("FILMS", self.films),
            ("STRESS", self.stress),
            ("CRYSTALS", self.crystals),
            ("GRATINGS", self.gratings),
            ("CLOUDS", self.clouds),
            ("ICE", self.ice),
            ("OPENING", self.opening),
        ];
        let flags = flags.map(|(name, needed)| format!("const {name} = {needed};\n"));
        format!("{}const OPTIC_ROWS: u32 = {rows}u;\n", flags.concat())
    }

    /// What the shaders with `volume_matter.wgsl` need.
    pub(super) fn shader(self) -> String {
        if !self.polar {
            return include_str!("../shaders/volume_optics_off.wgsl").to_owned();
        }
        let pick = |needed: bool, with: &'static str, without: &'static str| {
            if needed { with } else { without }
        };
        [
            include_str!("../shaders/volume_optics.wgsl"),
            pick(
                self.films,
                include_str!("../shaders/volume_films.wgsl"),
                include_str!("../shaders/volume_films_off.wgsl"),
            ),
            pick(
                self.stress,
                include_str!("../shaders/volume_stress.wgsl"),
                include_str!("../shaders/volume_stress_off.wgsl"),
            ),
            pick(
                self.crystals,
                include_str!("../shaders/volume_crystal.wgsl"),
                include_str!("../shaders/volume_crystal_off.wgsl"),
            ),
            pick(
                self.gratings,
                include_str!("../shaders/volume_grating.wgsl"),
                include_str!("../shaders/volume_grating_off.wgsl"),
            ),
            pick(
                self.clouds,
                include_str!("../shaders/volume_cloud.wgsl"),
                include_str!("../shaders/volume_cloud_off.wgsl"),
            ),
            pick(
                self.ice,
                include_str!("../shaders/volume_ice.wgsl"),
                include_str!("../shaders/volume_ice_off.wgsl"),
            ),
        ]
        .concat()
    }

    /// What the paths from the lamps need besides.
    pub(super) fn light_shader(self) -> &'static str {
        if self.polar {
            include_str!("../shaders/volume_optics_light.wgsl")
        } else {
            "fn leave_polar(slot: u32, back: vec3<f32>) {\n}\n\
             fn polar_show(v: Vertex, out: vec3<f32>, light: Light) -> Light {\n    \
             return Light(1.0);\n}\n"
        }
    }

    /// What the paths from the eye need besides.
    pub(super) fn eye_shader(self) -> &'static str {
        if self.polar {
            include_str!("../shaders/volume_optics_eye.wgsl")
        } else {
            "fn polar_meet(v: Vertex, index: u32, back: vec3<f32>, light: Light) -> Light {\n    \
             return Light(1.0);\n}\n\
             fn polar_join(v: Vertex, there: Vertex, index: u32, along: vec3<f32>, light: Light, \
             light_there: Light) -> Light {\n    return Light(1.0);\n}\n"
        }
    }

    /// Where the light of a path from the eye goes besides the film.
    pub(super) fn keep_shader(self) -> &'static str {
        if self.opening {
            include_str!("../shaders/volume_opening_keep.wgsl")
        } else {
            "fn keep_light(pixel: u32, light: Light) {\n}\n"
        }
    }
}

/// Four numbers of the tables.
pub(super) type Row = [f32; 4];

/// Rows for the whole scene, in front of those of the things.
pub(super) const HEAD: usize = 4;

/// Most rows of one optic: a film with all its layers and its table.
pub(super) const MOST_OPTIC_ROWS: usize = 4 + 2 * film::MOST_LAYERS + 4 * MIRROR_STEPS as usize;

/// The rows for the whole scene. `edges` are the directions to the right and up in the picture, and the
/// tables of its clouds and its ice start at `first`.
pub(super) fn head(
    filter: Option<Filter>,
    [right, up]: [Vec3; 2],
    sky: SkyPolar,
    first: [u32; 2],
) -> [Row; HEAD] {
    let mut rows = [[0.0; 4]; HEAD];
    if let Some(filter) = filter {
        let (right, up) = (right.normalize(), up.normalize());
        let (q, v) = match filter.kind {
            FilterKind::Line => (1.0, 0.0),
            FilterKind::RightHand => (0.0, 1.0),
            FilterKind::LeftHand => (0.0, -1.0),
        };
        rows[0] = [q, v, 0.5, 0.0];
        let (sine, cosine) = (libm::sinf(filter.angle), libm::cosf(filter.angle));
        rows[1] = (up * cosine - right * sine).extend(1.0).to_array();
    }
    rows[0][3] = sky.most;
    rows[2] = sky.sun.extend(sky.near * sky.near).to_array();
    rows[3] = [first[0] as f32, first[1] as f32, 0.0, 0.0];
    rows
}

/// Where the Sun is, and how the light of the sky is polarised.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct SkyPolar {
    /// Towards the Sun.
    pub(super) sun: Vec3,
    /// A little more than the radius of its disc, in radians. Zero if there is none.
    pub(super) near: f32,
    /// Largest part that is polarised.
    pub(super) most: f32,
}

impl Optic {
    /// Whether light goes into a thing that is made of it, which may be `solid` or flat.
    pub fn is_clear(&self, solid: bool) -> bool {
        match self {
            Self::Polariser(_) | Self::Plate(_) | Self::Grating(_) => false,
            // A bubble is a solid of air.
            Self::Skin(_) => solid,
            Self::Coated(base, _) => matches!(base, Base::Glass(_)),
            Self::Stressed(_) | Self::Crystal(_) => true,
        }
    }

    /// Whether this shape can be made of it.
    pub(super) fn fits(&self, shape: &Shape) -> bool {
        match self {
            Self::Polariser(_) | Self::Plate(_) | Self::Grating(_) => {
                matches!(shape, Shape::Sheet(_) | Shape::Disc(..))
            }
            Self::Skin(_) => {
                matches!(shape, Shape::Sheet(_) | Shape::Disc(..) | Shape::Ball(_))
            }
            Self::Coated(..) => true,
            Self::Stressed(_) => matches!(shape, Shape::Cut(_) | Shape::Turned(_)),
            Self::Crystal(_) => shape.is_solid(),
        }
    }

    /// Whether light keeps sharp edges after it.
    pub(super) fn is_smooth(&self) -> bool {
        self.roughness() < super::tracer::GUIDED
    }

    /// Whether the shader follows light that it reflects in more than one direction.
    fn is_rough(&self) -> bool {
        self.roughness() >= super::tracer::SMOOTH
    }

    /// Of metal and dark things, from 0 to 1.
    pub(super) fn roughness(&self) -> f32 {
        match self {
            Self::Coated(Base::Metal { roughness, .. } | Base::Dark { roughness, .. }, _) => {
                *roughness
            }
            _ => 0.0,
        }
    }

    pub(super) fn needs(&self) -> Needs {
        Needs {
            polar: true,
            films: matches!(self, Self::Skin(_) | Self::Coated(..)),
            stress: matches!(self, Self::Stressed(_)),
            crystals: matches!(self, Self::Crystal(_)),
            gratings: matches!(self, Self::Grating(_)),
            clouds: false,
            ice: false,
            opening: false,
        }
    }

    /// What the shader calls its matter.
    pub(super) fn matter(&self) -> u32 {
        match self {
            Self::Polariser(_) | Self::Plate(_) | Self::Skin(_) => 6,
            Self::Coated(Base::Glass(_), _) | Self::Stressed(_) | Self::Crystal(_) => 3,
            Self::Coated(..) | Self::Grating(_) => 1,
        }
    }

    /// The glass that it is, or that is around it.
    pub(super) fn glass(&self) -> Option<Glass> {
        match self {
            Self::Coated(Base::Glass(glass), _) => Some(*glass),
            Self::Stressed(stressed) => Some(stressed.glass),
            _ => None,
        }
    }

    /// The real and the imaginary part of its index, if it is metal or dark.
    pub(super) fn metal(&self) -> Option<[Spectrum; 2]> {
        match self {
            Self::Coated(Base::Metal { metal, .. }, _) | Self::Grating(Grating { metal, .. }) => {
                Some(metal.index())
            }
            Self::Coated(Base::Dark { index, .. }, _) => {
                Some(index.map(|part| Spectrum([part; SAMPLES])))
            }
            _ => None,
        }
    }

    /// Whether it is rough, below a film whose thickness changes from place to place.
    fn is_varied(&self) -> bool {
        matches!(self, Self::Coated(Base::Metal { .. } | Base::Dark { .. }, film) if film.map.is_some())
            && self.is_rough()
    }

    /// What it needs a [`Mirror`] for.
    pub(super) fn varied<'a>(&self, films: &'a [FilmMap]) -> Option<(Film, &'a FilmMap)> {
        match self {
            Self::Coated(_, film) if self.is_varied() => {
                Some((*film, films.get(film.map? as usize)?))
            }
            _ => None,
        }
    }

    /// The numbers for the shader, at four wavelengths in nanometres. Their count is always the same
    /// for the same optic on the same shape.
    pub(super) fn rows(&self, shape: &Shape, lengths: [f64; 4], maps: &Maps) -> Vec<Row> {
        match *self {
            Self::Skin(film) => film_rows(&film, 3.0, lengths, &maps.films),
            Self::Coated(_, film) => {
                let mut rows = film_rows(&film, 4.0, lengths, &maps.films);
                if self.is_varied() {
                    // `film_mirror` works without a table too, but slowly.
                    let (mirror, first) = maps
                        .mirror
                        .map_or(([0.0; 4], 0), |(mirror, first)| (mirror.row(), first));
                    rows[3][3] = first as f32;
                    rows.push(mirror);
                } else if let Some(index) = self.metal().filter(|_| self.is_rough()) {
                    rows[0][3] = rows.len() as f32;
                    rows.extend(mirror_rows(&film, index, lengths));
                }
                rows
            }
            Self::Stressed(stressed) => stressed.rows(shape, lengths, maps).to_vec(),
            Self::Crystal(block) => block.rows(lengths).to_vec(),
            Self::Grating(grating) => {
                let own = maps.gratings.iter().find(|(own, _)| *own == grating);
                grating
                    .rows(lengths, own.map_or(0, |(_, first)| *first))
                    .to_vec()
            }
            Self::Polariser(Polariser {
                along,
                across,
                index,
            }) => vec![[1.0, index, along, across]],
            Self::Plate(Plate {
                crystal,
                thickness,
                axis,
            }) => {
                let index = lengths.map(|length| crystal.index(length));
                let middle = 0.5 * index.iter().flatten().sum::<f64>() / 4.0;
                vec![
                    [2.0, middle as f32, 0.0, 0.0],
                    index.map(|[ordinary, _]| ordinary as f32),
                    index.map(|[_, other]| other as f32),
                    lengths.map(|length| {
                        (std::f64::consts::TAU * f64::from(thickness) / (length * 1e-9)) as f32
                    }),
                    axis.normalize_or(Vec3::X).extend(0.0).to_array(),
                ]
            }
        }
    }
}

/// Where the maps of the scene are in the tables: first row, columns and rows of each.
#[derive(Debug, Clone, Default)]
pub(super) struct Maps {
    pub(super) films: Vec<[u32; 3]>,
    pub(super) stresses: Vec<[u32; 3]>,
    /// What each of the latter covers.
    pub(super) halves: Vec<[f32; 2]>,
    /// First row of the table of each grating.
    pub(super) gratings: Vec<(Grating, u32)>,
    /// The table of the thing whose rows are asked for, and its first row.
    pub(super) mirror: Option<(Mirror, u32)>,
}

/// What `film_change` in `shaders/volume_films.wgsl` reads.
fn film_rows(film: &Film, kind: f32, lengths: [f64; 4], maps: &[[u32; 3]]) -> Vec<Row> {
    let layers: Vec<&Layer> = film.used().collect();
    let mut thick = [0.0; 4];
    for (thick, layer) in thick.iter_mut().zip(&layers) {
        *thick = layer.thickness;
    }
    let map = film.map.and_then(|map| maps.get(map as usize));
    let [first, across, down] = map.map_or([0.0; 3], |map| map.map(|number| number as f32));
    let times = film.times.clamp(1, film::MOST_TIMES);
    let mut rows = vec![
        [kind, layers.len() as f32, times as f32, 0.0],
        thick,
        lengths.map(|length| (std::f64::consts::TAU / length) as f32),
        [first, across, down, 0.0],
    ];
    for layer in layers {
        let index = lengths.map(|length| layer.index.at(length));
        rows.push(index.map(|index| index.re as f32));
        rows.push(index.map(|index| index.im as f32));
    }
    rows
}

/// Steps of the table of `film_mirror` in `shaders/volume_films.wgsl`, `MIRROR_STEPS` there.
const MIRROR_STEPS: u32 = 64;

/// That table, for a film in air.
fn mirror_rows(film: &Film, [n, k]: [Spectrum; 2], lengths: [f64; 4]) -> impl Iterator<Item = Row> {
    let behind = lengths.map(|length| complex::complex(n.at(length), k.at(length)));
    (0..MIRROR_STEPS).flat_map(move |step| {
        // The formulas have no value for light along the surface, which reflects all of it.
        let cosine = f64::from(step.max(1)) / f64::from(MIRROR_STEPS - 1);
        let cosine = if step == 0 { 1e-4 } else { cosine };
        let changes = [0, 1, 2, 3].map(|i| {
            let coat = film.at(lengths[i], 1.0, behind[i], cosine, 1.0);
            coat.reflection()
        });
        [
            changes.map(|change| change.whole as f32),
            changes.map(|change| change.cross as f32),
            changes.map(|change| change.twist.re as f32),
            changes.map(|change| change.twist.im as f32),
        ]
    })
}
