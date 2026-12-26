//! What light does because it is a wave: polarisation, and optics that change or need it.
//!
//! [`Optic`] is what a [`Thing`](super::scene::Thing) can be made of. A scene with one, or a
//! [`Filter`] in front of the camera, gets other shaders, in which each path carries the polarisation
//! of its light. Other scenes don't pay for that.

#[cfg(test)]
mod check;
pub mod complex;
pub mod crystal;
pub mod polar;

use glam::Vec3;

pub use crystal::Crystal;

use super::shape::Shape;
use super::spectrum::Glass;

/// Something whose effect comes from light being a wave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optic {
    /// A sheet that lets light through whose field lies along the `x` of the thing. It has to be a
    /// flat thing.
    Polariser(Polariser),
    /// A thin plate of a crystal between flat faces. It has to be a flat thing.
    Plate(Plate),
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
}

impl Needs {
    /// What both need together.
    pub(super) fn and(self, other: Self) -> Self {
        Self {
            polar: self.polar || other.polar,
        }
    }

    /// The first lines of the shaders. `rows` is where [`rows`] are in the tables.
    pub(super) fn first_lines(self, rows: usize) -> String {
        format!(
            "const OPTICS = {};\nconst OPTIC_ROWS: u32 = {rows}u;\n",
            self.polar
        )
    }

    /// What the shaders with `volume_matter.wgsl` need.
    pub(super) fn shader(self) -> &'static str {
        if self.polar {
            include_str!("../shaders/volume_optics.wgsl")
        } else {
            include_str!("../shaders/volume_optics_off.wgsl")
        }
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
}

/// Four numbers of the tables.
pub(super) type Row = [f32; 4];

/// Rows for the whole scene, in front of those of the things.
pub(super) const HEAD: usize = 4;

/// The rows for the whole scene. `edges` are the directions to the right and up in the picture.
pub(super) fn head(filter: Option<Filter>, [right, up]: [Vec3; 2], sky: SkyPolar) -> [Row; HEAD] {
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
    rows[2] = sky.sun.extend(0.0).to_array();
    rows
}

/// How the light of the sky is polarised.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct SkyPolar {
    /// Towards the Sun.
    pub(super) sun: Vec3,
    /// Largest part that is polarised.
    pub(super) most: f32,
}

impl Optic {
    /// Whether it is a solid that light goes through.
    pub fn is_clear(&self) -> bool {
        match self {
            Self::Polariser(_) | Self::Plate(_) => false,
        }
    }

    /// Whether this shape can be made of it.
    pub(super) fn fits(&self, shape: &Shape) -> bool {
        match self {
            Self::Polariser(_) | Self::Plate(_) => {
                matches!(shape, Shape::Sheet(_) | Shape::Disc(..))
            }
        }
    }

    /// Whether light keeps sharp edges after it.
    pub(super) fn is_smooth(&self) -> bool {
        true
    }

    pub(super) fn needs(&self) -> Needs {
        Needs { polar: true }
    }

    /// What the shader calls its matter.
    pub(super) fn matter(&self) -> u32 {
        match self {
            Self::Polariser(_) | Self::Plate(_) => 6,
        }
    }

    /// The glass that it is, or that is around it.
    pub(super) fn glass(&self) -> Option<Glass> {
        None
    }

    /// The numbers for the shader, at four wavelengths in nanometres. Their count is always the same
    /// for the same optic.
    pub(super) fn rows(&self, lengths: [f64; 4]) -> Vec<Row> {
        match *self {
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
