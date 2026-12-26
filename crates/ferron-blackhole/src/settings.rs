//! What all pictures of gas and sky need to know: who looks, and how steps are taken.

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec4};

use crate::gas::MAX_BLOBS;
use crate::observer::Observer;
use crate::rays::{Kerr, Place, compass};

/// `struct Settings` in `shaders/settings.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct Uniforms {
    pub hole: [f32; 4],
    pub eye: [f32; 4],
    pub velocity: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub ahead: [f32; 4],
    pub view: [f32; 4],
    /// Over a gauss and for a temperature of one, how many critical frequencies the frequency at
    /// the eye is; light of one electron in a cm³ on one unit of length; `hν / (m c²)`; and
    /// `2 h ν³ / c²`.
    pub light: [f32; 4],
    /// How fast one electron in a cm³ and one gauss turn polarisation, and the frequency of an
    /// electron around one gauss over that at the eye.
    pub turn: [f32; 4],
    pub steps: [f32; 4],
    pub size: [u32; 4],
    pub gas: [[f32; 4]; 6],
    pub blobs: [[f32; 4]; 2 * MAX_BLOBS],
}

const _: () = {
    assert!(size_of::<Uniforms>() == 16 * (11 + 6 + 8));
    assert!(std::mem::offset_of!(Uniforms, light) == 112);
    assert!(std::mem::offset_of!(Uniforms, size) == 160);
    assert!(std::mem::offset_of!(Uniforms, gas) == 176);
    assert!(std::mem::offset_of!(Uniforms, blobs) == 272);
};

/// The longest path in steps.
const MAX_STEPS: u32 = 1200;

/// Who looks, and in which direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Eye {
    /// A telescope that is very far away, at the angle `theta` to the axis and `phi` around it.
    /// The shorter side of the picture is `width` wide, in units of the mass of the hole at its
    /// distance.
    Afar {
        theta: f64,
        phi: f64,
        width: f64,
        /// When the light arrives, as `t - r*`.
        time: f64,
        /// Where the axis of the hole points on the picture, from up towards the left. On the sky
        /// that is from north towards east.
        roll: f64,
    },
    /// Somebody near the hole. The shorter side of the picture shows this angle in radians.
    Near { observer: Observer, field: f64 },
}

impl Eye {
    /// The time at the eye.
    pub fn time(&self) -> f64 {
        match self {
            Self::Afar { time, .. } => *time,
            Self::Near { observer, .. } => observer.place.time,
        }
    }
}

impl Uniforms {
    /// All that doesn't depend on the gas.
    pub fn seen_from(kerr: Kerr, eye: &Eye, size: [u32; 2], reach: f64, fineness: f64) -> Self {
        let short = |vector: DVec4| vector.as_vec4().to_array();
        let [width, height] = size.map(f64::from);
        let least = width.min(height);
        let mut uniforms = Uniforms::zeroed();
        uniforms.hole = [
            kerr.spin as f32,
            kerr.horizon() as f32,
            kerr.inner_horizon() as f32,
            (1.0 / reach.max(20.0)) as f32,
        ];
        let middle = [0.5 * width, 0.5 * height].map(|at| at as f32);
        let pixel = match *eye {
            Eye::Afar {
                theta,
                phi,
                width,
                roll,
                ..
            } => {
                let eye = Place::new(0.0, 1.0, theta, phi).direction;
                let (south, east) = compass(eye);
                uniforms.eye = short(eye.extend(0.0));
                let (sin, cos) = libm::sincos(roll);
                uniforms.right = short((east * cos + south * sin).extend(0.0));
                uniforms.up = short((east * sin - south * cos).extend(0.0));
                width / least
            }
            Eye::Near { observer, field } => {
                let place = &observer.place;
                let metric: DMat4 = kerr.metric(place.radius, place.direction.z);
                uniforms.eye = short(place.direction.extend(1.0 / place.radius));
                uniforms.velocity = short(metric * observer.velocity);
                uniforms.right = short(metric * observer.right);
                uniforms.up = short(metric * observer.up);
                uniforms.ahead = short(metric * observer.ahead);
                2.0 * libm::tan(0.5 * field) / least
            }
        };
        // Times are counted from that of the eye.
        uniforms.view = [0.0, pixel as f32, middle[0], middle[1]];
        let fineness = fineness.max(0.05);
        uniforms.steps = [(0.25 / fineness) as f32, (1.0 / fineness) as f32, 1e-3, 0.0];
        uniforms.size = [size[0], size[1], MAX_STEPS, 0];
        uniforms
    }
}
