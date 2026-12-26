//! Where a picture is seen from.

use glam::Vec3;

/// A camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    /// Where it is.
    pub at: Vec3,
    /// The direction in which it looks.
    pub ahead: Vec3,
    /// Roughly up. The camera isn't tilted against this.
    pub up: Vec3,
    /// The angle that fits in the picture from top to bottom, in radians.
    pub fov: f32,
}

impl Eye {
    /// Look from one place at another, with y up and an angle of 60° from top to bottom.
    pub fn towards(at: Vec3, target: Vec3) -> Self {
        Self {
            at,
            ahead: target - at,
            up: Vec3::Y,
            fov: std::f32::consts::FRAC_PI_3,
        }
    }

    /// From the middle of a picture at a distance of 1 to its right and upper edge, and the direction
    /// ahead. `aspect` is its width over its height.
    pub(crate) fn axes(&self, aspect: f32) -> [Vec3; 3] {
        let ahead = self.ahead.normalize_or(Vec3::NEG_Z);
        let right = ahead
            .cross(self.up)
            .try_normalize()
            .unwrap_or_else(|| ahead.any_orthonormal_vector());
        let half = libm::tanf(self.fov / 2.0);
        [right * half * aspect, right.cross(ahead) * half, ahead]
    }

    /// How wide a pixel is at a distance of 1.
    pub(crate) fn spread(&self, height: u32) -> f32 {
        2.0 * libm::tanf(self.fov / 2.0) / height as f32
    }
}
