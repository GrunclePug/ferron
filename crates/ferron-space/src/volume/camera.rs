//! Where one looks from.

use ferron_core::glam::{DMat3, DVec2, DVec3};

/// A camera. Its place is in `f64`, and everything the graphics card gets is relative to it, so
/// nothing shakes, however far it is from the Sun.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Seen from the middle of all masses, in km.
    pub place: DVec3,
    /// To the right in the picture.
    pub right: DVec3,
    /// Up in the picture.
    pub up: DVec3,
    /// Into the picture.
    pub ahead: DVec3,
    /// The angle that fits in the picture from top to bottom, in radians.
    pub field: f64,
}

impl Camera {
    /// Look from a place into a direction, with `up` up.
    pub fn new(place: DVec3, ahead: DVec3, up: DVec3, field: f64) -> Self {
        let ahead = ahead.normalize_or(DVec3::X);
        let right = ahead
            .cross(up)
            .try_normalize()
            .unwrap_or_else(|| ahead.any_orthonormal_vector());
        Self {
            place,
            right,
            up: right.cross(ahead),
            ahead,
            field,
        }
    }

    /// Look at another place.
    pub fn at(place: DVec3, target: DVec3, up: DVec3, field: f64) -> Self {
        Self::new(place, target - place, up, field)
    }

    /// Turn the camera to the right and up, in radians.
    #[must_use]
    pub fn turned(&self, right: f64, up: f64) -> Self {
        let (a, b) = (libm::sincos(right), libm::sincos(up));
        let ahead = (self.ahead * a.1 + self.right * a.0) * b.1 + self.up * b.0;
        Self::new(self.place, ahead, self.up, self.field)
    }

    /// From space to right, up and back.
    pub(crate) fn axes(&self) -> DMat3 {
        DMat3::from_cols(self.right, self.up, -self.ahead).transpose()
    }

    /// Half the size of the picture at a distance of 1, for its width against its height.
    pub fn half(&self, aspect: f64) -> DVec2 {
        let tall = libm::tan(0.5 * self.field);
        DVec2::new(tall * aspect, tall)
    }

    /// Where something is in the picture: right and up from the middle, with 1 at the upper edge,
    /// and how far ahead. `away` is from the camera. `None` if it is behind.
    pub fn project(&self, away: DVec3) -> Option<(DVec2, f64)> {
        let depth = away.dot(self.ahead);
        let tall = libm::tan(0.5 * self.field);
        (depth > 0.0).then(|| {
            let place = DVec2::new(away.dot(self.right), away.dot(self.up));
            (place / (depth * tall), depth)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn things_appear_where_the_camera_looks() {
        let camera = Camera::at(DVec3::new(1.0, 2.0, 3.0), DVec3::ZERO, DVec3::Z, 0.5);
        let (middle, depth) = camera.project(-camera.place).expect("it is ahead");
        assert!(middle.length() < 1e-12);
        assert!((depth - libm::sqrt(14.0)).abs() < 1e-12);
        let edge = camera.turned(0.0, 0.25).ahead;
        let (edge, _) = camera.project(edge).expect("it is ahead");
        assert!((edge - DVec2::Y).length() < 1e-12, "{edge}");
        assert!(camera.project(camera.place).is_none());
        let axes = camera.axes();
        assert!((axes.determinant() - 1.0).abs() < 1e-12);
        // Straight up, any side will do.
        let up = Camera::new(DVec3::ZERO, DVec3::Z, DVec3::Z, 1.0);
        assert!((up.axes().determinant() - 1.0).abs() < 1e-12);
    }
}
