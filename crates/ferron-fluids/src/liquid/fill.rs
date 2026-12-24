//! The liquid to start with.

use ferron_core::Dim;

/// Particles of liquid.
#[derive(Clone, Debug, PartialEq)]
pub struct Fill<D: Dim> {
    /// Where they are.
    pub positions: Vec<D::Vec>,
    /// How fast they move.
    pub velocities: Vec<D::Vec>,
    /// Which of the liquids in the settings each of them is.
    pub kinds: Vec<u32>,
}

impl<D: Dim> Default for Fill<D> {
    fn default() -> Self {
        Self {
            positions: vec![],
            velocities: vec![],
            kinds: vec![],
        }
    }
}

impl<D: Dim> Fill<D> {
    /// How many particles there are.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Add one at rest.
    pub fn push(&mut self, position: D::Vec, kind: u32) {
        self.positions.push(position);
        self.velocities.push(D::vec(|_| 0.0));
        self.kinds.push(kind);
    }

    /// Fill a box with liquid at rest. The particles stay half of `spacing` away from its sides.
    pub fn block(&mut self, spacing: f32, lower: D::Vec, size: D::Vec, kind: u32) {
        self.shape(spacing, lower, size, |_| Some(kind));
    }

    /// Fill a ball, or a disc in 2D, with liquid at rest.
    pub fn ball(&mut self, spacing: f32, centre: D::Vec, radius: f32, kind: u32) {
        let lower = centre - D::vec(|_| radius);
        self.shape(spacing, lower, D::vec(|_| 2.0 * radius), |place| {
            let away = place - centre;
            let squared: f32 = (0..D::AXES).map(|axis| away[axis] * away[axis]).sum();
            (squared < radius * radius).then_some(kind)
        });
    }

    /// Fill a box with liquid at rest, with the kind that `kind` says for each place, or none.
    pub fn shape(
        &mut self,
        spacing: f32,
        lower: D::Vec,
        size: D::Vec,
        mut kind: impl FnMut(D::Vec) -> Option<u32>,
    ) {
        // Boxes that are a whole number of particles wide shouldn't lose one to rounding.
        let counts = D::per_axis(|axis| ((size[axis] / spacing + 1e-3) as u32).max(1));
        let total: u32 = (0..D::AXES).map(|axis| counts[axis]).product();
        for number in 0..total {
            let mut rest = number;
            let place = D::vec(|axis| {
                let step = rest % counts[axis];
                rest /= counts[axis];
                lower[axis] + (step as f32 + 0.5) * spacing
            });
            if let Some(kind) = kind(place) {
                self.push(place, kind);
            }
        }
    }

    /// Give all particles from number `first` on this velocity.
    pub fn moving(&mut self, first: usize, velocity: D::Vec) {
        for v in self.velocities.iter_mut().skip(first) {
            *v = velocity;
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::{Vec2, Vec3};
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn shapes_have_the_right_volume() {
        let mut fill = Fill::<D2>::default();
        fill.block(0.1, Vec2::new(1.0, 2.0), Vec2::new(0.5, 0.3), 1);
        assert_eq!(fill.len(), 15);
        let first = fill.positions[0];
        assert!(first.distance(Vec2::new(1.05, 2.05)) < 1e-6, "{first}");
        fill.moving(10, Vec2::X);
        assert_eq!(fill.velocities[9], Vec2::ZERO);
        assert_eq!(fill.velocities[10], Vec2::X);

        let mut fill = Fill::<D3>::default();
        fill.ball(0.05, Vec3::ONE, 0.5, 0);
        let volume = fill.len() as f32 * 0.05 * 0.05 * 0.05;
        let exact = std::f32::consts::FRAC_PI_6;
        assert!((volume / exact - 1.0).abs() < 0.02, "{volume}");
    }
}
