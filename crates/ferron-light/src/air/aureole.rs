//! The light right around the Sun.
//!
//! Drops and dust send much light on by a degree or two only. So the sky next to the Sun is up to thousands of times as
//! bright as elsewhere, and hardly any ray finds it by chance: each one that does is a bright dot. That light behaves
//! like that of the Sun, so it is counted there: the map of the sky doesn't have it, and photons and rays to the Sun
//! bring it. One who looks at the sky still sees everything where it is.

use std::f32::consts::PI;

use glam::Vec3;

use crate::Bands;

/// How far from the middle of the Sun it goes at most, in radians: 5°.
const REACH: f32 = 0.0873;
/// How many rings it has.
const RINGS: usize = 16;

/// The light around the Sun that counts as light of the Sun: what the sky there is brighter than at the edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Aureole {
    /// On a surface that faces the Sun, in lux.
    pub light: Bands,
    /// The angle from the middle of the Sun to the edge, in radians.
    pub reach: f32,
    /// Rings around the Sun with the same amount of light: 1 minus the cosine of the outer edge of each.
    pub rings: [f32; RINGS],
}

/// How far it goes for a Sun at an angle over the horizon, because no light comes from below. It ends before the disc
/// itself is at the horizon.
pub(crate) fn reach(over: f32) -> Option<f32> {
    let reach = over.min(REACH);
    (reach > 0.02).then_some(reach)
}

impl Aureole {
    /// Sum up its `light` over all directions. There may be none.
    pub fn new(sun: Vec3, reach: f32, light: impl Fn(Vec3) -> Bands) -> Option<Self> {
        // Rings that are up to 0.2° wide, and directions on each.
        const LOOKS: usize = 25;
        const AROUND: usize = 6;
        let (x, y) = sun.any_orthonormal_pair();
        // 1 minus the cosine, which stays exact for small angles.
        let far = |part: f32| {
            let half = libm::sinf(0.5 * reach * part / LOOKS as f32);
            2.0 * half * half
        };
        let mut all = Bands::NONE;
        let mut sums = [0.0_f32; LOOKS + 1];
        for i in 0..LOOKS {
            let angle = reach * (i as f32 + 0.5) / LOOKS as f32;
            let (out, on) = libm::sincosf(angle);
            let mut ring = Bands::NONE;
            for a in 0..AROUND {
                // Each ring is turned against the last one by the golden angle.
                let (sin, cos) =
                    libm::sincosf(2.4 * i as f32 + 2.0 * PI * a as f32 / AROUND as f32);
                ring += light(sun * on + (x * cos + y * sin) * out);
            }
            let solid = 2.0 * PI * (far(i as f32 + 1.0) - far(i as f32));
            let ring = ring * (solid / AROUND as f32);
            all += ring;
            sums[i + 1] = sums[i] + ring.luminance().max(0.0);
        }
        let whole = sums[LOOKS];
        if whole <= 0.0 {
            return None;
        }
        let rings = std::array::from_fn(|ring| {
            let wanted = whole * (ring + 1) as f32 / RINGS as f32;
            let i = sums.partition_point(|sum| *sum < wanted).clamp(1, LOOKS);
            let share = (wanted - sums[i - 1]) / (sums[i] - sums[i - 1]).max(1e-30);
            let (low, high) = (far(i as f32 - 1.0), far(i as f32));
            low + (high - low) * share.clamp(0.0, 1.0)
        });
        Some(Self {
            light: all,
            reach,
            rings,
        })
    }

    /// What it is like on the way to another one. If there is none at one end, it gets dark there.
    pub fn mix(a: Option<Self>, b: Option<Self>, share: f32) -> Option<Self> {
        let dark = |other: Self| Self {
            light: Bands::NONE,
            ..other
        };
        let (from, to) = (a.or(b.map(dark))?, b.or(a.map(dark))?);
        Some(Self {
            light: from.light * (1.0 - share) + to.light * share,
            reach: from.reach + (to.reach - from.reach) * share,
            rings: std::array::from_fn(|i| from.rings[i] + (to.rings[i] - from.rings[i]) * share),
        })
    }

    /// How much of the light of the Sun and this one is this one's.
    pub fn share(&self, sun: Bands) -> f32 {
        let own = self.light.luminance().max(0.0);
        own / (own + sun.luminance().max(0.0)).max(1e-30)
    }

    /// Directions with the same amount of light each.
    pub fn looks(&self, sun: Vec3) -> impl Iterator<Item = Vec3> {
        const AROUND: usize = 8;
        let (x, y) = sun.any_orthonormal_pair();
        let rings = self.rings;
        (0..RINGS * AROUND).map(move |i| {
            let (ring, a) = (i / AROUND, i % AROUND);
            let inner = if ring == 0 { 0.0 } else { rings[ring - 1] };
            let far = 0.5 * (inner + rings[ring]);
            let out = (far * (2.0 - far)).sqrt();
            let (sin, cos) = libm::sincosf(2.0 * PI * (a as f32 + 0.5) / AROUND as f32);
            sun * (1.0 - far) + (x * cos + y * sin) * out
        })
    }
}
