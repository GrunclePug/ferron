//! Speckle: the grains that a laser makes of everything rough.
//!
//! Light from the places of a rough surface within one spot of the camera's blur arrives with phases that
//! have nothing to do with each other. White light has forgotten its phases long before they matter, but
//! light of a laser adds up as waves. So the field in the picture is a sum of random waves, and its square
//! has grains, some black and some several times as bright as the mean (Goodman 2007). Their size follows
//! only from the wavelength and the opening of the camera, not from the surface.
//!
//! Bar et al. (2019) and Steinberg and Yan (2021) find the statistics of that field in haze and for rough
//! surfaces, and then draw a field with them. Here the only statistics are those of the opening. The field
//! at each point of the opening is a random number, because light from the whole picture meets there, so
//! the picture is the sum of plane waves from there. [`PLACES`] of them, at random places of the opening,
//! are enough: the light of a single wave more or less hardly shows. The pattern is a factor with a mean of
//! one, so it can wait until the picture is shown, after a denoiser that would take it for noise.
//!
//! This is right for a surface that is rough by more than a wavelength, small in angle against its distance,
//! and lit by one laser. A mirror or a clear sky would have no grains in nature, and have them here.

use glam::{Vec2, Vec3, dvec2, vec3};
use std::f64::consts::TAU;

use super::super::scene::Eye;
use super::opening::Opening;

/// Places in the opening that send a wave each: `PLACES` in `shaders/volume_speckle.wgsl`.
pub(in super::super) const PLACES: usize = 128;
/// The shader adds up the light at this many places along each edge of a pixel: `PARTS` there.
const PARTS: f64 = 4.0;

/// How the shader draws the grains.
#[derive(Clone, Copy)]
pub(in super::super) struct Speckle {
    /// Two directions that stay when the camera turns, by its right, its upper edge and ahead.
    pub(in super::super) across: Vec3,
    pub(in super::super) along: Vec3,
    /// How much of the light has grains, because some are too small for the shader.
    pub(in super::super) strength: f32,
    /// Two phases for each unit of the direction, the phase of the first pattern, and by how much the one of
    /// the second differs.
    pub(in super::super) places: [[f32; 4]; PLACES],
}

/// Random numbers from 0 to 1 (SplitMix64).
fn random(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut bits = *state;
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    bits ^= bits >> 31;
    (bits >> 11) as f64 / (1_u64 << 53) as f64
}

impl Speckle {
    /// Nothing to draw.
    pub(in super::super) const NONE: Self = Self {
        across: Vec3::X,
        along: Vec3::Y,
        strength: 0.0,
        places: [[0.0; 4]; PLACES],
    };

    /// The pattern that an eye sees. `pixel` is the size of a pixel as an angle in the middle of the
    /// picture.
    ///
    /// An eye that has moved by more than the width of its opening gets light from the same places with
    /// other phases, so it sees another pattern. While it only turns, the pattern stays where it is, up to
    /// about 14 degrees. Then there is another one.
    pub(in super::super) fn new(
        eye: &Eye,
        opening: &Opening,
        nanometres: f64,
        pixel: Vec2,
    ) -> Self {
        let ahead = eye.ahead.normalize();
        let snapped = |way: Vec3| (4.0 * way).round() / 4.0;
        let [right, up] = eye.edges(1.0).map(Vec3::normalize);
        let base = snapped(ahead);
        let across = base.cross(snapped(up)).normalize_or(right);
        let along = across.cross(base).normalize_or(up);
        let mut state = 0;
        for part in [eye.place, base, across].iter().flat_map(Vec3::to_array) {
            // Zero has two signs.
            state = (state ^ u64::from((part + 0.0).to_bits())).wrapping_mul(0x0100_0000_01b3);
            random(&mut state);
        }
        let seen = |way: Vec3| vec3(way.dot(right), way.dot(up), way.dot(ahead));
        let waves = opening.waves(nanometres);
        Self {
            across: seen(across),
            along: seen(along),
            strength: opening.kept(nanometres, pixel) as f32,
            places: std::array::from_fn(|_| {
                let place = (waves * opening.somewhere(|| random(&mut state))).as_vec2();
                let mut phase = || (TAU * random(&mut state)) as f32;
                [place.x, place.y, phase(), phase()]
            }),
        }
    }
}

/// Part of a wave's light that is left after the mean over a pixel: `phase` is by how much its phase
/// changes from one edge to the other.
fn smoothed(phase: f64) -> f64 {
    let half = 0.5 * phase;
    if half.abs() < 1e-6 {
        return 1.0;
    }
    let part = libm::sin(half) / half;
    part * part
}

/// The same for the mean over [`PARTS`] places.
fn sampled(phase: f64) -> f64 {
    let step = 0.5 * phase / PARTS;
    let below = PARTS * libm::sin(step);
    if below.abs() < 1e-6 {
        return 1.0;
    }
    let part = libm::sin(PARTS * step) / below;
    part * part
}

impl Opening {
    /// Somewhere in the opening, if the circle through its corners has a radius of one.
    fn somewhere(&self, mut random: impl FnMut() -> f64) -> glam::DVec2 {
        // A random place in the square around it is inside with a chance of 0.3 at least.
        for _ in 0..64 {
            let place = dvec2(2.0 * random() - 1.0, 2.0 * random() - 1.0);
            if self.holds(place) {
                return place;
            }
        }
        glam::DVec2::ZERO
    }

    /// The mean of something over pairs of waves from the opening. It gets by how much their phases change
    /// from one edge of a pixel to the other.
    fn over_pairs(&self, nanometres: f64, pixel: Vec2, value: impl Fn(f64, f64) -> f64) -> f64 {
        const PAIRS: u32 = 4096;
        let mut state = 1;
        let waves = self.waves(nanometres) * pixel.as_dvec2();
        let pairs = (0..PAIRS).map(|_| {
            let one = self.somewhere(|| random(&mut state));
            let other = self.somewhere(|| random(&mut state));
            let apart = waves * (one - other);
            value(apart.x, apart.y)
        });
        pairs.sum::<f64>() / f64::from(PAIRS)
    }

    /// Contrast of the grains that a laser with a wavelength makes: the spread of the brightness of pixels
    /// over its mean. It is 1 for pixels that are much smaller than a grain. Larger ones see the mean of
    /// several.
    ///
    /// `pixel` is the angle that a pixel is wide and high. With `one_way`, there is a polariser in front of
    /// the camera. Without one there are two patterns that lie on each other, one for each way in which the
    /// field can swing, because a matte surface forgets how the laser was polarised.
    pub fn contrast(&self, nanometres: f64, pixel: Vec2, one_way: bool) -> f64 {
        let part = self.over_pairs(nanometres, pixel, |x, y| smoothed(x) * smoothed(y));
        (part * if one_way { 1.0 } else { 0.5 }).sqrt()
    }

    /// The contrast in a pixel over the one that the places in the pixel have which the shader looks at.
    fn kept(&self, nanometres: f64, pixel: Vec2) -> f64 {
        let whole = self.over_pairs(nanometres, pixel, |x, y| smoothed(x) * smoothed(y));
        let found = self.over_pairs(nanometres, pixel, |x, y| sampled(x) * sampled(y));
        (whole / found).sqrt().min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::vec2;

    /// The contrast is what follows from how alike the light at two places is (Goodman 2007, section 4.4):
    /// as alike as the pattern of the opening is bright.
    #[test]
    fn contrast_follows_from_the_pattern_of_the_opening() {
        const SIDE: i32 = 160;
        for blades in [0, 6] {
            for pixel in [0.1e-3, 0.4e-3, 1e-3, 2.5e-3] {
                let opening = Opening {
                    width: 1e-3,
                    blades,
                    turn: 0.0,
                };
                let found = opening.contrast(532.0, Vec2::splat(pixel), true);
                let middle = opening.strength(532.0, glam::DVec2::ZERO);
                let cell = 1.0 / f64::from(SIDE);
                let mut sum = 0.0;
                for y in -SIDE..SIDE {
                    for x in -SIDE..SIDE {
                        let at = cell * dvec2(f64::from(x) + 0.5, f64::from(y) + 0.5);
                        let pairs = (1.0 - at.x.abs()) * (1.0 - at.y.abs());
                        sum += pairs * opening.strength(532.0, f64::from(pixel) * at) / middle;
                    }
                }
                let right = (sum * cell * cell).sqrt();
                println!("{blades} blades, {pixel} rad: contrast {found:.4}, should be {right:.4}");
                assert!((found / right - 1.0).abs() < 0.03);
            }
        }
    }

    #[test]
    fn grains_stay_while_the_camera_turns_a_little() {
        let opening = Opening::default();
        let eye = Eye::looking(Vec3::ZERO, vec3(0.02, 0.0, -1.0), 0.6);
        let phase = |eye: &Eye, way: Vec3| {
            let speckle = Speckle::new(eye, &opening, 532.0, vec2(1e-3, 1e-3));
            let [right, up] = eye.edges(1.0).map(Vec3::normalize);
            let seen = vec3(way.dot(right), way.dot(up), way.dot(eye.ahead.normalize()));
            let [x, y, first, _] = speckle.places[17];
            x * seen.dot(speckle.across) + y * seen.dot(speckle.along) + first
        };
        let way = vec3(0.1, 0.05, -1.0).normalize();
        let before = phase(&eye, way);
        let turned = Eye::looking(Vec3::ZERO, vec3(0.05, 0.03, -1.0), 0.6);
        let moved = Eye {
            place: Vec3::X,
            ..eye
        };
        assert!((phase(&turned, way) - before).abs() < 0.02);
        assert!((phase(&moved, way) - before).abs() > 0.1);
    }
}
