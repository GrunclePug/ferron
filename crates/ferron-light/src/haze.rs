//! Fog, dust and smoke that light meets on its way through the air.

use bytemuck::{Pod, Zeroable};

use crate::{Bands, HazeKind};

/// Tiny balls of something in the air, which send a part of the light elsewhere. They make the beams of
/// lamps and of the Sun visible, and hide what is far away.
///
/// Up to the height `top`, the haze is the same everywhere. Above, it gets thinner by a factor of e for
/// each time `fade` metres. There is none inside of glass and water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Haze {
    /// The part of the light that it sends elsewhere on each metre up to `top`, if it's a small one: its
    /// scattering coefficient.
    pub sends: Bands,
    /// The same for light that it swallows.
    pub takes: Bands,
    /// How large the balls are, in micrometres. Large ones send more light straight ahead. Fog has 5 to
    /// 50, and smoke less than 1.
    pub drops: f32,
    /// Where it begins to get thinner, in metres.
    pub top: f32,
    /// How fast it does, in metres.
    pub fade: f32,
}

impl Default for Haze {
    fn default() -> Self {
        Self::fog(1000.0)
    }
}

/// Part of the light of a beam that is left where one can just see, by the rules for the weather: the
/// meteorological optical range.
const JUST_SEEN: f32 = 0.05;

impl Haze {
    /// Fog in which one can see `sight` metres far. Below 1,000 it is called fog, and below 50 it is very
    /// thick.
    pub fn fog(sight: f32) -> Self {
        Self {
            sends: Bands([per_metre(sight); 4]),
            takes: Bands::NONE,
            drops: 15.0,
            top: 20.0,
            fade: 20.0,
        }
    }

    /// Haze of some kind, in which one can see `sight` metres far. It has the colours that the formulas
    /// of Mie give for it.
    pub fn of(kind: HazeKind, sight: f32) -> Self {
        let ([out, goes_on], drops) = known(kind);
        let whole = per_metre(sight);
        Self {
            sends: Bands(std::array::from_fn(|i| whole * out[i] * goes_on[i])),
            takes: Bands(std::array::from_fn(|i| whole * out[i] * (1.0 - goes_on[i]))),
            drops,
            top: 100.0,
            fade: 1000.0 * kind.height() as f32,
        }
    }

    /// The same up to another height, above which it gets thinner over `fade` metres.
    pub fn up_to(self, top: f32, fade: f32) -> Self {
        Self { top, fade, ..self }
    }

    pub(crate) fn row(&self) -> HazeRow {
        let positive = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        let out: [f32; 4] =
            std::array::from_fn(|i| positive(self.sends.0[i]) + positive(self.takes.0[i]));
        HazeRow {
            out: Bands(out),
            keeps: Bands(std::array::from_fn(|i| {
                positive(self.sends.0[i]) / out[i].max(1e-20)
            })),
            lobes: lobes(f64::from(self.drops)).map(|v| v as f32),
            top: if self.top.is_finite() { self.top } else { 0.0 },
            fade: self.fade.clamp(0.01, 1e5),
            pad: [0; 2],
        }
    }
}

/// The haze in `World` in `world.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct HazeRow {
    pub out: Bands,
    pub keeps: Bands,
    pub lobes: [f32; 4],
    pub top: f32,
    pub fade: f32,
    pub pad: [u32; 2],
}

/// The part of the light that is lost on each metre, if one can see so far.
fn per_metre(sight: f32) -> f32 {
    -libm::logf(JUST_SEEN) / sight.max(0.01)
}

/// How much light each band loses, compared with 550 nm, and the part of that which goes on elsewhere.
/// Then the size of balls of water that send it into nearly the same directions. A test in `air/haze.rs`
/// gets the same numbers from the formulas of Mie.
pub(crate) fn known(kind: HazeKind) -> ([[f32; 4]; 2], f32) {
    match kind {
        HazeKind::Country => (
            [[1.283, 1.067, 0.932, 0.824], [0.977, 0.974, 0.971, 0.968]],
            0.32,
        ),
        HazeKind::Usual => (
            [[1.287, 1.067, 0.932, 0.823], [0.930, 0.927, 0.924, 0.920]],
            0.302,
        ),
        HazeKind::City => (
            [[1.294, 1.069, 0.931, 0.822], [0.824, 0.819, 0.815, 0.809]],
            0.302,
        ),
        HazeKind::Sea => (
            [[1.025, 1.012, 1.003, 0.995], [0.997, 0.998, 0.998, 0.998]],
            1.29,
        ),
        HazeKind::Desert => (
            [[1.042, 1.011, 0.990, 0.977], [0.837, 0.871, 0.898, 0.908]],
            1.536,
        ),
    }
}

/// Where balls of water in the air send light: the mean cosine of the lobe of Henyey and Greenstein, that
/// of the lobe of Draine, its `alpha`, and its part of the light. `d` is their size in micrometres. The
/// formulas are fitted to those of Mie for visible light (Jendersie and d'Eon 2023, "An Approximate Mie
/// Scattering Function for Fog and Cloud Rendering").
pub(crate) fn lobes(d: f64) -> [f64; 4] {
    let d = if d.is_finite() {
        d.clamp(1e-3, 50.0)
    } else {
        15.0
    };
    let l = libm::log(d);
    if d <= 0.1 {
        [
            13.8 * d * d,
            1.1456 * d * libm::sin(9.29044 * d),
            250.0,
            0.252977 - 312.983 * libm::pow(d, 4.3),
        ]
    } else if d < 1.5 {
        let inner = (l - 0.238604) * (l + 1.00667) / (0.507522 - 0.15677 * l);
        [
            0.862 - 0.143 * l * l,
            0.379685 * libm::cos(1.19692 * libm::cos(inner) + 1.37932 * l + 0.0625835) + 0.344213,
            250.0,
            0.146209 * libm::cos(3.38707 * l + 2.11193) + 0.316072 + 0.0778917 * l,
        ]
    } else if d < 5.0 {
        let ll = libm::log(l);
        [
            0.0604931 * ll + 0.940256,
            0.500411 - 0.081287 / (-2.0 * l + libm::tan(l) + 1.27551),
            7.30354 * l + 6.31675,
            0.026914 * (l - libm::cos(5.68947 * (ll - 0.0292149))) + 0.376475,
        ]
    } else {
        [
            libm::exp(-0.0990567 / (d - 1.67154)),
            libm::exp(-2.20679 / (d + 3.91029) - 0.428934),
            libm::exp(3.62489 - 8.29288 / (d + 5.52825)),
            libm::exp(-0.599085 / (d - 0.641583) - 0.665888),
        ]
    }
}

/// The part of the light for each steradian in a direction, as `haze_sends` in `haze.wgsl`.
#[cfg(test)]
pub(crate) fn sends(lobes: [f64; 4], cosine: f64) -> f64 {
    use std::f64::consts::PI;
    let [first, second, alpha, part] = lobes;
    let lobe = |g: f64, alpha: f64| {
        let a = 1.0 + g * g - 2.0 * g * cosine;
        (1.0 - g * g) / (4.0 * PI * a * a.sqrt()) * (1.0 + alpha * cosine * cosine)
            / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0)
    };
    (1.0 - part) * lobe(first, 0.0) + part * lobe(second, alpha)
}
