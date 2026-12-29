//! Fog, dust and smoke that light meets on its way through the air.

use bytemuck::{Pod, Zeroable};

use crate::air::gauss;
use crate::{Bands, HazeKind};

/// Tiny balls of something in the air, which send a part of the light elsewhere. They make the beams of
/// lamps and of the Sun visible, and hide what is far away.
///
/// Up to the height `top`, the haze is the same everywhere. Above, it gets thinner by a factor of e for
/// each time `fade` metres. There is none below `bottom`, and none inside of glass and water.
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
    /// Where the haze ends, in metres: the lowest ground of the land. Beyond the things of a world, the ground is
    /// there and as bright as the sky shows it below the horizon. Without a number, there is haze below as well,
    /// for ever, and white fog shines from there like snow.
    pub bottom: Option<f32>,
}

impl Default for Haze {
    fn default() -> Self {
        Self::fog(1000.0)
    }
}

/// Part of the light of a beam that is left where one can just see, by the rules for the weather: the
/// meteorological optical range.
const JUST_SEEN: f32 = 0.05;

/// The bottom of haze that goes on for ever: so far down that no light comes back from there.
pub(crate) const NOWHERE: f32 = -1e30;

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
            bottom: None,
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
            bottom: None,
        }
    }

    /// The same up to another height, above which it gets thinner over `fade` metres.
    pub fn up_to(self, top: f32, fade: f32) -> Self {
        Self { top, fade, ..self }
    }

    /// The same down to the ground at some height, and not below.
    pub fn down_to(self, bottom: f32) -> Self {
        Self {
            bottom: Some(bottom),
            ..self
        }
    }

    /// One gram of fresh soot in each cubic metre, as flames make it. It takes most of the light that it meets, and
    /// more of blue light than of red, so a flame with little soot is whiter than what glows in it.
    pub fn soot() -> Self {
        // Square metres for a gram at 633 nm (Mulholland and Croarkin 2000), and one over the wavelength.
        let out = Bands::of_surface(|nanometres| 8.7 * 633.0 / nanometres);
        // The part of it that goes on elsewhere (Bond and Bergstrom 2006 have 0.2 to 0.3).
        const WHITE: f32 = 0.25;
        Self {
            sends: out * WHITE,
            takes: out * (1.0 - WHITE),
            drops: 0.2,
            ..Self::fog(1.0)
        }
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
            on: (out != [0.0; 4]).into(),
            bottom: self
                .bottom
                .filter(|height| *height > NOWHERE)
                .unwrap_or(NOWHERE),
            ..HazeRow::default()
        }
        .for_light(&self.split())
    }

    /// Which part of the light that it sends elsewhere nearly goes straight on.
    pub(crate) fn split(&self) -> Split {
        let [first, second, alpha, part] = lobes(f64::from(self.drops));
        // Of the first lobe, that is what 16 orders of Legendre can't show (delta-M, Wiscombe 1977). The rest of it
        // gets wider, so that light still turns as much on average.
        let peak = 1.0 - part;
        let ahead = peak * libm::pow(first, 16.0);
        let left = peak - ahead;
        let wider = if left > 0.0 {
            (peak * first - ahead) / left
        } else {
            0.0
        };
        Split {
            ahead,
            lobes: [wider, second, alpha, part / (1.0 - ahead)],
        }
    }
}

/// Haze whose light that nearly goes straight on counts as if it did. That makes no difference to what things
/// look like in its light, and photons meet it only half as often.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Split {
    /// That part of the light.
    pub ahead: f64,
    /// Where the rest goes, like [`lobes`].
    pub lobes: [f64; 4],
}

impl Split {
    /// The means of the polynomials of Legendre over the light that is left.
    pub fn moments<const M: usize>(&self) -> [f64; M] {
        let mut all = [0.0; M];
        for (x, weight) in gauss(128) {
            for cosine in [x, -x] {
                let much = 2.0
                    * std::f64::consts::PI
                    * weight
                    * lobe(cosine, self.lobes[1], self.lobes[2]);
                let (mut before, mut now) = (0.0, 1.0);
                for (l, sum) in all.iter_mut().enumerate() {
                    *sum += much * now * self.lobes[3];
                    let l = l as f64;
                    (before, now) = (
                        now,
                        ((2.0 * l + 1.0) * cosine * now - l * before) / (l + 1.0),
                    );
                }
            }
        }
        let mut power = 1.0 - self.lobes[3];
        for sum in &mut all {
            *sum += power;
            power *= self.lobes[0];
        }
        all
    }

    /// The means from the fourth polynomial of Legendre on, as the sum of two rows of numbers that each fall by the
    /// same factor: how much of each there is, as if it began with the first one, and the factor. For the first lobe
    /// that is exact, and the second one falls nearly like that.
    pub fn rest(&self) -> [f64; 4] {
        let [first, _, _, part] = self.lobes;
        let all = self.moments::<7>();
        let second = |l: i32| all[l as usize] - (1.0 - part) * libm::pow(first, f64::from(l));
        let (much, falls) = (second(4), libm::sqrt((second(6) / second(4)).max(0.0)));
        if much > 1e-6 && falls > 1e-2 {
            let falls = falls.min(0.98);
            [1.0 - part, first, much / libm::pow(falls, 4.0), falls]
        } else {
            [1.0 - part, first, 0.0, 0.0]
        }
    }

    /// The part for each steradian in a direction.
    pub fn sends(&self, cosine: f64) -> f64 {
        sends(self.lobes, cosine)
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
    /// Whether there is any fog, or smoke.
    pub on: u32,
    /// Whether there is fog.
    pub everywhere: u32,
    /// The same for [`Split`].
    pub soft: Bands,
    pub soft_keeps: Bands,
    pub soft_lobes: [f32; 4],
    /// The means of the first three polynomials of Legendre, and nothing.
    pub soft_means: [f32; 4],
    /// [`Split::rest`].
    pub soft_rest: [f32; 4],
    /// How bright the ground is under it, over how bright the sky shows it.
    pub ground: Bands,
    pub bottom: f32,
    pub pad: [f32; 3],
}

impl HazeRow {
    fn for_light(self, split: &Split) -> Self {
        let less = |ahead: f64| {
            let sent: [f32; 4] =
                std::array::from_fn(|i| self.out.0[i] * self.keeps.0[i] * (1.0 - ahead) as f32);
            let out: [f32; 4] =
                std::array::from_fn(|i| self.out.0[i] * (1.0 - self.keeps.0[i]) + sent[i]);
            let keeps = std::array::from_fn(|i| sent[i] / out[i].max(1e-20));
            (Bands(out), Bands(keeps))
        };
        let (soft, soft_keeps) = less(split.ahead);
        let [_, first, second, third] = split.moments::<4>();
        Self {
            soft,
            soft_keeps,
            soft_lobes: split.lobes.map(|v| v as f32),
            soft_means: [first, second, third, 0.0].map(|v| v as f32),
            soft_rest: split.rest().map(|v| v as f32),
            ..self
        }
    }
}

/// What the graphics card gets of some haze, for as long as it stays the same. Working it out in each picture would
/// take longer than everything else that the processor does for the light.
#[derive(Default)]
pub(crate) struct Kept(Option<(Haze, HazeRow)>);

impl Kept {
    pub fn row(&mut self, haze: &Haze) -> HazeRow {
        match self.0 {
            Some((old, row)) if old == *haze => row,
            _ => self.0.insert((*haze, haze.row())).1,
        }
    }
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
pub(crate) fn sends([first, second, alpha, part]: [f64; 4], cosine: f64) -> f64 {
    (1.0 - part) * lobe(cosine, first, 0.0) + part * lobe(cosine, second, alpha)
}

fn lobe(cosine: f64, g: f64, alpha: f64) -> f64 {
    let a = 1.0 + g * g - 2.0 * g * cosine;
    (1.0 - g * g) / (4.0 * std::f64::consts::PI * a * a.sqrt()) * (1.0 + alpha * cosine * cosine)
        / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells in the air know three orders of the light in them. What haze does to all others is the sum of two lobes.
    #[test]
    fn the_rest_is_two_lobes() {
        for drops in [0.05, 0.3, 1.0, 4.0, 15.0, 40.0] {
            let haze = Haze {
                drops,
                ..Haze::fog(60.0)
            };
            let all = haze.split().moments::<10>();
            let [much, falls, much_too, falls_too] = haze.split().rest();
            for (l, exact) in all.iter().enumerate().skip(4) {
                let l_f = l as f64;
                let rest = much * libm::pow(falls, l_f) + much_too * libm::pow(falls_too, l_f);
                assert!(
                    (rest - exact).abs() < 0.02,
                    "{drops} µm, order {l}: {rest} for {exact}"
                );
            }
        }
    }

    /// `haze_to_eye` in `live_haze.wgsl` only knows the last time that drops turned the light of a lamp a little, with a
    /// lobe that gets wider the more fog there is before. This is the sum over any number of times, as for small angles:
    /// a turn on a part of the way from the lamp to the eye moves the light by that part of its angle.
    #[test]
    fn glow_of_lamps() {
        const STEPS: u32 = 60;
        let haze = Haze::fog(60.0);
        let [first, _, _, part] = lobes(f64::from(haze.drops));
        let split = haze.split();
        let all = 1.0 - part;
        let rest = all - split.ahead;
        let turns = f64::from(haze.sends.0[0]) * split.ahead;
        // How much of an order is left after one time, for a lobe that is so much wider.
        let once = |l: f64, wider: f64| {
            let less = wider * (1.0 - first);
            (all * libm::pow(1.0 - less, l) - rest * libm::pow(1.0 - less * all / rest, l))
                / split.ahead
        };
        // At 6°, most light in this fog comes from larger turns, so this part may be further off there.
        for far in [20.0, 40.0] {
            for (degrees, most) in [(1.5, 0.05), (3.0, 0.05), (6.0, 0.3)] {
                let [mut exact, mut now, mut narrow] = [0.0; 3];
                for l in 0..3000 {
                    let l = f64::from(l) + 0.5;
                    let [mut every, mut last, mut last_narrow] = [0.0; 3];
                    for i in 0..STEPS {
                        let place = (f64::from(i) + 0.5) / f64::from(STEPS);
                        let [before, after] = [place, 1.0 - place].map(|part| part * far * turns);
                        every += once(l * place, 1.0);
                        last += once(l * place, 1.0 + 0.28 * before) * libm::exp(-after);
                        last_narrow += once(l * place, 1.0) * libm::exp(-after);
                    }
                    let much = turns * far;
                    let steps = f64::from(STEPS);
                    // Where light goes that was turned, and no edge at the last order.
                    let worth = l
                        * libm::j0(l * f64::to_radians(degrees))
                        * libm::exp(-libm::pow(l / 1200.0, 2.0));
                    exact += worth * libm::exp(-much) * (libm::exp(much * every / steps) - 1.0);
                    now += worth * much * last / steps;
                    narrow += worth * much * last_narrow / steps;
                }
                println!(
                    "{far} m, {degrees}°: {:.3}, and {:.3} with one lobe",
                    now / exact,
                    narrow / exact
                );
                assert!((now / exact - 1.0).abs() < most, "{far} m, {degrees}°");
            }
        }
    }
}
