//! Skies with a Sun or a Moon, and clouds.

use std::f32::consts::{FRAC_PI_2, PI};

use glam::{IVec2, Vec2, Vec3};

use crate::craft::noise::{layers, mix, smooth, waves};
use crate::{Air, AirKind, Bands, Clouds, Moment, Sky, Sun};

/// `n` colours of heat between two temperatures, because each takes a while to work out. They are even
/// in steps of 1 / kelvins, which is how the eye sees them.
struct Heat(Vec<Bands>);

impl Heat {
    const COLD: f64 = 1.0e6 / 40_000.0;
    const WARM: f64 = 1.0e6 / 1_500.0;

    fn new() -> Self {
        const COUNT: usize = 160;
        let step = (Self::WARM - Self::COLD) / (COUNT - 1) as f64;
        Self(
            (0..COUNT)
                .map(|i| Bands::of_heat(1.0e6 / (Self::COLD + i as f64 * step)))
                .collect(),
        )
    }

    fn at(&self, kelvins: f32) -> Bands {
        let last = (self.0.len() - 1) as f64;
        let at = (1.0e6 / f64::from(kelvins) - Self::COLD) / (Self::WARM - Self::COLD) * last;
        self.0[at.clamp(0.0, last) as usize]
    }
}

/// How the light of a clear sky is spread: the standard sky 12 of the CIE (S 011/E:2003), by the
/// height of a direction over the horizon and its angle from the Sun.
fn spread(up: f32, angle: f32) -> f32 {
    let (a, b, c, d, e) = (-1.0, -0.32, 10.0, -3.0, 0.45);
    let near = 1.0
        + c * (libm::expf(d * angle) - libm::expf(d * FRAC_PI_2))
        + e * libm::cosf(angle) * libm::cosf(angle);
    near * (1.0 + a * libm::expf(b / up.max(0.01)))
}

fn made(side: u32, light: impl Fn(Vec3) -> Bands + Sync) -> Sky {
    let mut sky = Sky::even(Bands::NONE);
    sky.side = side;
    sky.pixels = vec![Bands::NONE; (side * side) as usize];
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let rows = (side as usize).div_ceil(threads);
    std::thread::scope(|scope| {
        for (part, pixels) in sky.pixels.chunks_mut(rows * side as usize).enumerate() {
            let light = &light;
            scope.spawn(move || {
                for (i, pixel) in pixels.iter_mut().enumerate() {
                    let i = part * rows * side as usize + i;
                    let place = |i: usize| (i as f32 + 0.5) / side as f32;
                    *pixel = light(Sky::direction(
                        place(i % side as usize),
                        place(i / side as usize),
                    ));
                }
            });
        }
    });
    sky
}

/// The sky of [`Air`] with some haze and with clouds, on a map with `side` pixels on each side. `towards`
/// is where the Sun is, and `cover` the part of the sky with clouds. This takes about half a second.
pub(super) fn day(towards: Vec3, cover: f32, side: u32, seed: u32) -> Sky {
    let air = Air::new(AirKind {
        side,
        ..AirKind::default()
    });
    let sun = towards.normalize();
    let moment = Moment::sun_at(libm::asinf(sun.y), libm::atan2f(sun.x, -sun.z));
    let clear = air.sky(&moment, 0.0);
    // The Sun shines, because sunbeams are what makes these places worth a visit. If a cloud is in front of it,
    // wait for the next gap.
    let under = |wait: u32| {
        let clouds = Clouds {
            cover,
            depth: 9.0,
            drift: Vec2::new(3_100.0, 1_700.0) * (seed % 97) as f32
                + Vec2::new(420.0, 0.0) * wait as f32,
            ..Clouds::default()
        };
        air.sky_with(&moment, 0.0, Some(&clouds))
    };
    let light = |sky: &Sky| sky.sun.map_or(0.0, |sun| sun.light.luminance());
    (0..40)
        .map(under)
        .find(|sky| light(sky) > 0.9 * light(&clear))
        .unwrap_or_else(|| under(0))
}

/// A day without mist, made in a few milliseconds. `towards` is where the Sun is. `clouds` goes from 0 for none to 1 for many.
///
/// The Sun gives `127,500 exp(-0.21 m)` lux through `m` times the air above, and the sky
/// `800 + 15,500 √sin h` lux on the ground, a common rule for clear days in lighting. The sky's colour
/// follows its luminance, like Chain, Dumortier and Fontoynont found it in 1999. With the Sun 15° to 60°
/// high, the ground gets within 4% of the light that [`Air`] gives it, with 27% less from the sky and up
/// to 19% more from the Sun.
pub fn clear_sky(towards: Vec3, clouds: f32, side: u32, seed: u32) -> Sky {
    let sun = towards.normalize();
    let high = libm::asinf(sun.y.max(0.02));
    // Air on the way, with the Earth being round (Kasten and Young 1989).
    let degrees = high.to_degrees();
    let air = 1.0 / (sun.y.max(0.02) + 0.505_72 * libm::powf(degrees + 6.079_95, -1.636_4));
    let direct = 127_500.0 * libm::expf(-0.21 * air);
    let diffuse = 800.0 + 15_500.0 * libm::sqrtf(sun.y.max(0.0));
    let heat = Heat::new();
    // Blue light gets lost on a long way.
    let warm = 1.0 / (1.0 / 5_750.0 + 0.0000085 * air);
    // The sum over the sky, to find how bright it has to be.
    const RINGS: u32 = 24;
    let mut sum = 0.0;
    for i in 0..RINGS {
        for j in 0..4 * RINGS {
            let y = (i as f32 + 0.5) / RINGS as f32;
            let (sin, cos) =
                libm::sincosf((j as f32 + 0.5) / (4 * RINGS) as f32 * std::f32::consts::TAU);
            let flat = libm::sqrtf(1.0 - y * y);
            let d = Vec3::new(flat * cos, y, flat * sin);
            sum += y * spread(y, libm::acosf(d.dot(sun).clamp(-1.0, 1.0)));
        }
    }
    let unit_light = diffuse / (sum * 2.0 * PI / (RINGS * 4 * RINGS) as f32);
    let low = smooth(0.35, 0.05, sun.y);
    let air_light = |d: Vec3| -> Bands {
        let angle = libm::acosf(d.dot(sun).clamp(-1.0, 1.0));
        let bright = unit_light * spread(d.y, angle);
        let mired = -132.1 + 59.77 * libm::log10f(bright.max(1.0));
        let kelvins = (1.0e6 / mired.max(25.0)).clamp(4_800.0, 40_000.0);
        let glow = low * libm::expf(-d.y.max(0.0) * 7.0) * (0.25 + 0.75 * libm::expf(-angle * 1.3));
        heat.at(kelvins) * (bright * (1.0 - 0.6 * glow))
            + heat.at(mix(3_600.0, 2_300.0, glow)) * (bright * 0.9 * glow)
    };
    // How thick a cloud is at a place on a flat layer above.
    let cloud = |p: Vec2| -> f32 {
        const LARGE: IVec2 = IVec2::splat(1 << 10);
        let p = p + 300.0;
        let shape =
            layers(p * 0.55, LARGE, 7, seed ^ 50) + 0.55 * waves(p * 0.17, LARGE, seed ^ 51);
        smooth(0.42 - 0.62 * clouds, 0.95 - 0.55 * clouds, shape)
    };
    let over = Vec2::new(sun.x, sun.z) / (sun.y + 0.12);
    let ground = (direct * sun.y.max(0.0) + diffuse) * 0.11 / PI;
    let mut sky = made(side, |d| {
        let mut light = air_light(d);
        if d.y > 0.0 && clouds > 0.0 {
            let p = Vec2::new(d.x, d.z) / (d.y + 0.12) * 1.5;
            let here = cloud(p);
            if here > 0.0 {
                // Less light comes through what lies towards the Sun.
                let before: f32 = (1..=4)
                    .map(|i| cloud(p + over.clamp_length_max(1.2) * 0.035 * i as f32))
                    .sum::<f32>()
                    / 4.0;
                let angle = libm::acosf(d.dot(sun).clamp(-1.0, 1.0));
                let lit = direct / PI * (0.10 + 0.62 * libm::expf(-2.6 * before * here.max(0.25)));
                let silver = 1.0 + 1.6 * libm::expf(-angle * 5.0) * (1.0 - here);
                let body =
                    heat.at(warm) * (lit * silver) + heat.at(9_000.0) * (diffuse / PI * 0.75);
                let part = smooth(0.0, 0.45, here) * smooth(0.02, 0.16, d.y);
                light = light * (1.0 - part) + body * part;
            }
        }
        if d.y < 0.0 {
            heat.at(5_000.0) * ground
        } else {
            light
        }
    });
    sky.sun = Some(Sun {
        towards: sun,
        light: heat.at(warm) * direct,
        radius: 0.004_65,
    });
    sky
}

/// A night with a full Moon, which gives 0.2 lux, and the glow of a town far away. `town` is its
/// luminance at the horizon in cd/m²: 0.05 for the country, 1 for the middle of a town.
pub fn moonlit_sky(towards: Vec3, town: f32, side: u32, seed: u32) -> Sky {
    let heat = Heat::new();
    let moon = towards.normalize();
    let mut sky = made(side, |d| {
        const LARGE: IVec2 = IVec2::splat(1 << 10);
        let p = Vec2::new(d.x, d.z) / (d.y.max(0.0) + 0.15) * 0.9 + 300.0;
        let cloud = smooth(-0.1, 0.7, layers(p, LARGE, 6, seed));
        let up = d.y.max(0.0);
        let angle = libm::acosf(d.dot(moon).clamp(-1.0, 1.0));
        let air = heat.at(14_000.0) * (0.0035 + 0.012 * libm::expf(-angle * 4.0));
        let lit = heat.at(4_500.0) * (0.022 * cloud * (0.35 + libm::expf(-angle * 2.0)));
        let glow = heat.at(2_900.0) * (town * (libm::expf(-up * 9.0) + 0.10 + 0.25 * cloud));
        let mut light = air + lit + glow;
        if d.y < 0.0 {
            light = heat.at(6_000.0) * 0.0015 + glow * 0.08;
        }
        light
    });
    sky.sun = Some(Sun {
        towards: moon,
        light: heat.at(4_100.0) * 0.2,
        radius: 0.004_5,
    });
    sky
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Light on the ground in lux: from the Sun, and from the sky.
    fn on_the_ground(sky: &Sky, up: f32) -> [f32; 2] {
        let mut sum = 0.0;
        for y in 0..sky.side {
            for x in 0..sky.side {
                let [u, v] = [x, y].map(|i| (i as f32 + 0.5) / sky.side as f32);
                let above = Sky::direction(u, v).y.max(0.0);
                sum += sky.pixels[(y * sky.side + x) as usize].luminance() * above;
            }
        }
        [
            sky.sun.map_or(0.0, |sun| sun.light.luminance() * up),
            sum * 4.0 * PI / (sky.side * sky.side) as f32,
        ]
    }

    #[test]
    fn the_quick_sky_gives_about_as_much_light_as_the_air() {
        let air = Air::new(AirKind::default());
        for high in [15.0_f32, 30.0, 45.0, 60.0] {
            let moment = Moment::sun_at(high.to_radians(), 0.0);
            let up = libm::sinf(high.to_radians());
            let [sun, blue] = on_the_ground(&clear_sky(moment.sun, 0.0, 128, 1), up);
            let [right_sun, right_blue] = on_the_ground(&air.sky(&moment, 0.0), up);
            let all = (sun + blue) / (right_sun + right_blue);
            let [sun, blue] = [sun / right_sun, blue / right_blue];
            assert!(
                (0.9..1.1).contains(&all)
                    && (0.9..1.3).contains(&sun)
                    && (0.6..1.1).contains(&blue),
                "{high}°: {all:.2} of the light, {sun:.2} of the Sun's, {blue:.2} of the sky's"
            );
        }
    }
}
