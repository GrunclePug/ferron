//! The slow way, to check the fast one: follow single pieces of light backwards from the eye. Every phase
//! function is exact, nothing is on a grid, and the only error is noise.

use std::f64::consts::PI;
use std::num::NonZero;

use glam::DVec3;

use super::gases::{AIR, Columns, GROUND, Gases, HAZE, HIGH, molecule_glow, step, way_out};
use super::haze::Glow;
use super::orders::{share, straight};
use super::waves::Waves;

/// Even numbers from 0 to 1 (PCG, O'Neill 2014).
struct Chance(u64);

impl Chance {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mixed = (((self.0 >> 18) ^ self.0) >> 27) as u32;
        let turned = mixed.rotate_right((self.0 >> 59) as u32);
        (f64::from(turned) + 0.5) / 4_294_967_296.0
    }
}

/// Angles after a scattering, by chance.
struct Turns {
    /// Parts of the light within each angle.
    sums: Vec<f64>,
}

const STEPS: usize = 4000;

impl Turns {
    fn angle(i: usize) -> f64 {
        PI * (i as f64 / STEPS as f64) * (i as f64 / STEPS as f64)
    }

    fn new(glow: &Glow) -> Self {
        let mut sums = vec![0.0];
        for i in 0..STEPS {
            let (a, b) = (libm::cos(Self::angle(i)), libm::cos(Self::angle(i + 1)));
            let middle = f64::from(glow.at(((a + b) / 2.0) as f32));
            sums.push(sums[i] + middle * (a - b));
        }
        let all = sums[STEPS];
        Self {
            sums: sums.into_iter().map(|sum| sum / all).collect(),
        }
    }

    fn cosine(&self, chance: f64) -> f64 {
        let i = self
            .sums
            .partition_point(|sum| *sum <= chance)
            .clamp(1, STEPS);
        let (a, b) = (libm::cos(Self::angle(i - 1)), libm::cos(Self::angle(i)));
        a + (b - a) * (chance - self.sums[i - 1]) / (self.sums[i] - self.sums[i - 1]).max(1e-300)
    }
}

/// Where to look from, with the Sun at a height above the horizon and around by an angle.
#[derive(Clone, Copy, Debug)]
pub(crate) struct View {
    /// In km.
    pub height: f64,
    /// Cosines with straight up.
    pub up: f64,
    pub sun: f64,
    /// The cosine of the angle around.
    pub side: f64,
}

/// What one sees as a part of sunlight for each steradian, and the likely error of that.
pub(crate) fn follow(
    gases: &Gases,
    columns: &Columns,
    ground: &Waves,
    wave: usize,
    view: &View,
    paths: usize,
    threads: NonZero<usize>,
) -> (f64, f64) {
    let turns = [&gases.haze, &gases.high].map(|drops| Turns::new(&drops.glow[wave]));
    const JOBS: usize = 64;
    let found = share(threads, JOBS, |job| {
        let mut chance = Chance((job as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        chance.next();
        let count = paths / JOBS;
        (0..count)
            .map(|_| {
                path(
                    gases,
                    columns,
                    f64::from(ground[wave]),
                    wave,
                    view,
                    &turns,
                    &mut chance,
                )
            })
            .sum::<f64>()
            / count as f64
    });
    let mean = found.iter().sum::<f64>() / JOBS as f64;
    let square = found
        .iter()
        .map(|part| (part - mean) * (part - mean))
        .sum::<f64>();
    (mean, (square / (JOBS * (JOBS - 1)) as f64).sqrt())
}

fn path(
    gases: &Gases,
    columns: &Columns,
    ground: f64,
    wave: usize,
    view: &View,
    turns: &[Turns; 2],
    chance: &mut Chance,
) -> f64 {
    let flat = |up: f64| (1.0 - up * up).max(0.0).sqrt();
    let sun = DVec3::new(flat(view.sun), view.sun, 0.0);
    let mut towards = DVec3::new(
        flat(view.up) * view.side,
        view.up,
        flat(view.up) * flat(view.side),
    );
    let mut at = DVec3::new(0.0, GROUND + view.height, 0.0);
    let mut height = view.height;
    let mut weight = 1.0;
    let mut found = 0.0;
    for time in 0..200 {
        // How deep it goes before it meets something.
        let mut depth = -libm::log(chance.next());
        let up = at.dot(towards) / at.length();
        let (end, to_ground) = way_out(height, up);
        let mut far = 0.0;
        let mut meets = None;
        while far < end * (1.0 - 1e-9) {
            let here = super::gases::height_after(height, up, far);
            let up_here = ((GROUND + height) * up + far) / (GROUND + here);
            let long = step(here, up_here, 0.05).min(end - far);
            let dense = gases.dense(super::gases::height_after(height, up, far + long / 2.0));
            let takes: f64 = dense
                .iter()
                .zip(&gases.takes_all)
                .map(|(dense, takes)| f64::from(dense * takes[wave]))
                .sum();
            if depth < takes * long {
                meets = Some(far + depth / takes);
                break;
            }
            depth -= takes * long;
            far += long;
        }
        let Some(far) = meets else {
            if !to_ground {
                return found;
            }
            at += towards * end;
            let up = at.normalize();
            at = up * GROUND;
            height = 0.0;
            weight *= ground;
            found +=
                weight / PI * f64::from(straight(&gases.takes_all, columns, sun.dot(up))[wave]);
            // Any way up, more often steep ones.
            let (r, angle) = (chance.next(), 2.0 * PI * chance.next());
            towards = turned(up, (1.0 - r).sqrt(), angle);
            if weight == 0.0 {
                return found;
            }
            continue;
        };
        height = super::gases::height_after(height, up, far).max(0.0);
        at += towards * far;
        let dense = gases.dense(height);
        let takes: f32 = (0..4)
            .map(|kind| dense[kind] * gases.takes_all[kind][wave])
            .sum();
        let parts = [AIR, HAZE, HIGH].map(|kind| dense[kind] * gases.scatters_all[kind][wave]);
        let all: f32 = parts.iter().sum();
        weight *= f64::from(all / takes);
        let with = towards.dot(sun);
        if let Some(sun) = columns.sun(&gases.takes_all, height, at.dot(sun) / at.length()) {
            let glow = [
                molecule_glow(with as f32),
                gases.haze.glow[wave].at(with as f32),
                gases.high.glow[wave].at(with as f32),
            ];
            let glow: f32 = parts.iter().zip(glow).map(|(part, glow)| part * glow).sum();
            found += weight * f64::from(sun[wave] * glow / all);
        }
        if time > 5 {
            let stays = weight.min(0.95);
            if chance.next() > stays {
                return found;
            }
            weight /= stays;
        }
        let mut pick = chance.next() as f32 * all;
        let mut kind = 0;
        while kind < 2 && pick > parts[kind] {
            pick -= parts[kind];
            kind += 1;
        }
        let cosine = match kind {
            0 => loop {
                let cosine = 2.0 * chance.next() - 1.0;
                if chance.next() * f64::from(molecule_glow(1.0))
                    < f64::from(molecule_glow(cosine as f32))
                {
                    break cosine;
                }
            },
            kind => turns[kind - 1].cosine(chance.next()),
        };
        towards = turned(towards, cosine, 2.0 * PI * chance.next());
    }
    found
}

/// A direction at an angle to another one.
fn turned(from: DVec3, cosine: f64, around: f64) -> DVec3 {
    let (x, y) = from.any_orthonormal_pair();
    let (sin, cos) = libm::sincos(around);
    let flat = (1.0 - cosine * cosine).max(0.0).sqrt();
    (from * cosine + (x * cos + y * sin) * flat).normalize()
}

#[cfg(test)]
mod tests {
    use super::super::gases::tests::usual;
    use super::super::orders::{Detail, Orders, Ray, Towards};
    use super::super::waves::WAVES;
    use super::*;

    #[test]
    fn the_fast_way_sees_the_same_sky() {
        let gases = usual();
        let columns = Columns::new(&gases, Detail::default().threads);
        let ground = [0.2; WAVES];
        let detail = Detail::default();
        let orders = Orders::new(&gases, &columns, &ground, &detail);
        for (sun, height, up, around) in [
            (60.0_f64, 0.0, 90.0_f64, 0.0_f64),
            (60.0, 0.0, 30.0, 90.0),
            (20.0, 0.0, 30.0, 0.0),
            (20.0, 0.0, 3.0, 90.0),
            (20.0, 0.0, -20.0, 90.0),
            (5.0, 0.0, 15.0, 0.0),
            (5.0, 0.0, 30.0, 180.0),
            (0.0, 0.0, 10.0, 0.0),
            (0.0, 0.0, 30.0, 180.0),
            (30.0, 5.0, 40.0, 0.0),
            (30.0, 5.0, 0.5, 180.0),
        ] {
            let view = View {
                height,
                up: libm::sin(up.to_radians()),
                sun: libm::sin(sun.to_radians()),
                side: libm::cos(around.to_radians()),
            };
            let ray = Ray::new(&gases, height, view.up, 0.1, 6);
            let towards = Towards::new(view.up, view.sun, view.side);
            let [rest, haze] = orders
                .all
                .look(&gases, &columns, &ground, &ray, height, &[towards])[0];
            for wave in [2, 7, 12] {
                let (slow, error) = follow(
                    &gases,
                    &columns,
                    &ground,
                    wave,
                    &view,
                    40_000,
                    detail.threads,
                );
                let off = f64::from(rest[wave] + haze[wave]) / slow - 1.0;
                let noise = error / slow;
                assert!(
                    off.abs() < 3.5 * noise + 0.02,
                    "sun {sun}° at {height} km, looking {up}° up and {around}° around: {off} with a noise of {noise}"
                );
            }
        }
    }
}
