//! Problems with published answers, from the comparisons of codes for the Event Horizon Telescope.

use ferron_blackhole::disk::page_thorne_flux;
use ferron_blackhole::kerr::r_isco;
use ferron_blackhole::observer::Motion;
use ferron_blackhole::rays::{Kerr, Place};
use ferron_blackhole::reference::{Afar, Flow, Gas};
use ferron_blackhole::stokes::Medium;
use ferron_blackhole::synchrotron::{
    BOLTZMANN, ELECTRON, LIGHT, PARSEC, PLANCK, SUN_SECONDS, planck,
};
use ferron_blackhole::telescope::{Picture, angle};
use glam::DVec4;

/// The gas of Gold et al. (2020), section 3.2.
struct Gold {
    absorption: f64,
    slope: f64,
    flatness: f64,
    spin: f64,
}

/// `G M / c²` of its hole in cm, and its distance.
const MASS: f64 = 6e11;
const DISTANCE: f64 = 2.4e22;

impl Gas for Gold {
    fn flow(&self, kerr: Kerr, place: &Place) -> Option<Flow> {
        let (r, a, wide) = (place.radius, kerr.spin, place.width());
        let spin = self.spin * libm::pow(r * wide, 1.5) / (1.0 + r * wide);
        // The metric of Boyer and Lindquist, for something that doesn't move in or out.
        let (sigma, delta) = (kerr.sigma(r, place.direction.z), kerr.delta(r));
        let square = r * r + a * a;
        let share = sigma * delta;
        let tt = -(square * square - a * a * delta * wide * wide) / share;
        let tp = -2.0 * a * r / share;
        let pp = (delta - a * a * wide * wide) / (share * wide * wide);
        let size = libm::sqrt(-1.0 / (tt - 2.0 * tp * spin + pp * spin * spin));
        Some(Flow {
            velocity: DVec4::new(
                size * (-tt + tp * spin),
                0.0,
                0.0,
                size * (-tp + pp * spin) * wide,
            ),
            field: DVec4::ZERO,
        })
    }

    fn medium(&self, _: Kerr, place: &Place, frequency: f64, _: f64) -> Medium {
        let height = self.flatness * place.direction.z;
        let part = 0.1 * place.radius;
        let density = libm::exp(-0.5 * (part * part + height * height));
        let shine = 3e-18 * density * MASS;
        Medium {
            emission: [shine * libm::pow(frequency, -self.slope), 0.0, 0.0, 0.0],
            absorption: [
                self.absorption * shine * libm::pow(frequency, -2.5 - self.slope),
                0.0,
                0.0,
                0.0,
            ],
            rotation: [0.0; 3],
        }
    }

    fn reach(&self) -> f64 {
        80.0
    }
}

/// The light of all five problems, in jansky, against the exact answers (their table 2).
///
/// The codes in the paper fall in two groups, 0.9 % apart. The exact answers follow from points
/// that go from one edge of the picture to the other, 30/127 apart, where each stands for a square
/// of 30/128. The rest, and ferron, look through the middle of each square, which gives the light
/// of the whole picture. So this compares both ways, each with its own group.
#[test]
fn five_problems_of_gold() {
    let problems = [
        ([0.0, -3.0, 0.0, 0.0, 0.9], 1.6465, 1.6604),
        ([0.0, -2.0, 0.0, 1.0, 0.0], 1.4360, 1.4486),
        ([0.0, 0.0, 10.0 / 3.0, 1.0, 0.9], 0.4418, 0.4454),
        ([1e5, 0.0, 10.0 / 3.0, 1.0, 0.9], 0.2710, 0.2729),
        ([1e6, 0.0, 100.0 / 3.0, 1.0, 0.9], 0.0255, 0.0258),
    ];
    let middles = Afar {
        theta: 60_f64.to_radians(),
        phi: 0.0,
        width: 30.0,
        time: 0.0,
        pixels: 128,
    };
    // The same points as if the picture were a little wider.
    let edges = Afar {
        width: 30.0 * 128.0 / 127.0,
        ..middles
    };
    let pixel = 30.0 / 128.0 * MASS / DISTANCE;
    for ([absorption, slope, flatness, spin, a], exact, ipole) in problems {
        let gas = Gold {
            absorption,
            slope,
            flatness,
            spin,
        };
        let flux = |camera: Afar, fineness: f64| {
            let picture = camera.picture(Kerr { spin: a }, &gas, fineness);
            picture.iter().map(|light| light[0]).sum::<f64>() * pixel * pixel / 1e-23
        };
        let [coarse, found, other] = [flux(edges, 1.0), flux(edges, 4.0), flux(middles, 4.0)];
        println!(
            "{found:.4} Jy ({coarse:.4} with steps 4 times as long), exact {exact:.4}; \
             through the middles {other:.4}, ipole {ipole:.4}"
        );
        // The last digit of the smallest one is worth 0.4 %.
        let rounding = 0.5e-4 / exact;
        assert!((found / exact - 1.0).abs() < 0.0002 + rounding);
        assert!((coarse / found - 1.0).abs() < 0.002);
        assert!((other / ipole - 1.0).abs() < 0.0016 + 2.0 * rounding);
    }
}

/// The thin disk of Prather et al. (2023), section 4.2, around a hole of 10 suns: hot enough for
/// X-rays, which scatter on their way out.
struct Scattering {
    /// Matter that falls in, in g/s.
    feeding: f64,
}

/// How much brighter light is that leaves at an angle with this cosine than on average, and how
/// much of it swings along the disk: table 24 of Chandrasekhar (1960), for every 0.05.
const LIMB: [[f64; 2]; 21] = [
    [0.41441, 0.11713],
    [0.47490, 0.08979],
    [0.52397, 0.07448],
    [0.57001, 0.06311],
    [0.61439, 0.05410],
    [0.65770, 0.04667],
    [0.70029, 0.04041],
    [0.74234, 0.03502],
    [0.78398, 0.03033],
    [0.82530, 0.02619],
    [0.86637, 0.02252],
    [0.90722, 0.01923],
    [0.94789, 0.01627],
    [0.98842, 0.01358],
    [1.02882, 0.01112],
    [1.06911, 0.00888],
    [1.10931, 0.00682],
    [1.14943, 0.00494],
    [1.18947, 0.00318],
    [1.22945, 0.00155],
    [1.26938, 0.0],
];

const SUNS: f64 = 10.0;
/// 1 keV in Hz.
const X_RAY: f64 = 1.602_176_634e-9 / PLANCK;

impl Gas for Scattering {
    fn flow(&self, _: Kerr, _: &Place) -> Option<Flow> {
        None
    }

    fn medium(&self, _: Kerr, _: &Place, _: f64, _: f64) -> Medium {
        Medium::default()
    }

    fn reach(&self) -> f64 {
        101.0
    }

    fn sheet(&self, kerr: Kerr, place: &Place) -> Option<Flow> {
        let there = (r_isco(kerr.spin)..=100.0).contains(&place.radius);
        there.then(|| Flow {
            velocity: kerr
                .velocity(place, Motion::Orbit)
                .expect("there are orbits outside of the last stable one"),
            field: -DVec4::Z,
        })
    }

    fn sheet_light(&self, kerr: Kerr, place: &Place, frequency: f64, cos: f64) -> [f64; 4] {
        let length = SUNS * SUN_SECONDS * LIGHT;
        let power = self.feeding * LIGHT * LIGHT / (length * length);
        let flux = power * page_thorne_flux(place.radius, kerr.spin)
            / (4.0 * std::f64::consts::PI * place.radius);
        // Scattering lets light out as if it were 1.8 times as hot, and dimmer to make up for it.
        let warm = 1.8 * libm::pow(flux / 5.670_374_419e-5, 0.25);
        let heat = BOLTZMANN * warm / (ELECTRON * LIGHT * LIGHT);
        let bright = planck(X_RAY * frequency, heat) / libm::pow(1.8, 4.0);
        let at = 20.0 * cos.abs();
        let index = (at as usize).min(19);
        let part = at - index as f64;
        let [limb, share] =
            [0, 1].map(|row| LIMB[index][row] * (1.0 - part) + LIMB[index + 1][row] * part);
        [bright * limb, bright * limb * share, 0.0, 0.0]
    }
}

/// The table of Chandrasekhar has to add up to all of the light.
#[test]
fn limbs_add_up() {
    let sum: f64 = (0..20)
        .map(|index| {
            let part = |at: usize| 0.05 * at as f64 * LIMB[at][0];
            0.05 * (part(index) + part(index + 1))
        })
        .sum();
    assert!((sum - 1.0).abs() < 1e-3, "{sum}");
}

/// Light, share and angle of polarisation of a thin disk, against the six codes of table 3 there.
#[test]
fn thin_disk_of_prather() {
    let camera = Afar {
        theta: 75_f64.to_radians(),
        phi: 0.0,
        width: 40.0,
        time: 0.0,
        pixels: 80,
    };
    // A tenth of what light could just hold up, 2.218e-9 suns in a year.
    let gas = Scattering {
        feeding: 2.218e-9 * 1.988_41e33 / 3.155_76e7,
    };
    let picture = camera.picture(Kerr { spin: 0.99 }, &gas, 1.0);
    let pixel = 0.5 * SUNS * SUN_SECONDS * LIGHT / (0.05 * PARSEC);
    let picture = Picture {
        pixels: camera.pixels,
        light: picture,
    };
    // The average is for a picture with the sharpness of the telescope, 20 millionths of a second.
    // The disk is larger than the picture, which goes on as in a mirror around it.
    let size = angle(SUNS, 0.05) * camera.width / camera.pixels as f64;
    let n = camera.pixels;
    let mirror = |at: usize| if at / n == 1 { at % n } else { n - 1 - at % n };
    let wide = Picture {
        pixels: 3 * n,
        light: (0..9 * n * n)
            .map(|index| picture.light[mirror(index / (3 * n)) * n + mirror(index % (3 * n))])
            .collect(),
    };
    let wide = wide.blurred(20.0 / size);
    let blurred = Picture {
        pixels: n,
        light: (0..n * n)
            .map(|index| wide.light[(n + index / n) * 3 * n + n + index % n])
            .collect(),
    };
    let (sharp, blurred) = (picture.summary(), blurred.summary());
    let flux = sharp.total * pixel * pixel / 1e-23;
    let (net, average) = (100.0 * sharp.net, 100.0 * blurred.average);
    let angle = sharp.angle.to_degrees().rem_euclid(180.0);
    println!("{flux:.4e} Jy, {net:.4} % net, {average:.4} % on average, at {angle:.3}°");
    println!("codes: 6.69e6 to 6.87e6 Jy, 2.322 to 2.353 %, 2.371 to 2.397 %, 87.97° to 88.15°");
    assert!((6.69e6..6.88e6).contains(&flux));
    assert!((2.32..2.355).contains(&net) && (2.369..2.399).contains(&average));
    assert!((87.9..88.2).contains(&angle));
}
