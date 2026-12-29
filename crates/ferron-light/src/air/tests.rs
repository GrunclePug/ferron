//! Known answers for the sky, and a report with everything that `docs/benchmarks.md` says about it.

use super::follow::{View, follow};
use super::orders::{Ray, Towards, share};
use super::*;

/// A clock for what is printed.
#[expect(
    clippy::disallowed_methods,
    reason = "how long things take is printed, not used"
)]
fn clock() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

/// Air with some haze over all heights, as much ozone as there usually is, and some more to choose.
fn gases_of(kind: HazeKind, column: f64, high: f64, bends: bool) -> Gases {
    let nodes = Nodes::default();
    let contents = Contents {
        haze: column / kind.height(),
        haze_height: kind.height(),
        high,
        ozone: 320.0,
        bends,
    };
    let haze = Drops::haze(kind, &nodes);
    let high = Drops::high(&nodes);
    Gases::new(nodes, &contents, haze, high)
}

/// The light of a sky in one direction, as the shaders look it up.
fn look_up(sky: &Sky, towards: Vec3) -> Bands {
    let side = sky.side as i32;
    let at = night::square(towards).map(|x| x * side as f32 - 0.5);
    let pixel = |x: i32, y: i32| {
        // Over an edge of the square, the sky goes on at the other half of the same edge.
        let (mut x, mut y) = (x, y);
        if x < 0 || x >= side {
            (x, y) = (x.clamp(0, side - 1), side - 1 - y);
        }
        if y < 0 || y >= side {
            (x, y) = (side - 1 - x, y.clamp(0, side - 1));
        }
        sky.pixels[(y * side + x) as usize]
    };
    let (x, y) = (at[0].floor(), at[1].floor());
    let (s, t) = (at[0] - x, at[1] - y);
    let (x, y) = (x as i32, y as i32);
    let row = |y: i32| pixel(x, y) * (1.0 - s) + pixel(x + 1, y) * s;
    row(y) * (1.0 - t) + row(y + 1) * t
}

/// Light on flat ground in lux from the sky and from the disc of the Sun.
fn on_ground(sky: &Sky) -> (Bands, Bands) {
    let wide = 4.0 * PI / (sky.side * sky.side) as f32;
    let place = |i: usize| (i as f32 + 0.5) / sky.side as f32;
    let mut sum = Bands::NONE;
    for (i, light) in sky.pixels.iter().enumerate() {
        let side = sky.side as usize;
        let up = Sky::direction(place(i % side), place(i / side)).y;
        sum += *light * (up.max(0.0) * wide);
    }
    if let Some((aureole, sun)) = sky.aureole.zip(sky.sun) {
        sum += aureole.light * sun.towards.y.max(0.0);
    }
    let sun = sky
        .sun
        .map_or(Bands::NONE, |sun| sun.light * sun.towards.y.max(0.0));
    (sum, sun)
}

/// The colour temperature of light by the formula of Hernández-Andrés and others (1999), which was made for
/// daylight from 3,000 to 50,000 K.
fn kelvins(light: Bands) -> f32 {
    let [x, y, z] = light.to_xyz();
    let (x, y) = (x / (x + y + z), y / (x + y + z));
    let n = (x - 0.3366) / (y - 0.1735);
    -949.863_15
        + 6_253.803 * libm::expf(-n / 0.921_59)
        + 28.705_99 * libm::expf(-n / 0.200_39)
        + 0.000_04 * libm::expf(-n / 0.071_25)
}

/// Light on the ground by the formula of the U.S. Naval Observatory (Janiczek and DeYoung 1987), in lux. It
/// goes through measurements of many days.
fn almanac_says(over: f32) -> f32 {
    let u = libm::sinf(over);
    let x = 753.661_56_f32;
    let s = libm::asinf(x * libm::cosf(over) / (x + 1.0));
    let m = x * (libm::cosf(s) - u) + libm::cosf(s);
    let low = 1.0 + (over.to_degrees() + 90.0) * u / 57.295_78;
    133_775.0 * (libm::expf(-0.21 * m) * u + 0.0289 * libm::expf(-0.042 * m) * low)
}

/// Magnitudes in each square arcsecond.
fn magnitudes(light: Bands) -> f32 {
    -2.5 * libm::log10f(light.luminance() / 1.08e5)
}

fn sun_at(degrees: f32) -> Moment {
    Moment::sun_at(degrees.to_radians(), 1.0)
}

#[test]
fn the_ground_gets_as_much_light_as_it_should() {
    let air = Air::new(AirKind::default());
    for (degrees, within) in [
        (90.0, 0.05),
        (60.0, 0.05),
        (45.0, 0.08),
        (30.0, 0.12),
        (20.0, 0.15),
        // The formula is a mean of days with more haze, and twilight changes from day to day.
        (10.0, 0.25),
        (0.0, 0.35),
        (-6.0, 0.65),
    ] {
        let (from_sky, from_sun) = on_ground(&air.sky(&sun_at(degrees), 0.0));
        let all = (from_sky + from_sun).luminance();
        let formula = almanac_says(degrees.to_radians());
        println!("{degrees}°: {all} lux, {formula} by the almanac");
        assert!(
            (all / formula - 1.0).abs() < within,
            "{degrees}°: {all} {formula}"
        );
    }
    // Daylight is near 5,500 to 6,000 K, a clear sky bluer than 9,000 K, and the Sun at the horizon red.
    let sky = air.sky(&sun_at(50.0), 0.0);
    let (from_sky, from_sun) = on_ground(&sky);
    assert!((5300.0..6100.0).contains(&kelvins(from_sky + from_sun)));
    assert!((8500.0..14_000.0).contains(&kelvins(from_sky)));
    let low = air.sun(&sun_at(1.0), 0.0).unwrap().light;
    assert!(low.0[2] + low.0[3] > 4.0 * (low.0[0] + low.0[1]), "{low:?}");
}

/// The blue of the blue hour comes from ozone (Hulburt 1953).
#[test]
fn ozone_makes_the_blue_hour_blue() {
    let zenith = |ozone: f32| {
        let air = Air::new(AirKind {
            ozone,
            ..AirKind::default()
        });
        let [x, _, z] = look_up(&air.sky(&sun_at(-5.0), 0.0), Vec3::Y).to_xyz();
        z / x
    };
    let (with, without) = (zenith(300.0), zenith(0.0));
    println!("blue over red: {with}, {without} without ozone");
    assert!(with > 1.4 * without);
}

/// The map and single directions agree where the sky changes little.
#[test]
fn directions_agree_with_the_map() {
    let air = Air::new(AirKind::default());
    for degrees in [50.0, 3.0, -4.0] {
        let moment = sun_at(degrees);
        let sky = air.sky(&moment, 0.0);
        for i in 0..40 {
            let (sin, cos) = libm::sincosf(i as f32);
            let towards = Vec3::new(sin, 0.4 + 0.05 * i as f32, cos).normalize();
            if towards.dot(moment.sun) < 0.95 {
                let (map, one) = (look_up(&sky, towards), sky.light_from(towards));
                let off = map.luminance() / one.luminance() - 1.0;
                assert!(off.abs() < 0.03, "{degrees}°, {towards}: {off}");
            }
        }
    }
}

/// A dark night has 0.6 to 2 thousandths of a lux and a magnitude of 21 to 22 straight up, and full moon a
/// tenth to a third of a lux.
#[test]
fn nights_are_as_dark_as_they_are() {
    let air = Air::new(AirKind::default());
    let mut moment = sun_at(-40.0);
    let sky = air.sky(&moment, 0.0);
    let dark = on_ground(&sky).0.luminance();
    let straight_up = magnitudes(look_up(&sky, Vec3::Y));
    println!("{dark} lux, magnitude {straight_up}");
    assert!((6e-4..2e-3).contains(&dark));
    assert!((21.2..22.0).contains(&straight_up));
    assert!(sky.sun.is_none());
    moment.moon = Some(Moon {
        towards: Vec3::new(0.5, libm::sqrtf(0.75), 0.0),
        far: 384_400.0,
        phase: 0.03,
    });
    let sky = air.sky(&moment, 0.0);
    let (from_sky, from_moon) = on_ground(&sky);
    let full = (from_sky + from_moon).luminance();
    println!("{full} lux at full moon, {} K", kelvins(from_moon));
    assert!((0.15..0.35).contains(&full));
}

/// Parts of sunlight for each steradian at 460, 540 and 620 nm, by the model of Wilkie and others (2021), which was
/// fitted to a path tracer. It was computed with their code and data (Apache-2.0, github.com/PetrVevoda/pragueskymodel)
/// for a sight of 131.8 km and ground that reflects half. First: degrees of the Sun and of the direction over the
/// horizon, and around from the Sun.
const OTHERS: [(f64, f64, f64, [f64; 3]); 24] = [
    (-4.0, 5.0, 90.0, [1.874e-4, 1.132e-4, 9.655e-5]),
    (-4.0, 15.0, 45.0, [4.199e-4, 2.416e-4, 1.849e-4]),
    (-4.0, 45.0, 180.0, [1.214e-4, 5.504e-5, 3.799e-5]),
    (-4.0, 90.0, 0.0, [8.410e-5, 3.741e-5, 2.513e-5]),
    (-2.0, 5.0, 90.0, [1.185e-3, 9.496e-4, 9.881e-4]),
    (-2.0, 15.0, 45.0, [2.083e-3, 1.424e-3, 1.233e-3]),
    (-2.0, 45.0, 180.0, [8.889e-4, 4.956e-4, 3.854e-4]),
    (-2.0, 90.0, 0.0, [5.314e-4, 2.870e-4, 2.165e-4]),
    (0.0, 5.0, 90.0, [4.386e-3, 4.333e-3, 4.381e-3]),
    (0.0, 15.0, 45.0, [6.526e-3, 5.136e-3, 4.525e-3]),
    (0.0, 45.0, 180.0, [3.107e-3, 1.971e-3, 1.454e-3]),
    (0.0, 90.0, 0.0, [1.749e-3, 1.079e-3, 7.941e-4]),
    (10.0, 5.0, 90.0, [4.295e-2, 3.608e-2, 2.797e-2]),
    (10.0, 15.0, 45.0, [4.730e-2, 3.508e-2, 2.609e-2]),
    (10.0, 45.0, 180.0, [1.745e-2, 1.009e-2, 6.194e-3]),
    (10.0, 90.0, 0.0, [1.101e-2, 6.540e-3, 4.118e-3]),
    (30.0, 5.0, 90.0, [8.819e-2, 6.730e-2, 4.982e-2]),
    (30.0, 15.0, 45.0, [8.465e-2, 5.715e-2, 4.008e-2]),
    (30.0, 45.0, 180.0, [2.723e-2, 1.503e-2, 9.026e-3]),
    (30.0, 90.0, 0.0, [2.313e-2, 1.326e-2, 8.326e-3]),
    (60.0, 5.0, 90.0, [1.219e-1, 9.196e-2, 6.824e-2]),
    (60.0, 15.0, 45.0, [9.441e-2, 6.059e-2, 4.081e-2]),
    (60.0, 45.0, 180.0, [3.780e-2, 2.117e-2, 1.300e-2]),
    (60.0, 90.0, 0.0, [4.469e-2, 2.783e-2, 1.882e-2]),
];

/// Ours over `OTHERS` for each line of it.
fn against_others(high: f64, bends: bool) -> Vec<(f64, [f64; 3])> {
    // As much in all as in their air at 540 nm.
    let gases = gases_of(HazeKind::Usual, 0.041 - high, high, bends);
    let detail = Detail::default();
    let columns = Columns::new(&gases, detail.threads);
    let ground = [0.5; WAVES];
    let orders = Orders::new(&gases, &columns, &ground, &detail);
    let sin = |degrees: f64| libm::sin(degrees.to_radians());
    OTHERS
        .iter()
        .map(|(sun, up, around, theirs)| {
            let ray = Ray::new(&gases, 0.0, sin(*up), 0.1, gases::ORDER);
            let towards = Towards::new(sin(*up), sin(*sun), libm::cos(around.to_radians()));
            let [rest, haze] = orders
                .all
                .look(&gases, &columns, &ground, &ray, 0.0, &[towards])[0];
            let ratios = std::array::from_fn(|i| {
                let at = (460.0 + 80.0 * i as f64 - 390.0) / 22.0;
                let value = |i: usize| libm::log(f64::from(rest[i] + haze[i]));
                let (i0, share) = (at as usize, at.fract());
                libm::exp(value(i0) * (1.0 - share) + value(i0 + 1) * share) / theirs[i]
            });
            (*sun, ratios)
        })
        .collect()
}

/// Their air doesn't bend light and has no haze high up, so ours goes without for this.
#[test]
fn others_see_the_same_sky() {
    for (sun, ratios) in against_others(1e-6, false) {
        println!("sun {sun}°: {ratios:.3?}");
        assert!(
            ratios.iter().all(|ratio| (0.78..1.25).contains(ratio)),
            "{sun}°: {ratios:?}"
        );
    }
}

/// Clouds take light away and give some back. A deep cover leaves about a tenth, and no Sun.
#[test]
fn clouds_dim_the_day() {
    let air = Air::new(AirKind::default());
    let moment = sun_at(45.0);
    let clear = on_ground(&air.sky(&moment, 0.0));
    let clear = (clear.0 + clear.1).luminance();
    let mut last = clear * 1.3;
    for (cover, depth, from, to) in [
        (0.5, 8.0, 0.3, 1.35),
        (1.0, 8.0, 0.35, 0.75),
        (1.0, 30.0, 0.15, 0.4),
        (1.0, 100.0, 0.04, 0.18),
    ] {
        let clouds = Clouds {
            cover,
            depth,
            ..Clouds::default()
        };
        let sky = air.sky_with(&moment, 0.0, Some(&clouds));
        let (from_sky, from_sun) = on_ground(&sky);
        let part = (from_sky + from_sun).luminance() / clear;
        println!(
            "cover {cover}, depth {depth}: {part} of a clear day, {} K",
            kelvins(from_sky)
        );
        assert!((from..to).contains(&part), "{part}");
        if cover == 1.0 {
            assert!(part * clear < last);
            last = part * clear;
        }
    }
}

/// Clouds that go by for two seconds are nearly the same, whether one mixes two skies or makes one for the middle.
#[test]
fn a_mixed_sky_is_like_the_one_in_between() {
    let air = Air::new(AirKind {
        side: 32,
        ..AirKind::default()
    });
    let place = Place {
        north: 47.5,
        east: 11.0,
    };
    let sky = |seconds: f32| {
        let clouds = Clouds {
            drift: glam::Vec2::new(8.0, 1.5) * seconds,
            age: seconds / 1800.0,
            ..Clouds::default()
        };
        let moment = Moment::at(&place, 1_759_752_000.0 + f64::from(seconds));
        air.sky_with(&moment, 0.0, Some(&clouds))
    };
    let [first, middle, last] = [0.0, 1.0, 2.0].map(sky);
    let mixed = first.mix(&last, 0.5);
    assert!(mixed.fine.is_some());
    // What one sees of it, and the map that lights things.
    let off = |a: &Sky, b: &Sky| {
        let (mut seen, mut map, mut all) = (0.0, 0.0, [0.0; 2]);
        for i in 0..4096 {
            let along = Sky::direction((i % 64) as f32 / 63.0, (i / 64) as f32 / 63.0);
            let along = Vec3::new(along.x, along.y.abs().max(0.1), along.z);
            let [x, y] = [a, b].map(|sky| sky.light_from(along).luminance());
            seen += (x - y).abs();
            all[0] += y;
        }
        for (x, y) in a.pixels.iter().zip(&b.pixels) {
            map += (x.luminance() - y.luminance()).abs();
            all[1] += y.luminance();
        }
        [seen / all[0], map / all[1]]
    };
    let (between, moved) = (off(&mixed, &middle), off(&first, &middle));
    println!("{between:?} off in between, {moved:?} after a second");
    for i in 0..2 {
        assert!(between[i] < 0.2 * moved[i] && between[i] < 0.002);
    }
    let [a, b] = [&mixed, &middle].map(|sky| sky.sun.expect("it is day").light.luminance());
    assert!((a / b - 1.0).abs() < 0.02, "{a} and {b} lx");
}

/// The same sky, however many threads work on it.
#[test]
fn threads_change_nothing() {
    let sky = |threads: usize| {
        let air = Air::new(AirKind {
            side: 16,
            threads: NonZero::new(threads),
            ..AirKind::default()
        });
        air.sky_with(&sun_at(7.0), 0.0, Some(&Clouds::default()))
    };
    let (some, more) = (sky(3), sky(8));
    assert!(some.pixels == more.pixels && some.sun == more.sun);
    assert!(some == more, "their tables are the same, too");
}

/// Everything that the docs say about the sky. Run it with `make light-sky-report`.
#[test]
#[ignore = "takes a minute"]
fn report() {
    report_speed();
    report_ground();
    report_methods();
    report_others();
    report_colours();
    report_map();
    if let Ok(folder) = std::env::var("SKY_MEASURED") {
        report_measured(std::path::Path::new(&folder));
    }
}

fn report_speed() {
    println!("\n## Speed");
    let start = clock();
    let air = Air::new(AirKind::default());
    println!(
        "tables: {:.0} ms with {} threads",
        (clock() - start) * 1e3,
        Detail::default().threads
    );
    let start = clock();
    drop(Air::new(AirKind {
        threads: NonZero::new(4),
        ..AirKind::default()
    }));
    println!("tables: {:.0} ms with 4 threads", (clock() - start) * 1e3);
    let mut night = sun_at(-30.0);
    night.moon = Some(Moon {
        towards: Vec3::new(0.0, 0.6, 0.8),
        far: 384_400.0,
        phase: 0.3,
    });
    let clouds = Clouds::default();
    for (name, moment, clouds) in [
        ("day", sun_at(40.0), None),
        ("twilight", sun_at(-5.0), None),
        ("moon and stars", night, None),
        ("day with clouds", sun_at(40.0), Some(&clouds)),
    ] {
        let mut times: Vec<f64> = (0..400)
            .map(|i| {
                let mut moment = moment;
                moment.sun = (moment.sun + Vec3::X * i as f32 * 1e-4).normalize();
                let start = clock();
                std::hint::black_box(air.sky_with(&moment, 0.0, clouds));
                (clock() - start) * 1e6
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "{name}: {:.0} µs, one in a hundred {:.0} µs",
            times[200], times[396]
        );
    }
}

fn report_ground() {
    println!("\n## Light on the ground");
    let air = Air::new(AirKind::default());
    println!(
        "Sun | lux | almanac | from the sky | sky K | all K | zenith cd/m² | zenith magnitude, measured"
    );
    for degrees in [
        90.0, 60.0, 45.0, 30.0, 20.0, 10.0, 5.0, 2.0, 0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -12.0,
        -15.0, -18.0,
    ] {
        let sky = air.sky(&sun_at(degrees), 0.0);
        let (from_sky, from_sun) = on_ground(&sky);
        let all = from_sky + from_sun;
        let zenith = look_up(&sky, Vec3::Y);
        // Patat and others (2006) at Paranal, 2.6 km up.
        let x = -degrees - 5.0;
        let measured = if (0.0..=10.0).contains(&x) {
            11.84 + 1.518 * x - 0.057 * x * x
        } else {
            f32::NAN
        };
        println!(
            "{degrees} | {:.3e} | {:.3e} | {:.3e} | {:.0} | {:.0} | {:.3e} | {:.2}, {measured:.2}",
            all.luminance(),
            almanac_says(degrees.to_radians()),
            from_sky.luminance(),
            kelvins(from_sky),
            kelvins(all),
            zenith.luminance(),
            magnitudes(zenith),
        );
    }
}

/// How far some ways of following light are from the exact one.
fn report_methods() {
    println!("\n## Methods against single pieces of light");
    let gases = gases_of(HazeKind::Usual, 0.133, 0.018, true);
    let usual = Detail::default();
    let columns = Columns::new(&gases, usual.threads);
    let ground = [0.15; WAVES];
    let make = |detail: &Detail| Orders::new(&gases, &columns, &ground, detail);
    let full = make(&usual);
    let even = make(&Detail { order: 0, ..usual });
    let sin = |degrees: f64| libm::sin(degrees.to_radians());
    println!(
        "Sun | once | many times, evenly from all sides | six orders | noise (mean errors in %)"
    );
    for sun in [60.0, 20.0, 5.0, 0.0, -3.0] {
        let mut errors = [0.0; 4];
        let mut count = 0.0;
        for (up, around) in [
            (90.0, 0.0),
            (45.0, 60.0),
            (45.0, 180.0),
            (20.0, 100.0),
            (8.0, 45.0),
            (8.0, 150.0),
            (2.0, 90.0),
        ] {
            let view = View {
                height: 0.0,
                up: sin(up),
                sun: sin(sun),
                side: libm::cos(f64::to_radians(around)),
            };
            let ray = Ray::new(&gases, 0.0, view.up, 0.1, gases::ORDER);
            let ray_even = Ray::new(&gases, 0.0, view.up, 0.1, 0);
            let towards = [Towards::new(view.up, view.sun, view.side)];
            let sum = |found: Vec<[Waves; 2]>, wave: usize| {
                f64::from(found[0][0][wave] + found[0][1][wave])
            };
            let none = orders::Field::new(&usual);
            for wave in [2, 7, 12] {
                let (exact, noise) = follow(
                    &gases,
                    &columns,
                    &ground,
                    wave,
                    &view,
                    200_000,
                    usual.threads,
                );
                let found = [
                    sum(
                        none.look(&gases, &columns, &ground, &ray, 0.0, &towards),
                        wave,
                    ),
                    sum(
                        even.all
                            .look(&gases, &columns, &ground, &ray_even, 0.0, &towards),
                        wave,
                    ),
                    sum(
                        full.all
                            .look(&gases, &columns, &ground, &ray, 0.0, &towards),
                        wave,
                    ),
                    exact + noise,
                ];
                for (error, found) in errors.iter_mut().zip(found) {
                    *error += (found / exact - 1.0).abs() * 100.0;
                }
                count += 1.0;
            }
        }
        println!("{sun} | {:.1?}", errors.map(|error| error / count));
    }
}

fn report_others() {
    println!("\n## Against Wilkie and others (2021)");
    for (name, high, bends) in [
        ("like theirs", 1e-6, false),
        ("with bending", 1e-6, true),
        ("and haze high up", 0.018, true),
    ] {
        let found = against_others(high, bends);
        for sun in [-4.0, -2.0, 0.0, 10.0, 30.0, 60.0] {
            let of: Vec<f64> = found
                .iter()
                .filter(|(at, _)| *at == sun)
                .flat_map(|(_, ratios)| ratios.iter().map(|ratio| (ratio - 1.0) * 100.0))
                .collect();
            let mean = of.iter().sum::<f64>() / of.len() as f64;
            let off = of.iter().map(|x| x.abs()).sum::<f64>() / of.len() as f64;
            println!("{name}, sun {sun}°: mean {mean:+.1} %, mean error {off:.1} %");
        }
    }
}

/// How many wavelengths are enough.
fn report_colours() {
    println!("\n## Wavelengths");
    let sets: Vec<Nodes> = (0..4)
        .map(|set| {
            Nodes::new(std::array::from_fn(|i| {
                390.0 + 22.0 * (i as f64 + (f64::from(set) - 1.5) / 4.0)
            }))
        })
        .collect();
    let detail = Detail::default();
    let skies = |nodes: &Nodes| {
        let contents = Contents {
            haze: 0.075,
            haze_height: 1.77,
            high: 0.018,
            ozone: 300.0,
            bends: true,
        };
        let gases = Gases::new(
            nodes.clone(),
            &contents,
            Drops::haze(HazeKind::Usual, nodes),
            Drops::high(nodes),
        );
        let columns = Columns::new(&gases, detail.threads);
        let orders = Orders::new(&gases, &columns, &[0.15; WAVES], &detail);
        [45.0_f64, 5.0, 0.0, -5.0].map(|sun| {
            [90.0_f64, 3.0].map(|up| {
                let (up, sun) = (libm::sin(up.to_radians()), libm::sin(sun.to_radians()));
                let ray = Ray::new(&gases, 0.0, up, 0.1, gases::ORDER);
                let [rest, haze] = orders.all.look(
                    &gases,
                    &columns,
                    &[0.15; WAVES],
                    &ray,
                    0.0,
                    &[Towards::new(up, sun, 0.6)],
                )[0];
                nodes.bands(&std::array::from_fn(|i| rest[i] + haze[i]))
            })
        })
    };
    let usual = skies(&Nodes::default());
    let many: Vec<_> = sets.iter().map(skies).collect();
    for (s, sun) in [45.0, 5.0, 0.0, -5.0].iter().enumerate() {
        for (u, up) in [90.0, 3.0].iter().enumerate() {
            let best = Bands(std::array::from_fn(|band| {
                many.iter().map(|set| set[s][u][band]).sum::<f32>() / 4.0
            }))
            .to_xyz();
            let found = Bands(usual[s][u]).to_xyz();
            let sum = |xyz: [f32; 3]| xyz.iter().sum::<f32>();
            println!(
                "sun {sun}°, looking {up}°: 16 wavelengths against 64: brightness {:+.2} %, x {:+.4}, y {:+.4}",
                (found[1] / best[1] - 1.0) * 100.0,
                found[0] / sum(found) - best[0] / sum(best),
                found[1] / sum(found) - best[1] / sum(best),
            );
        }
    }
    // The Sun with nothing but four bands, each of which fades evenly.
    let gases = gases_of(HazeKind::Usual, 0.133, 0.018, true);
    let columns = Columns::new(&gases, detail.threads);
    let beam = Beam::new(&gases, &columns, 0.0);
    let straight = columns.sun(&gases.takes_all, 0.0, 1.0).unwrap();
    let before = gases.nodes.bands(&[1.0; WAVES]);
    let after = gases.nodes.bands(&straight);
    for degrees in [30.0_f32, 5.0, 1.0] {
        let exact = settle(beam.at(degrees.to_radians()).0);
        let sums = columns.sums(
            0.0,
            columns.over(0.0, f64::from(libm::sinf(degrees.to_radians()))),
        );
        let paths = f64::from(sums[AIR] / columns.sums(0.0, columns.over(0.0, 1.0))[AIR]);
        let bands = Bands(std::array::from_fn(|i| {
            before[i] * libm::powf(after[i] / before[i], paths as f32)
        }));
        println!(
            "sun {degrees}°: {:.0} lux and {:.0} K, with four bands from the start {:.0} lux and {:.0} K",
            exact.luminance(),
            kelvins(exact),
            bands.luminance(),
            kelvins(bands)
        );
    }
}

/// How large the map has to be.
fn report_map() {
    println!("\n## Size of the map");
    let airs: Vec<Air> = [65, 129, 257]
        .into_iter()
        .map(|side| {
            Air::new(AirKind {
                side,
                ..AirKind::default()
            })
        })
        .collect();
    for sun in [50.0_f32, 5.0, -5.0] {
        let moment = sun_at(sun);
        let exact_sky = airs[0].sky(&moment, 0.0);
        // The map doesn't have the light right around the Sun.
        let exact = |towards: Vec3| {
            let fine = exact_sky.fine.as_ref().expect("it comes from the air");
            let glare = (exact_sky.aureole)
                .map_or(Bands::NONE, |aureole| fine.glare(towards, aureole.reach));
            exact_sky.light_from(towards) + glare * -1.0
        };
        for air in &airs {
            let sky = air.sky(&moment, 0.0);
            let off = |towards: &dyn Fn(f32) -> Vec3| {
                let errors: Vec<f32> = (0..360)
                    .map(|i| {
                        let towards = towards((i as f32).to_radians());
                        (look_up(&sky, towards).luminance() / exact(towards).luminance() - 1.0)
                            .abs()
                            * 100.0
                    })
                    .collect();
                errors.iter().sum::<f32>() / errors.len() as f32
            };
            let mut line = format!("sun {sun}°, side {}:", air.kind.side);
            for up in [0.5_f32, 1.0, 2.0, 4.0, 8.0, 20.0, 60.0] {
                let (sin, cos) = libm::sincosf(up.to_radians());
                line += &format!(
                    " {up}° up {:.1} %,",
                    off(&|a| Vec3::new(cos * libm::sinf(a), sin, cos * libm::cosf(a)))
                );
            }
            if sun > 0.0 {
                let (x, y) = moment.sun.any_orthonormal_pair();
                for out in [0.5_f32, 1.0, 2.0, 4.0, 8.0] {
                    let (sin, cos) = libm::sincosf(out.to_radians());
                    line += &format!(
                        " {out}° from the Sun {:.1} %,",
                        off(&|a| {
                            let towards =
                                moment.sun * cos + (x * libm::cosf(a) + y * libm::sinf(a)) * sin;
                            Vec3::new(towards.x, towards.y.abs(), towards.z)
                        })
                    );
                }
            }
            let (from_sky, _) = on_ground(&sky);
            println!("{line} light on the ground {:.1} lux", from_sky.luminance());
        }
    }
}

/// Against the sky over Ithaca, New York, on 27 May 2013 (Kider and others 2014). The folder has one of theirs
/// for each time, with a file for each direction.
fn report_measured(folder: &std::path::Path) {
    println!("\n## Measured sky");
    let place = Place {
        north: 42.443_37,
        east: -76.481_63,
    };
    let threads = Detail::default().threads;
    let times = [
        ("09.30.00", 13.5),
        ("11.00.00", 15.0),
        ("12.00.00", 16.0),
        ("13.30.00", 17.5),
    ];
    // Angle around and over the horizon in degrees, and light at our wavelengths.
    let measured: Vec<Vec<(f64, f64, Waves)>> = times
        .iter()
        .map(|(time, _)| {
            let mut files: Vec<_> = std::fs::read_dir(folder.join(format!("2013-05-27___{time}")))
                .unwrap()
                .map(|file| file.unwrap().path())
                .collect();
            files.sort();
            files
                .iter()
                .filter_map(|path| {
                    let name = path
                        .file_name()?
                        .to_str()?
                        .strip_suffix(".asd.rad.txt")?
                        .split("_-_")
                        .nth(1)?;
                    let parts: Vec<f64> = name
                        .split('_')
                        .filter_map(|part| part.parse().ok())
                        .collect();
                    // The first one, to the north, is known to be wrong (Bruneton 2017).
                    let [number, around, up] = parts[..] else {
                        return None;
                    };
                    if number < 1.0 {
                        return None;
                    }
                    let text = std::fs::read_to_string(path).ok()?;
                    let (mut sums, mut counts) = ([0.0_f64; WAVES], [0.0; WAVES]);
                    for line in text.lines().skip(1) {
                        let mut words = line
                            .split_whitespace()
                            .filter_map(|word| word.parse::<f64>().ok());
                        let (Some(at), Some(light)) = (words.next(), words.next()) else {
                            continue;
                        };
                        let i = libm::round((at - 390.0) / 22.0);
                        if (0.0..WAVES as f64).contains(&i) {
                            sums[i as usize] += light;
                            counts[i as usize] += 1.0;
                        }
                    }
                    // Angles in the names go from north over west.
                    Some((
                        -around,
                        up,
                        std::array::from_fn(|i| (sums[i] / counts[i]) as f32),
                    ))
                })
                .collect()
        })
        .collect();
    for (kind, column) in [
        (HazeKind::Usual, 0.03),
        (HazeKind::Usual, 0.05),
        (HazeKind::Usual, 0.07),
        (HazeKind::City, 0.05),
    ] {
        let gases = gases_of(kind, column, 0.01, true);
        let columns = Columns::new(&gases, threads);
        let sunlight = gases.nodes.map(waves::sunlight);
        // Grass and trees.
        let ground = gases.nodes.map(|at| {
            if at < 500.0 {
                0.04
            } else if at < 690.0 {
                0.08
            } else {
                0.25
            }
        });
        let orders = Orders::new(&gases, &columns, &ground, &Detail::default());
        for ((time, hours), rows) in times.iter().zip(&measured) {
            // Midnight in universal time, and then some.
            let moment = Moment::at(&place, 1_369_612_800.0 + hours * 3600.0);
            let sun = f64::from(moment.sun.y);
            let compass = libm::atan2(f64::from(moment.sun.x), f64::from(-moment.sun.z));
            // The instrument's north was off by an unknown angle.
            let turns: Vec<f64> = (-20..=20).map(f64::from).collect();
            let ratios: Vec<Vec<Option<Waves>>> = share(threads, rows.len(), |i| {
                let (around, up, light) = &rows[i];
                let up = libm::sin(up.to_radians());
                let ray = Ray::new(&gases, 0.0, up, 0.15, gases::ORDER);
                let suns: Vec<Towards> = turns
                    .iter()
                    .map(|turn| {
                        Towards::new(up, sun, libm::cos((around + turn).to_radians() - compass))
                    })
                    .collect();
                orders
                    .all
                    .look(&gases, &columns, &ground, &ray, 0.0, &suns)
                    .iter()
                    .zip(&suns)
                    .map(|([rest, haze], towards)| {
                        // The instrument sees 10° around the Sun as too bright.
                        (towards.with < 0.985).then(|| {
                            std::array::from_fn(|i| (rest[i] + haze[i]) * sunlight[i] / light[i])
                        })
                    })
                    .collect()
            });
            let error = |turn: usize| {
                let found: Vec<f32> = ratios
                    .iter()
                    .filter_map(|row| row[turn])
                    .map(|ratio| ratio.iter().sum::<f32>() / WAVES as f32 - 1.0)
                    .collect();
                (found.iter().map(|x| x * x).sum::<f32>() / found.len() as f32).sqrt()
            };
            let best = (0..turns.len())
                .min_by(|a, b| error(*a).total_cmp(&error(*b)))
                .unwrap();
            let of: Vec<Waves> = ratios.iter().filter_map(|row| row[best]).collect();
            let colours: Waves = std::array::from_fn(|i| {
                of.iter().map(|ratio| ratio[i]).sum::<f32>() / of.len() as f32
            });
            println!(
                "{kind:?} {column}, {time}, sun {:.1}°: error {:.1} % over {} directions, by wavelength {colours:.2?}",
                libm::asin(sun).to_degrees(),
                error(best) * 100.0,
                of.len(),
            );
        }
    }
}
