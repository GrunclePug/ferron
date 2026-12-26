//! Light behind plates against formulas.

use std::f64::consts::{PI, TAU};

use ferron_core::Rng;
use ferron_quantum::{Complex, PhotonSettings, Plate, Screen, visibility};

fn open(yes: bool) -> Complex {
    f64::from(u8::from(yes)).into()
}

/// The light behind a slit in a flat world as a sum of round waves from all of its points
/// (Rayleigh and Sommerfeld), which is also exact.
fn round_waves(x: f64, y: f64, width: f64) -> Complex {
    let count = 6000;
    let part = width / f64::from(count);
    (0..count)
        .map(|i| {
            let from = (f64::from(i) + 0.5) * part - 0.5 * width;
            let far = libm::hypot(x, y - from);
            let wave = Complex::new(libm::j1(TAU * far), libm::y1(TAU * far));
            wave * Complex::new(0.0, 0.5 * TAU * x / far * part)
        })
        .sum()
}

#[test]
fn a_slit_agrees_with_a_sum_of_round_waves() {
    let mut settings = PhotonSettings::new([64, 2048, 1], 1.0 / 16.0);
    settings.length = None;
    let width = 5.0;
    let plate = settings.plate(|[y, _]| [open(y.abs() < width / 2.0), Complex::ZERO]);
    let plate = Plate::new(settings.clone(), &plate).expect("it makes sense");
    for x in [0.5, 3.0, 20.0, 60.0] {
        let [field, _] = plate.slice(1, x, 1.0);
        let mut worst: f64 = 0.0;
        for cell in (0..2048).step_by(16) {
            let y = settings.along(1, cell);
            if y.abs() < 24.0 {
                worst = worst.max((field[cell] - round_waves(x, y, width)).size());
            }
        }
        println!("{x} wavelengths behind a slit: off by {worst:.1e}");
        assert!(worst < 6e-3);
    }
}

/// On the line through the middle of a round hole or disc, the light has a simple formula. Behind the
/// disc there is a bright spot (Poisson and Arago).
#[test]
fn holes_and_discs_have_a_spot_in_the_middle() {
    // The wider the grid, the less light is missing that goes far to the side: half as wide,
    // the amplitudes are off by 0.03.
    let mut settings = PhotonSettings::new([64, 512, 512], 1.0 / 8.0);
    settings.length = None;
    let radius = 4.0;
    // The middle of a cell.
    let middle = 0.5 * settings.spacing;
    let mut worst: f64 = 0.0;
    for disc in [false, true] {
        let plate = settings.plate(|[y, z]| {
            let inside = libm::hypot(y - middle, z - middle) < radius;
            [open(inside != disc), Complex::ZERO]
        });
        let plate = Plate::new(settings.clone(), &plate).expect("it makes sense");
        for x in [2.0, 5.0, 9.0] {
            let [field, _] = plate.slice(1, x, 1.0);
            let found = field[256 * 512 + 256];
            let far = libm::hypot(x, radius);
            let edge = Complex::turned(x / far, TAU * far);
            let expected = if disc {
                edge
            } else {
                Complex::turned(1.0, TAU * x) - edge
            };
            println!(
                "disc {disc}, {x} behind it: {:.4}, by formula {:.4}",
                found.power(),
                expected.power()
            );
            worst = worst.max((found - expected).size());
        }
    }
    println!("amplitudes are off by {worst:.3} at most");
    assert!(worst < 0.021);
}

/// Far behind slits, or in the focus of a lens, there is the pattern of Fraunhofer.
#[test]
fn slits_give_the_pattern_of_fraunhofer() {
    let mut settings = PhotonSettings::new([64, 2048, 1], 1.0 / 4.0);
    settings.length = None;
    let [width, apart, focus] = [2.0, 8.0, 300.0];
    for count in [1, 2, 5] {
        let slits = settings.plate(|[y, _]| {
            let place = y / apart + 0.5 * f64::from(count - 1);
            let near = place.round();
            let inside = near >= 0.0 && near < f64::from(count);
            let through = inside && (place - near).abs() * apart < width / 2.0;
            // A lens that gives all light the same phase in its focus.
            let lens = Complex::turned(1.0, -TAU * (libm::hypot(focus, y) - focus));
            [open(through) * lens, Complex::ZERO]
        });
        let plate = Plate::new(settings.clone(), &slits).expect("it makes sense");
        let screen = Screen::new(&plate, focus, 40.0);
        let mut total = 0.0;
        let formula: Vec<f64> = (0..2048)
            .map(|cell| {
                let y = settings.along(1, cell);
                let sin = y / libm::hypot(y, focus);
                let one = PI * width * sin;
                let one = if one == 0.0 {
                    1.0
                } else {
                    libm::sin(one) / one
                };
                let many = PI * apart * sin;
                let many =
                    libm::sin(f64::from(count) * many) / (f64::from(count) * libm::sin(many));
                let value = if y.abs() > 40.0 {
                    0.0
                } else {
                    one * one * many * many
                };
                total += value;
                value
            })
            .collect();
        let off: f64 = screen
            .chances()
            .iter()
            .zip(&formula)
            .map(|(a, b)| (a - b / total).abs())
            .sum();
        println!(
            "{count} slits: {:.2}% of the light is somewhere else",
            50.0 * off
        );
        assert!(off < 0.04);
    }
}

/// The more a mark tells, the less clear the stripes are: the squares of both add up to 1
/// (Englert, 1996).
#[test]
fn marks_take_the_stripes_away() {
    let mut settings = PhotonSettings::new([64, 2048, 1], 1.0 / 8.0);
    settings.length = None;
    let [width, apart, focus] = [1.0, 8.0, 100.0];
    for overlap in [1.0, 0.8, 0.5, 0.0] {
        settings.overlap = overlap;
        let slits = settings.plate(|[y, _]| {
            let lens = Complex::turned(1.0, -TAU * (libm::hypot(focus, y) - focus));
            [-0.5, 0.5].map(|side| open((y - side * apart).abs() < width / 2.0) * lens)
        });
        let plate = Plate::new(settings.clone(), &slits).expect("it makes sense");
        let screen = Screen::new(&plate, focus, 40.0);
        let stripes = focus / apart;
        let clear = screen.visibility(stripes, 4.0);
        // With no overlap there is only the wide hill of a single slit.
        let mut rng = Rng::new(1, 0);
        let dots: Vec<f64> = (0..40_000).map(|_| screen.draw(&mut rng)[0]).collect();
        let counted = visibility(dots.iter().map(|y| (*y, 1.0)), stripes, 4.0);
        let tells = libm::sqrt(1.0 - overlap * overlap);
        println!(
            "overlap {overlap}: visibility {clear:.4}, from dots {counted:.3}, which way {tells:.3}"
        );
        assert!((clear - overlap).abs() < 0.02);
        assert!((counted - clear).abs() < 0.03);
    }
}

#[test]
fn light_isnt_lost_on_the_way() {
    let mut settings = PhotonSettings::new([64, 512, 1], 1.0 / 8.0);
    settings.beam = 6.0;
    let plate = settings.plate(|[y, _]| [open(y.abs() < 3.0), Complex::ZERO]);
    let plate = Plate::new(settings.clone(), &plate).expect("it makes sense");
    let flow = |x: f64| plate.flow(x, 1.0).iter().sum::<f64>();
    let first = flow(1.0);
    for x in [5.0, 10.0, 20.0] {
        println!("at {x}: {:.6} of the light", flow(x) / first);
        assert!((flow(x) / first - 1.0).abs() < 2e-3);
    }
    // The part of a bell curve that a slit lets through.
    let expected = libm::erf(3.0 * std::f64::consts::SQRT_2 / 6.0);
    println!(
        "{:.4} goes on, of a bell curve {expected:.4}",
        plate.passes()
    );
    // Light that the edges bend far to the side goes on slower, and some of it not at all.
    assert!((plate.passes() - expected).abs() < 0.015);
}

/// Mean paths follow the light, and never cross.
#[test]
fn mean_paths_share_the_light() {
    let mut settings = PhotonSettings::new([64, 1024, 1], 1.0 / 8.0);
    settings.length = None;
    let slits = settings.plate(|[y, _]| {
        let slit = |at: f64| libm::exp(-(y - at) * (y - at)).into();
        [slit(-4.0), slit(4.0)]
    });
    let plate = Plate::new(settings, &slits).expect("it makes sense");
    let places: Vec<f64> = (1..60).map(f64::from).collect();
    let paths = plate.mean_paths(&places, 20);
    for path in &paths {
        assert_eq!(path.len(), places.len());
    }
    for pair in paths.windows(2) {
        assert!(pair[0].iter().zip(&pair[1]).all(|(a, b)| a[1] < b[1]));
    }
    // Those from one slit stay on its side.
    assert!(paths[..10].iter().flatten().all(|[_, y]| *y < 0.0));
    assert!(paths[10..].iter().flatten().all(|[_, y]| *y > 0.0));
}
