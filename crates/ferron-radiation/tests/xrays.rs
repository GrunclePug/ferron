//! X-rays against measurements and formulas.

use std::f64::consts::PI;

use ferron_gpu::{GpuContext, read_buffer};
use ferron_radiation::{
    Body, Channel, Matter, Scanner, ScannerSettings, Shape, Space, Spectrum, Tube, View,
    XraySettings, Xrays, klein_nishina, klein_nishina_at, scatter,
};

/// The thickness of aluminium that halves the beams of the laboratory of the International Atomic Energy
/// Agency (DOLA.013-B, revision 7, tables I to III): voltage, aluminium and copper in front of the
/// tube, and what they measured \[mm\].
const BEAMS: [(f64, f64, f64, f64); 21] = [
    (40.0, 2.40, 0.0, 1.42),
    (50.0, 2.40, 0.0, 1.78),
    (60.0, 2.74, 0.0, 2.18),
    (70.0, 2.94, 0.0, 2.57),
    (80.0, 3.09, 0.0, 3.00),
    (90.0, 3.32, 0.0, 3.58),
    (100.0, 3.47, 0.0, 4.02),
    (120.0, 3.90, 0.0, 5.04),
    (150.0, 4.72, 0.0, 6.71),
    (40.0, 6.5, 0.0, 2.21),
    (50.0, 12.6, 0.0, 3.77),
    (60.0, 19.0, 0.0, 5.38),
    (70.0, 24.3, 0.0, 6.89),
    (80.0, 29.3, 0.0, 8.24),
    (90.0, 33.4, 0.0, 9.26),
    (100.0, 37.6, 0.0, 10.24),
    (120.0, 44.1, 0.0, 11.64),
    (150.0, 49.9, 0.0, 13.40),
    (100.0, 3.48, 0.20, 7.02),
    (120.0, 3.88, 0.25, 8.47),
    (150.0, 4.70, 0.30, 10.26),
];

#[test]
fn tubes_give_the_light_that_was_measured() {
    let beryllium = Matter::new("beryllium", 1.848, &[(4, 1.0)], 63.7).unwrap();
    let (aluminium, copper) = (Matter::aluminium(), Matter::copper());
    for (voltage, front, red, measured) in BEAMS {
        // Laboratories use tubes with a wide angle.
        let tube = Tube {
            voltage,
            angle: 20.0,
        };
        let bare = tube.spectrum(5e-4).unwrap().behind(&beryllium, 1e-3);
        // They measure a metre away.
        let beam = bare
            .behind(&Matter::air(0.001_205), 1.0)
            .behind(&aluminium, front * 1e-3)
            .behind(&copper, red * 1e-3);
        let half = beam.half_value(&aluminium) * 1e3;
        let peak: f64 = beam
            .bins()
            .filter(|(e, _)| (0.057..0.0605).contains(e) || (0.0665..0.0695).contains(e))
            .map(|(_, n)| n)
            .sum::<f64>()
            / beam.photons.iter().sum::<f64>();
        println!(
            "{voltage:3} kV behind {front:5.2} mm Al and {red:.2} mm Cu: {half:6.2} mm, measured \
             {measured:5.2} ({:+.1}%), mean {:.1} keV, near the lines {:.0}%",
            100.0 * (half / measured - 1.0),
            1e3 * beam.mean(),
            100.0 * peak
        );
        // Below 60 kV all that counts are the few keV between what the filter stops and the voltage.
        let most = if voltage < 60.0 { 0.075 } else { 0.045 };
        assert!((half / measured - 1.0).abs() < most);
        assert!(voltage < 90.0 || (0.09..0.26).contains(&peak));
    }
}

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// A room of nothing, with some things that overlap.
fn things(flat: bool) -> Space {
    let nothing = Matter::air(1e-9);
    let mut space = Space::new(
        vec![
            nothing,
            Matter::water(),
            Matter::bone(),
            Matter::aluminium(),
        ],
        vec![
            Body::ball(0, 2.0),
            Body::new(Shape::Ball, 1, [0.09, 0.07, 0.08]),
            Body::tube(2, 0.02, 0.05)
                .pointed([0.3, 1.0, 0.4])
                .at([0.03, 0.0, 0.01]),
            Body::block(3, [0.01, 0.02, 0.03])
                .pointed([1.0, 0.2, 0.5])
                .at([-0.04, 0.02, 0.0]),
            Body::ball(0, 0.012).at([0.03, 0.0, 0.0]),
        ],
    )
    .expect("the bodies are fine");
    space.flat = flat;
    space
}

fn picture(gpu: &GpuContext, xrays: &Xrays, views: &[View]) -> Vec<f32> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    xrays.encode(gpu, &mut encoder, views, 0);
    gpu.queue.submit(Some(encoder.finish()));
    let [width, height] = xrays.settings().pixels;
    let count = width * height * xrays.channels() * views.len() as u32;
    read_buffer(gpu, xrays.picture(), count as usize).expect("the device works")
}

#[test]
fn shadows_are_as_dark_as_the_way_is_long() {
    let gpu = lavapipe();
    let spectrum = Spectrum {
        step: 0.02,
        photons: vec![0.0, 3e4, 5e4, 2e4],
    };
    let channels = Channel::pair();
    for flat in [false, true] {
        let space = things(flat);
        let size = if flat { [0.3, 0.001] } else { [0.3, 0.2] };
        let pixels = if flat { [240, 1] } else { [60, 40] };
        let settings = XraySettings {
            pixels,
            views: 2,
            ..Default::default()
        };
        let xrays = Xrays::new(&gpu, &space, &spectrum, &channels, settings).unwrap();
        let views = [0.3, 2.0].map(|angle| View::around(angle, [0.6, 0.4], size));
        let found = picture(&gpu, &xrays, &views);
        let (mut worst, mut darkest) = (0.0_f64, 1.0_f64);
        for (i, found) in found.iter().enumerate() {
            let [width, height] = pixels.map(|v| v as usize);
            let view = &views[i / (2 * width * height)];
            let channel = &channels[i / (width * height) % 2];
            let place = [i % width, i / width % height].map(|v| v as f64);
            let end = view.pixel(pixels, place);
            let way: [f64; 3] = std::array::from_fn(|i| end[i] - view.source[i]);
            let far = (way[0] * way[0] + way[1] * way[1] + way[2] * way[2]).sqrt();
            let thick = space.thickness(view.source, way.map(|v| v / far), [0.0, far]);
            let (mut left, mut open) = (0.0, 0.0);
            for (energy, photons) in spectrum.bins() {
                let signal = photons * channel.signal(energy);
                let stopped: f64 = thick
                    .iter()
                    .zip(&space.matters)
                    .map(|(t, matter)| t * matter.photon_rates(energy).iter().sum::<f64>())
                    .sum();
                open += signal;
                left += signal * libm::exp(-stopped);
            }
            worst = worst.max((left / open - f64::from(*found)).abs());
            darkest = darkest.min(left / open);
        }
        println!(
            "flat {flat}: within {worst:.1e} of each line by hand, the darkest is {darkest:.4}"
        );
        assert!(worst < 1e-4 && darkest < 0.1);
    }
}

/// As much noise as photons make.
#[test]
fn few_photons_make_noise() {
    let gpu = lavapipe();
    let water = Space::new(
        vec![Matter::air(1e-9), Matter::water()],
        vec![Body::ball(0, 2.0), Body::block(1, [0.05, 1.0, 1.0])],
    )
    .unwrap();
    let (energy, photons) = (0.06, 400.0);
    let spectrum = Spectrum::line(energy, photons);
    let mut channel = Channel::plate();
    channel.counts = Some([0.0, 1.0]);
    let settings = XraySettings {
        pixels: [300, 300],
        noise: true,
        ..Default::default()
    };
    let xrays = Xrays::new(&gpu, &water, &spectrum, &[channel.clone()], settings).unwrap();
    let view = View::around(0.0, [100.0, 0.5], [0.05, 0.05]);
    let found = picture(&gpu, &xrays, &[view]);
    let mean = found.iter().map(|v| f64::from(*v)).sum::<f64>() / found.len() as f64;
    let spread = found
        .iter()
        .map(|v| (f64::from(*v) - mean) * (f64::from(*v) - mean))
        .sum::<f64>()
        / found.len() as f64;
    let rate: f64 = Matter::water().photon_rates(energy).iter().sum();
    let left = libm::exp(-rate * 0.1);
    // Those that the panel stops count.
    let counted = photons * channel.signal(energy);
    let expected = left / counted;
    println!("{mean:.4} left of {left:.4}, spread {spread:.3e}, by hand {expected:.3e}");
    assert!((mean / left - 1.0).abs() < 2e-3);
    assert!((spread / expected - 1.0).abs() < 0.02);
}

/// Light that a thin sheet of water turns, against the formula of Klein and Nishina.
#[test]
fn a_thin_sheet_turns_as_much_light_as_it_should() {
    let thick = 2e-3;
    let sheet = Space::new(
        vec![Matter::air(1e-9), Matter::water()],
        vec![
            Body::ball(0, 200.0),
            Body::block(1, [0.5 * thick, 2.0, 2.0]),
        ],
    )
    .unwrap();
    let energy = 0.1;
    let channel = Channel {
        matter: Matter::lead(),
        thickness: 0.05,
        front: vec![],
        counts: Some([0.0, 1.0]),
    };
    // Far away, so that all rays are parallel. The panel is 2 cm behind the sheet and a metre wide.
    let view = View::around(PI, [100.0, 0.021], [1.0, 1.0]);
    let light = Spectrum::line(energy, 1.0);
    let map = scatter(&sheet, &view, &light, &[channel], [4, 4], 4_000_000, 3).unwrap();
    let middle = [5, 6, 9, 10].map(|i| f64::from(map.maps[0][i]));
    let found = middle.iter().sum::<f64>() / 4.0;
    let [whole, electrons, ..] = Matter::water().photon_rates(energy);
    // Up to the edge of the panel.
    let least = 0.02 / (0.02_f64 * 0.02 + 0.5 * 0.5).sqrt();
    let steps = 1000;
    let part: f64 = (0..steps)
        .map(|i| {
            let cos = least + (1.0 - least) * (f64::from(i) + 0.5) / f64::from(steps);
            2.0 * PI * klein_nishina_at(energy, cos) * (1.0 - least) / f64::from(steps)
        })
        .sum::<f64>()
        / klein_nishina(energy);
    // Nearly all of the light that whole atoms turn goes ahead.
    let expected = thick * (whole + electrons * part);
    println!("{found:.5} of the light was turned to the panel, by hand {expected:.5}");
    assert!((found / expected - 1.0).abs() < 0.04);
}

/// Scan discs or balls of known matter, and measure them in the slice.
#[test]
fn slices_show_what_is_there() {
    let gpu = lavapipe();
    let matters = vec![
        Matter::air(1e-9),
        Matter::water(),
        Matter::bone(),
        Matter::fat(),
        Matter::aluminium(),
        Matter::air(0.001_205),
    ];
    let mut bodies = vec![
        Body::ball(0, 2.0),
        Body::new(Shape::Tube, 1, [0.09, 0.09, 0.09]),
    ];
    for matter in 2..6 {
        let (sin, cos) = libm::sincos(1.0 + 0.5 * PI * matter as f64);
        bodies.push(Body::ball(matter, 0.015).at([0.055 * cos, 0.055 * sin, 0.0]));
    }
    // An energy that nothing here has an edge near.
    let energy = 0.07;
    let beam = Tube {
        voltage: 120.0,
        angle: 12.0,
    }
    .spectrum(4e-3)
    .unwrap()
    .behind(&Matter::aluminium(), 6e-3);
    for (flat, many, water, most) in [
        (true, false, false, 0.01),
        (false, false, false, 0.02),
        (true, true, true, 0.05),
        (true, true, false, 1.0),
    ] {
        // Only water, if the curve for it is to be seen.
        let count = if many { 2 } else { bodies.len() };
        let mut space = Space::new(matters.clone(), bodies[..count].to_vec()).unwrap();
        space.flat = flat;
        let light = if many {
            beam.clone()
        } else {
            Spectrum::line(energy, 1.0)
        };
        let settings = ScannerSettings {
            panel: [0.45, if flat { 1e-3 } else { 0.1 }],
            pixels: [if flat { 512 } else { 256 }, if flat { 1 } else { 56 }],
            turn: if flat { 720 } else { 240 },
            cells: if flat { [256, 256, 1] } else { [128, 128, 9] },
            cell: if flat { 0.8e-3 } else { 1.6e-3 },
            water,
            ..Default::default()
        };
        let cells = settings.cells.map(|v| v as usize);
        let cell = settings.cell;
        let mut scanner = Scanner::new(&gpu, &space, &light, &Channel::plate(), settings).unwrap();
        loop {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let count = scanner.encode(&gpu, &mut encoder, 8);
            gpu.queue.submit(Some(encoder.finish()));
            gpu.wait_idle().unwrap();
            if count == 0 {
                break;
            }
        }
        let volume: Vec<f32> = read_buffer(&gpu, scanner.volume(), cells.iter().product()).unwrap();
        let slice = &volume[cells[2] / 2 * cells[0] * cells[1]..][..cells[0] * cells[1]];
        // The mean of all cells well within a circle.
        let mean = |x: f64, y: f64, radius: f64| {
            let (mut sum, mut count) = (0.0, 0);
            for (i, v) in slice.iter().enumerate() {
                let at = [i % cells[0], i / cells[0]]
                    .map(|i| (i as f64 - 0.5 * (cells[0] - 1) as f64) * cell);
                if (at[0] - x) * (at[0] - x) + (at[1] - y) * (at[1] - y) < radius * radius {
                    sum += f64::from(*v);
                    count += 1;
                }
            }
            sum / f64::from(count)
        };
        let rate = |matter: usize| -> f64 { matters[matter].photon_rates(energy).iter().sum() };
        let middle = mean(0.0, 0.0, 0.015);
        let edge = mean(0.0, -0.08, 0.005);
        print!(
            "flat {flat}, many energies {many}, for water {water}: water {middle:.3} 1/m in the middle, {edge:.3} at the edge"
        );
        if many {
            // Without the curve the middle of water looks thinner than its edge.
            let cup = 1.0 - middle / edge;
            println!(", {:.1}% less", 100.0 * cup);
            assert!(if water { cup.abs() < 0.012 } else { cup > 0.03 });
            continue;
        }
        assert!((middle / rate(1) - 1.0).abs() < most);
        for (i, body) in bodies.iter().enumerate().skip(2) {
            let [x, y, _] = body.center();
            let found = mean(x, y, 0.009);
            let real = rate(i);
            print!(", {} {found:.3} of {real:.3}", matters[i].name);
            assert!((found - real).abs() < most * real.max(rate(1)));
        }
        println!();
    }
}
