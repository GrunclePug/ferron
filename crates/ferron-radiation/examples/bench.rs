//! How fast particles and photons are followed, and pictures are taken: `make radiation-bench`.
//!
//! `rays` compares the ways to find what a photon of light meets, `orders` compares following each photon
//! to its end with following all of them in rounds, `particles` follows showers and gamma rays on the
//! processor, and `pictures` takes X-ray pictures, scans, and looks at the glow of a reactor. Without a
//! word it does all. `--software` uses lavapipe, which has no ray tracing hardware here.

use std::error::Error;
use std::time::Instant;

use ferron_gpu::{GpuContext, Way, wgpu};
use ferron_radiation::{
    Body, Channel, Cuts, Detector, Eye, Kind, Light, LightSettings, Matter, Order, Particle, Pool,
    PoolRenderer, Scanner, ScannerSettings, Source, Space, Sparks, Step, Tank, Tube, View, Watcher,
    XraySettings, Xrays, histories, ice_array,
};

struct Case {
    name: &'static str,
    detector: Detector,
    sources: Vec<Source>,
    share: f64,
}

/// Muons of 1 GeV in a tank of water like Super-Kamiokande.
fn tank(muons: u64) -> Result<Case, Box<dyn Error>> {
    let detector = Tank::large().detector(Matter::water(), false);
    let space = detector.space()?;
    let muon = Particle {
        kind: Kind::Muon,
        at: [-8.0, 0.0, 0.0],
        along: [1.0, 0.0, 0.0],
        energy: 1000.0,
        time: 0.0,
    };
    let sparks = histories(
        &space,
        Cuts::default(),
        |_, _| vec![muon],
        |first| Sparks::new(&space, [300.0, 700.0], 1.0, first),
        muons,
        1,
        1,
    )?;
    Ok(Case {
        name: "tank",
        sources: sparks
            .into_iter()
            .flat_map(|(own, _)| own.sources)
            .collect(),
        detector,
        share: 1.0,
    })
}

/// A shower in ice like that of IceCube.
fn ice(photons: u32) -> Case {
    let larger = 5.0;
    Case {
        name: "ice",
        detector: ice_array(Matter::ice(0.04, 0.008), larger),
        sources: vec![Source::cascade(
            0,
            [30.0, 40.0, 20.0],
            [0.0, 0.0, 1.0],
            0.0,
            photons,
        )],
        share: 0.0025,
    }
}

/// Millions of photons followed in a second, the best of three tries.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn speed(
    gpu: &GpuContext,
    case: &Case,
    way: Way,
    order: Order,
) -> Result<(f64, [u32; 6]), Box<dyn Error>> {
    let settings = LightSettings {
        order,
        share: case.share,
        ..Default::default()
    };
    let mut light = Light::new(gpu, way, &case.detector.scenery, settings)?;
    // The first try also makes pipelines ready.
    let mut tally = light.follow(gpu, &case.sources[..1])?;
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        tally = light.follow(gpu, &case.sources)?;
        best = best.min(start.elapsed().as_secs_f64());
    }
    Ok((f64::from(light.progress()[0]) / best / 1e6, tally.fates))
}

/// The shortest of three tries \[s\], after one that makes everything ready.
#[expect(clippy::disallowed_methods, reason = "measuring time is the point")]
fn best(mut work: impl FnMut() -> Result<(), Box<dyn Error>>) -> Result<f64, Box<dyn Error>> {
    work()?;
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        work()?;
        best = best.min(start.elapsed().as_secs_f64());
    }
    Ok(best)
}

/// Submit what `record` does, and wait until it is done.
fn submit(
    gpu: &GpuContext,
    record: impl FnOnce(&mut wgpu::CommandEncoder),
) -> Result<(), Box<dyn Error>> {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    record(&mut encoder);
    gpu.queue.submit(Some(encoder.finish()));
    Ok(gpu.wait_idle()?)
}

/// Counts steps.
struct Steps(u64);

impl Watcher for Steps {
    fn step(&mut self, _: &Step) {
        self.0 += 1;
    }
}

fn particles() -> Result<(), Box<dyn Error>> {
    println!("\nParticles on the processor, on all of its threads:");
    let cases = [
        (
            "electrons of 10 GeV in lead tungstate",
            Matter::lead_tungstate(),
            Kind::Electron,
            10_000.0,
            64,
        ),
        (
            "gamma rays of 662 keV in sodium iodide",
            Matter::sodium_iodide(),
            Kind::Photon,
            0.662,
            400_000,
        ),
        (
            "electrons of 10 MeV in water",
            Matter::water(),
            Kind::Electron,
            10.0,
            20_000,
        ),
    ];
    for (name, matter, kind, energy, count) in cases {
        let space = Space::new(vec![matter], vec![Body::ball(0, 10.0)])?;
        let particle = Particle {
            kind,
            at: [0.0; 3],
            along: [1.0, 0.0, 0.0],
            energy,
            time: 0.0,
        };
        let mut steps = 0;
        let time = best(|| {
            let piece = (count / 64).max(1);
            let source = |_, _: &mut _| vec![particle];
            let watcher = |_| Steps(0);
            let done = histories(&space, Cuts::default(), source, watcher, count, piece, 1)?;
            steps = done.iter().map(|(own, _)| own.0).sum();
            Ok(())
        })?;
        println!(
            "  {name}: {:.0} a second, {:.1} million steps a second",
            count as f64 / time,
            steps as f64 / time / 1e6
        );
    }
    Ok(())
}

/// Balls of water in air, on a grid of `side` by `side` by `side`.
fn balls(side: u32) -> Result<Space, Box<dyn Error>> {
    let matters = vec![Matter::air(0.001_205), Matter::water()];
    let mut bodies = vec![Body::ball(0, 2.0)];
    let step = 0.24 / f64::from(side);
    for i in 0..side * side * side {
        let at = [i % side, i / side % side, i / side / side]
            .map(|v| (f64::from(v) - 0.5 * f64::from(side - 1)) * step);
        bodies.push(Body::ball(1, 0.35 * step).at(at));
    }
    Ok(Space::new(matters, bodies)?)
}

fn pictures(gpu: &GpuContext, software: bool) -> Result<(), Box<dyn Error>> {
    let light = Tube {
        voltage: 100.0,
        angle: 12.0,
    }
    .spectrum(2.5e-3)?;
    let panel = Channel::plate();
    let size = if software { 128 } else { 1024 };
    println!("\nX-ray pictures of {size} by {size} pixels, for balls in a grid:");
    for side in [1, 4, 8, 12] {
        let space = balls(side)?;
        let settings = XraySettings {
            pixels: [size; 2],
            views: 4,
            ..Default::default()
        };
        let xrays = Xrays::new(gpu, &space, &light, std::slice::from_ref(&panel), settings)?;
        let views: Vec<View> = (0..4)
            .map(|i| View::around(0.2 + 0.4 * f64::from(i), [0.6, 0.4], [0.45, 0.45]))
            .collect();
        let count = if software { 1 } else { 8 };
        let time = best(|| {
            submit(gpu, |encoder| {
                for i in 0..count {
                    xrays.encode(gpu, encoder, &views, i);
                }
            })
        })?;
        let rays = f64::from(count) * 4.0 * f64::from(size) * f64::from(size);
        println!(
            "  {:5} balls: {:8.1} million rays a second",
            side * side * side,
            rays / time / 1e6
        );
    }

    let cells = if software { 64 } else { 256 };
    let settings = ScannerSettings {
        pixels: [2 * cells; 2],
        turn: 360,
        cells: [cells; 3],
        cell: 0.256 / f64::from(cells),
        ..Default::default()
    };
    let mut scanner = Scanner::new(gpu, &balls(4)?, &light, &panel, settings)?;
    let time = best(|| {
        submit(gpu, |encoder| scanner.restart(encoder))?;
        while scanner.done() < settings.turn {
            submit(gpu, |encoder| {
                scanner.encode(gpu, encoder, 8);
            })?;
        }
        Ok(())
    })?;
    let updates = f64::from(cells * cells * cells) * f64::from(settings.turn);
    println!(
        "\nA scan with {} pictures of {} by {} pixels, into {cells}³ cells: {:.0} ms, {:.1} billion \
         updates of cells a second",
        settings.turn,
        2 * cells,
        2 * cells,
        1e3 * time,
        updates / time / 1e9
    );

    let mut pool = PoolRenderer::new(gpu, Pool::triga(), |_| [1.0; 3], |sum| sum)?;
    let eye = Eye {
        at: [0.0, -1.5, 1.0],
        ahead: [0.0, 0.8, -0.6],
        right: [0.8, 0.0, 0.0],
        up: [0.0, 0.3, 0.4],
    };
    let size = if software { [160, 90] } else { [1600, 900] };
    let time = best(|| {
        submit(gpu, |encoder| {
            pool.encode(gpu, encoder, eye, size, 4);
        })
    })?;
    println!(
        "\nThe glow of a reactor, {} by {} pixels: {:.1} million rays a second",
        size[0],
        size[1],
        4.0 * f64::from(size[0]) * f64::from(size[1]) / time / 1e6
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let has = |word: &str| arguments.iter().any(|argument| argument == word);
    let software = has("--software");
    let all = !["rays", "orders", "particles", "pictures"]
        .iter()
        .any(|word| has(word));
    let gpu = if software {
        GpuContext::new_headless(true)?
    } else {
        GpuContext::new_headless_with_rays()?
    };
    let (muons, photons) = if software {
        (1, 100_000)
    } else {
        (40, 4_000_000)
    };
    println!("{}", gpu.adapter_info.name);
    if all || has("particles") {
        particles()?;
    }
    if all || has("pictures") {
        pictures(&gpu, software)?;
    }
    if !(all || has("rays") || has("orders")) {
        return Ok(());
    }
    let cases = [tank(muons)?, ice(photons)];
    // Trying everything takes too long for so many.
    let mut few = [tank(1)?, ice(photons / 100)];
    few[0].sources.truncate(100);
    if all || has("rays") {
        println!("\nMillions of photons in a second, by how rays find what they meet:");
        for (case, few) in cases.iter().zip(&few) {
            for way in [Way::Plain, Way::Tree, Way::Hardware] {
                if software && way == Way::Hardware {
                    continue;
                }
                let case = if way == Way::Plain { few } else { case };
                let (speed, fates) = speed(&gpu, case, way, Order::AtOnce)?;
                println!("  {:5} {way:?}: {speed:8.3}  {fates:?}", case.name);
            }
        }
    }
    if all || has("orders") {
        println!("\nThe same, by the order of the work:");
        let ways: &[Way] = if software {
            &[Way::Tree]
        } else {
            &[Way::Tree, Way::Hardware]
        };
        for case in &cases {
            for way in ways {
                let orders = [
                    Order::AtOnce,
                    Order::Rounds { events: 1 },
                    Order::Rounds { events: 4 },
                    Order::Rounds { events: 16 },
                    Order::Rounds { events: 64 },
                ];
                for order in orders {
                    let (speed, _) = speed(&gpu, case, *way, order)?;
                    println!("  {:5} {way:?}, {order:?}: {speed:.2}", case.name);
                }
            }
        }
    }
    Ok(())
}
