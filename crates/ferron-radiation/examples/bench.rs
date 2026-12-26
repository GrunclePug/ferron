//! How fast photons of light are followed: `make radiation-bench`.
//!
//! `rays` compares the ways to find what a photon meets, and `orders` compares following each photon to
//! its end with following all of them in rounds. Without a word it does both. `--software` uses
//! lavapipe, which has no ray tracing hardware here.

use std::error::Error;
use std::time::Instant;

use ferron_gpu::{GpuContext, Way};
use ferron_radiation::{
    Cuts, Detector, Kind, Light, LightSettings, Matter, Order, Particle, Source, Sparks, Tank,
    histories, ice_array,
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

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let has = |word: &str| arguments.iter().any(|argument| argument == word);
    let software = has("--software");
    let all = !has("rays") && !has("orders");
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
    let cases = [tank(muons)?, ice(photons)];
    // Trying everything takes too long for so many.
    let mut few = [tank(1)?, ice(photons / 100)];
    few[0].sources.truncate(100);
    println!("{}", gpu.adapter_info.name);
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
